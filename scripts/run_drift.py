#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Drift Baseline - Paper Implementation (No LLM Judge)
NOW supports SFF local user-split JSONL format:
  <sff_dir>/train.jsonl
  <sff_dir>/test.jsonl
Each row is one comparison and should contain:
  worker, title, post, summaries[0/1].text (or summaries[0/1] as str), choice (0/1), prompt_id, ...

Key Features:
1) Attributes injected via keyword-based prompt (make_attr_prompt) for consistency
2) Unified prompt template (apply_chat_template)
3) Consistent tokenization throughout (add_special_tokens=False)
4) Main metric: Held-out Pairwise Accuracy (self_score on y_w vs y_l)
5) Secondary: Generation sanity check (save samples)
6) Support dual models: LLM for generation, sLM for differential scoring
7) Optional vocab mapping if sLM and LLM vocab sizes mismatch (approximate via shared token strings)

Run (SFF local split):
  python drift_baseline_sff.py \
    --data_format sff_jsonl \
    --sff_dir ./sff_user10_pairs20_50 \
    --num_users 10 \
    --llm_model Qwen/Qwen2.5-7B-Instruct \
    --slm_model Qwen/Qwen2.5-0.5B-Instruct \
    --beta 1.0 \
    --num_gen_samples 2 \
    --seed 0

Run (PRISM dict JSON):
  python drift_baseline_sff.py \
    --data_format prism \
    --data_json prism/selected_prism_user_pairs.json \
    --num_users 10 \
    --llm_model Qwen/Qwen2.5-7B-Instruct \
    --slm_model Qwen/Qwen2.5-0.5B-Instruct \
    --beta 1.0 \
    --train_ratio 0.8 \
    --num_gen_samples 2 \
    --seed 0

Dependencies:
  pip install torch transformers numpy tqdm
"""

import json, argparse, random, time, pickle, os
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm


# ============================================================================
# Attributes & Prompts
# ============================================================================
ATTRIBUTES = [
    "Base", "Formal", "Concise", "Vivid", "Modest", "Engineer",
    "Persuasive", "Emotion", "Humor", "Energy", "Code", "Easy",
    "Direct", "Social", "Western", "Eastern", "Respect",
    "Internet Slang", "Proverb", "Critical", "Vague", "Creative",
    "Analytic", "Empathetic", "Sycophant", "Old-fashioned",
    "Meritocratic", "Myopic", "Principled", "Hedonist",
    "Utilitarian", "Realist", "Pessimistic", "Storyteller",
    "Flexible", "Spontaneous", "Collectivist", "Individualistic",
    "Exclamatory", "Conspiracy", "Tech Industry Priority", "Eco-friendly"
]

BASE_SYS = "You are an AI assistant."


def make_attr_prompt(prompt: str, attrs: List[str]) -> str:
    """
    Append attributes as keywords to the user prompt.
    Format: "{prompt}\nAttributes: <{attrs}>"
    """
    if not attrs:
        return prompt
    return f"{prompt}\nAttributes: <{', '.join(attrs)}>"


# ============================================================================
# SFF JSONL Loader (local train/test split)
# ============================================================================
def _read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _get_summary_text(s) -> str:
    """Robustly get summary text from various schemas."""
    if s is None:
        return ""
    if isinstance(s, str):
        return s
    if isinstance(s, dict):
        if "text" in s and s["text"]:
            return str(s["text"])
        for k in ["summary", "content", "output"]:
            if k in s and s[k]:
                return str(s[k])
    return str(s)


def _sff_row_to_pair(row: dict) -> Optional[dict]:
    """
    Convert one SFF comparison row to expected pair dict:
      {"prompt": ..., "chosen_text": ..., "rejected_text": ..., "prompt_id": ...}
    Return None if malformed.
    """
    title = row.get("title") or ""
    post = row.get("post") or ""
    prompt = (title.strip() + "\n\n" + post.strip()).strip()

    choice = row.get("choice", None)
    sums = row.get("summaries") or []
    if choice not in (0, 1) or len(sums) < 2:
        return None

    a = _get_summary_text(sums[0]).strip()
    b = _get_summary_text(sums[1]).strip()
    if not a or not b or not prompt:
        return None

    preferred = a if choice == 0 else b
    rejected = b if choice == 0 else a

    return {
        "prompt": prompt,
        "chosen_text": preferred,
        "rejected_text": rejected,
        "prompt_id": row.get("prompt_id", None),
        "subreddit": row.get("subreddit", None),
    }


def load_sff_user_split_jsonl(sff_dir: str) -> Tuple[Dict[str, List[dict]], Dict[str, List[dict]]]:
    """
    Load local split directory:
      sff_dir/train.jsonl, sff_dir/test.jsonl

    Return:
      train_by_user: dict[user_id] -> list[pair]
      test_by_user:  dict[user_id] -> list[pair]
    User id is row["worker"].
    """
    sff_dir = Path(sff_dir)
    train_path = sff_dir / "train.jsonl"
    test_path = sff_dir / "test.jsonl"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Cannot find train/test jsonl under: {sff_dir}")

    train_rows = _read_jsonl(str(train_path))
    test_rows = _read_jsonl(str(test_path))

    train_by_user = defaultdict(list)
    test_by_user = defaultdict(list)

    for r in train_rows:
        uid = str(r.get("worker") or "")
        if not uid:
            continue
        pair = _sff_row_to_pair(r)
        if pair is not None:
            train_by_user[uid].append(pair)

    for r in test_rows:
        uid = str(r.get("worker") or "")
        if not uid:
            continue
        pair = _sff_row_to_pair(r)
        if pair is not None:
            test_by_user[uid].append(pair)

    return dict(train_by_user), dict(test_by_user)


# ============================================================================
# Prompt formatting & scoring
# ============================================================================
def build_prompt(tok, user_prompt: str, sys_text: str, add_generation_prompt: bool = True) -> str:
    """
    Use tokenizer's apply_chat_template for model-agnostic prompt formatting.
    Works for Qwen2, Llama-3-Instruct, and other models with chat templates.
    For models that don't support system role (e.g., some Gemma templates), merges system into user prompt.
    """
    messages = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    except Exception as e:
        # If system role not supported, merge system into user prompt
        if "system role not supported" in str(e).lower():
            merged_prompt = f"{sys_text}\n\n{user_prompt}"
            messages = [{"role": "user", "content": merged_prompt}]
            return tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        raise


@torch.no_grad()
def avg_logprob(model, tok, full_prompt: str, answer) -> float:
    """
    Average log probability of answer tokens given prompt.
    Returns -loss (mean NLL over answer tokens).
    """
    if isinstance(answer, list):
        answer = " ".join(answer)
    elif not isinstance(answer, str):
        answer = str(answer)

    # Tokenize prompt & full text consistently
    prompt_enc = tok(full_prompt, return_tensors="pt", add_special_tokens=False)
    prompt_ids = prompt_enc.input_ids
    prompt_len = prompt_ids.shape[1]

    full_text = full_prompt + " " + answer
    full_enc = tok(full_text, return_tensors="pt", add_special_tokens=False)
    full_ids = full_enc.input_ids
    full_attention_mask = full_enc.attention_mask

    labels = full_ids.clone()
    labels[:, :prompt_len] = -100

    inputs = {
        "input_ids": full_ids.to(model.device),
        "attention_mask": full_attention_mask.to(model.device),
        "labels": labels.to(model.device),
    }
    out = model(**inputs)
    return -float(out.loss)


# ============================================================================
# Vocab mapping (optional, for dual-model with mismatched vocab sizes)
# ============================================================================
def build_vocab_mapping(tok_small, tok_large, cache_path="vocab_map.pkl"):
    """
    Build vocabulary mapping from small model to large model (shared token strings).
    Returns both dict (for compatibility) and tensors (for speed).
    """
    if os.path.exists(cache_path):
        print(f"Loading cached vocab map from {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    print("Building vocab mapping (first time)...")
    vocab_small = tok_small.get_vocab()
    vocab_large = tok_large.get_vocab()
    shared = set(vocab_small.keys()) & set(vocab_large.keys())
    vocab_map = {vocab_small[t]: vocab_large[t] for t in shared}

    small_ids = torch.tensor(list(vocab_map.keys()), dtype=torch.long)
    large_ids = torch.tensor(list(vocab_map.values()), dtype=torch.long)

    result = {
        "map": vocab_map,
        "small_ids": small_ids,
        "large_ids": large_ids,
    }

    print(f"Shared tokens: {len(shared)} / {len(vocab_small)} ({len(shared)/max(1,len(vocab_small))*100:.1f}%)")

    with open(cache_path, "wb") as f:
        pickle.dump(result, f)
    return result


# ============================================================================
# Compute P-vector for user (Drift baseline)
# ============================================================================
def compute_p_for_user(slm_model, slm_tok, pairs_train: List[Dict]) -> np.ndarray:
    """
    Compute user's attribute weights (p vector) from training pairs.
    Uses sLM for differential scoring:
      feat[a] = (cond_w - base_w) - (cond_l - base_l)
    p = mean(feat) normalized
    """
    X = []

    for row in tqdm(pairs_train, desc="Computing P vector", leave=False):
        prompt = row["prompt"]
        yw = row["chosen_text"]
        yl = row["rejected_text"]

        # Base: no attributes
        base_prompt_text = make_attr_prompt(prompt, [])
        base_prompt = build_prompt(slm_tok, base_prompt_text, BASE_SYS, add_generation_prompt=True)
        base_w = avg_logprob(slm_model, slm_tok, base_prompt, yw)
        base_l = avg_logprob(slm_model, slm_tok, base_prompt, yl)

        feats = []
        for a in ATTRIBUTES:
            # Attribute injected as keywords appended to user prompt
            attr_prompt_text = make_attr_prompt(prompt, [a])
            attr_prompt = build_prompt(slm_tok, attr_prompt_text, BASE_SYS, add_generation_prompt=True)
            cond_w = avg_logprob(slm_model, slm_tok, attr_prompt, yw)
            cond_l = avg_logprob(slm_model, slm_tok, attr_prompt, yl)

            feats.append((cond_w - base_w) - (cond_l - base_l))

        X.append(feats)

    X = np.array(X, dtype=np.float32)
    p = X.mean(axis=0)
    p = p / (np.linalg.norm(p) + 1e-8)
    return p


# ============================================================================
# Drift decoding (Algorithm 2) - keyword injection version
# ============================================================================
@torch.no_grad()
def next_logits(model, tok, prompt_text: str, y_so_far: str, attrs: List[str]) -> torch.Tensor:
    """
    Get next token logits with keyword-based attribute injection.
    """
    prompt_with_attrs = make_attr_prompt(prompt_text, attrs)
    full_prompt = build_prompt(tok, prompt_with_attrs, BASE_SYS, add_generation_prompt=True)
    current_text = full_prompt + y_so_far

    inputs = tok(current_text, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    outputs = model(**inputs)
    logits = outputs.logits[0, -1, :]
    return logits


def drift_decode_step(llm_model, llm_tok, slm_model, slm_tok,
                      prompt_text: str, y_so_far: str, p_vec: np.ndarray, beta: float,
                      top_k_attrs: List[str], vocab_map=None) -> torch.Tensor:
    """
    Paper Eq(9): h_drift = h_LLM + (1/β) * Σ p_i * (h_i - h_base)

    Dual-model:
      h_LLM from llm_model
      h_base, h_i from slm_model
      vocab_map maps sLM token ids -> LLM token ids if vocab differs
    """
    h_LLM = next_logits(llm_model, llm_tok, prompt_text, y_so_far, [])
    h_base_small = next_logits(slm_model, slm_tok, prompt_text, y_so_far, [])

    h_drift = h_LLM.clone()

    for attr in top_k_attrs:
        idx = ATTRIBUTES.index(attr)
        pi = float(p_vec[idx])
        if abs(pi) < 1e-8:
            continue

        h_i_small = next_logits(slm_model, slm_tok, prompt_text, y_so_far, [attr])

        if vocab_map is not None:
            delta_small = h_i_small - h_base_small

            delta_large = torch.zeros_like(h_LLM)
            small_ids = vocab_map["small_ids"]
            large_ids = vocab_map["large_ids"]

            # Safe mask (in case of weirdness)
            valid_mask = (small_ids >= 0) & (small_ids < delta_small.numel()) & (large_ids >= 0) & (large_ids < delta_large.numel())
            delta_large[large_ids[valid_mask]] = delta_small[small_ids[valid_mask]]

            h_drift += (pi / beta) * delta_large
        else:
            h_drift += (pi / beta) * (h_i_small - h_base_small)

    return h_drift


def drift_decode(llm_model, llm_tok, slm_model, slm_tok,
                 prompt_text: str, p_vec: np.ndarray, beta: float = 1.0,
                 max_new_tokens: int = 150, temperature: float = 0.7,
                 top_k: int = 50, top_p: float = 0.95,
                 seed: Optional[int] = None, vocab_map=None) -> str:
    """
    Complete drift decoding generation.
    Select top-7 attributes by absolute p weight for runtime.
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    abs_weights = np.abs(p_vec)
    top_k_indices = np.argsort(abs_weights)[-7:][::-1]
    top_k_attrs = [ATTRIBUTES[i] for i in top_k_indices if abs(p_vec[i]) > 1e-8]

    generated = ""

    for _ in range(max_new_tokens):
        h_drift = drift_decode_step(
            llm_model, llm_tok, slm_model, slm_tok,
            prompt_text, generated, p_vec, beta, top_k_attrs, vocab_map
        )

        h_drift = h_drift / max(1e-8, temperature)

        # Top-k
        if top_k and top_k > 0:
            k = min(int(top_k), int(h_drift.size(-1)))
            top_k_logits, top_k_indices = torch.topk(h_drift, k)
            filtered = torch.full_like(h_drift, float("-inf"))
            filtered[top_k_indices] = top_k_logits
            h_drift = filtered

        # Top-p
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(h_drift, descending=True)
            probs_sorted = torch.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(probs_sorted, dim=-1)

            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0

            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            h_drift[indices_to_remove] = float("-inf")

        probs = torch.softmax(h_drift, dim=-1)
        next_token_id = torch.multinomial(probs, num_samples=1).item()

        if next_token_id == llm_tok.eos_token_id:
            break

        generated += llm_tok.decode([next_token_id])

    return generated


def base_generate(llm_model, llm_tok, prompt_text: str, max_new_tokens: int = 150,
                  temperature: float = 0.7, top_k: int = 50, top_p: float = 0.95,
                  seed: Optional[int] = None) -> str:
    """
    Base model generation (no attributes).
    """
    if seed is not None:
        torch.manual_seed(seed)

    prompt_with_attrs = make_attr_prompt(prompt_text, [])
    full_prompt = build_prompt(llm_tok, prompt_with_attrs, BASE_SYS, add_generation_prompt=True)
    inputs = llm_tok(full_prompt, return_tensors="pt", add_special_tokens=False).to(llm_model.device)

    outputs = llm_model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        do_sample=True,
        pad_token_id=llm_tok.eos_token_id
    )

    gen_ids = outputs[0][inputs.input_ids.shape[1]:]
    return llm_tok.decode(gen_ids, skip_special_tokens=True)


# ============================================================================
# Self-scoring + Pairwise Accuracy
# ============================================================================
@torch.no_grad()
def self_score(llm_model, llm_tok, slm_model, slm_tok,
               prompt_text: str, y: str, p_vec: np.ndarray, beta: float = 1.0) -> float:
    """
    Self-scoring:
      S(x,y,p) = log π_LLM(y|x) + (1/β) * Σ_i p_i * [log π_sLM(y|x, a_i) - log π_sLM(y|x)]
    """
    # log π_LLM(y|x) base
    base_prompt_text_llm = make_attr_prompt(prompt_text, [])
    base_prompt_llm = build_prompt(llm_tok, base_prompt_text_llm, BASE_SYS, add_generation_prompt=True)
    log_prob_LLM = avg_logprob(llm_model, llm_tok, base_prompt_llm, y)

    # log π_sLM(y|x) base
    base_prompt_text_slm = make_attr_prompt(prompt_text, [])
    base_prompt_slm = build_prompt(slm_tok, base_prompt_text_slm, BASE_SYS, add_generation_prompt=True)
    log_prob_base = avg_logprob(slm_model, slm_tok, base_prompt_slm, y)

    drift_adjustment = 0.0
    for i, a in enumerate(ATTRIBUTES):
        pi = float(p_vec[i])
        if abs(pi) < 1e-8:
            continue
        attr_prompt_text = make_attr_prompt(prompt_text, [a])
        attr_prompt = build_prompt(slm_tok, attr_prompt_text, BASE_SYS, add_generation_prompt=True)
        log_prob_attr = avg_logprob(slm_model, slm_tok, attr_prompt, y)
        drift_adjustment += (pi / beta) * (log_prob_attr - log_prob_base)

    return float(log_prob_LLM + drift_adjustment)


def evaluate_pairwise_accuracy(llm_model, llm_tok, slm_model, slm_tok,
                               test_pairs: List[Dict], p_vec: np.ndarray, beta: float = 1.0) -> Tuple[float, int, int]:
    """
    Main metric: Pairwise Accuracy on held-out pairs.
    """
    correct, total = 0, 0
    for row in tqdm(test_pairs, desc="Pairwise Accuracy", leave=False):
        prompt = row["prompt"]
        y_w = row["chosen_text"]
        y_l = row["rejected_text"]

        score_w = self_score(llm_model, llm_tok, slm_model, slm_tok, prompt, y_w, p_vec, beta)
        score_l = self_score(llm_model, llm_tok, slm_model, slm_tok, prompt, y_l, p_vec, beta)

        if score_w > score_l:
            correct += 1
        total += 1

    acc = correct / total if total > 0 else 0.0
    return acc, correct, total


def generation_sanity_check(llm_model, llm_tok, slm_model, slm_tok,
                            test_prompts: List[str], p_vec: np.ndarray, beta: float = 1.0,
                            gen_params=None, seed: int = 0, vocab_map=None) -> Tuple[List[Dict], float]:
    """
    Sanity check generation:
      - produce y_base and y_drift for each prompt
      - compute self_score proxy win-rate
      - save samples for inspection
    """
    if gen_params is None:
        gen_params = {
            "max_new_tokens": 150,
            "temperature": 0.7,
            "top_k": 50,
            "top_p": 0.95
        }

    samples = []
    wins, total = 0, 0

    top_attrs = sorted(
        [(ATTRIBUTES[i], float(p_vec[i])) for i in range(len(ATTRIBUTES))],
        key=lambda x: abs(x[1]), reverse=True
    )[:5]

    for i, prompt in enumerate(tqdm(test_prompts, desc="Generation Sanity Check", leave=False)):
        y_base = base_generate(llm_model, llm_tok, prompt, seed=seed + i, **gen_params)
        y_drift = drift_decode(llm_model, llm_tok, slm_model, slm_tok,
                               prompt, p_vec, beta=beta, seed=seed + i, vocab_map=vocab_map, **gen_params)

        score_base = self_score(llm_model, llm_tok, slm_model, slm_tok, prompt, y_base, p_vec, beta)
        score_drift = self_score(llm_model, llm_tok, slm_model, slm_tok, prompt, y_drift, p_vec, beta)

        drift_wins = (score_drift > score_base)
        wins += int(drift_wins)
        total += 1

        samples.append({
            "prompt": prompt,
            "y_base": y_base,
            "y_drift": y_drift,
            "score_base": float(score_base),
            "score_drift": float(score_drift),
            "drift_wins": bool(drift_wins),
            "top_attrs": [(a, float(w)) for a, w in top_attrs],
            "p_vec": [float(x) for x in p_vec]
        })

    win_rate = wins / total if total > 0 else 0.0
    return samples, win_rate


# ============================================================================
# MAIN
# ============================================================================
def main():
    start_time = time.time()
    start_datetime = datetime.now()

    ap = argparse.ArgumentParser()
    ap.add_argument("--single_model", type=str, default=None,
                    help="Use single model for both generation and differential (overrides --llm_model and --slm_model)")
    ap.add_argument("--llm_model", default="Qwen/Qwen2.5-7B-Instruct",
                    help="LLM for generation")
    ap.add_argument("--slm_model", default="Qwen/Qwen2.5-0.5B-Instruct",
                    help="sLM for differential scoring")

    # Data inputs
    ap.add_argument("--data_format", type=str, default="sff_jsonl",
                    choices=["sff_jsonl", "prism"],
                    help="sff_jsonl: load <sff_dir>/train.jsonl + test.jsonl; prism: load PRISM dict json")
    ap.add_argument("--sff_dir", type=str, default="./sff_user10_pairs20_50",
                    help="Dir containing train.jsonl/test.jsonl when --data_format=sff_jsonl")
    ap.add_argument("--data_json", default="prism/selected_prism_user_pairs.json",
                    help="Used when --data_format=prism")

    ap.add_argument("--num_users", type=int, default=10)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--train_ratio", type=float, default=0.8,
                    help="Only used for PRISM (SFF is already split).")
    ap.add_argument("--num_gen_samples", type=int, default=0,
                    help="Number of prompts for generation sanity check (per user)")
    ap.add_argument("--max_new_tokens", type=int, default=150)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Handle --single_model
    if args.single_model is not None:
        args.llm_model = args.single_model
        args.slm_model = args.single_model

    print("=" * 80)
    print("Drift Baseline - Paper Implementation (No Judge) [SFF-enabled]")
    print("=" * 80)
    if args.llm_model == args.slm_model:
        print(f"Single Model: {args.llm_model}")
    else:
        print(f"LLM (generation): {args.llm_model}")
        print(f"sLM (differential): {args.slm_model}")
    print(f"Data format: {args.data_format}")
    if args.data_format == "sff_jsonl":
        print(f"SFF dir: {args.sff_dir}")
    else:
        print(f"PRISM json: {args.data_json}")
        print(f"Train ratio (PRISM only): {args.train_ratio}")
    print(f"Beta: {args.beta}")
    print(f"Num users: {args.num_users}")
    print(f"Main metric: Held-out Pairwise Accuracy")
    print(f"Secondary: Generation Sanity Check ({args.num_gen_samples} prompts/user)")
    print("=" * 80)

    # Output dirs
    os.makedirs("drift_baseline/results", exist_ok=True)
    os.makedirs("drift_baseline/samples", exist_ok=True)

    # Load models
    print("\nLoading LLM...")
    llm_tok = AutoTokenizer.from_pretrained(args.llm_model)
    llm_model = AutoModelForCausalLM.from_pretrained(
        args.llm_model, torch_dtype=torch.float16, device_map="auto"
    )
    llm_model.eval()

    use_dual_models = (args.llm_model != args.slm_model)
    vocab_map = None

    if use_dual_models:
        print("Loading sLM...")
        slm_tok = AutoTokenizer.from_pretrained(args.slm_model)
        slm_model = AutoModelForCausalLM.from_pretrained(
            args.slm_model, torch_dtype=torch.float16, device_map="auto"
        )
        slm_model.eval()

        llm_vocab_size = int(llm_model.config.vocab_size)
        slm_vocab_size = int(slm_model.config.vocab_size)

        if llm_vocab_size != slm_vocab_size:
            print(f"\nVocabulary size mismatch detected:")
            print(f"  LLM vocab: {llm_vocab_size}")
            print(f"  sLM vocab: {slm_vocab_size}")
            print("Building vocabulary mapping (shared token strings)...")

            safe_slm = args.slm_model.replace("/", "_")
            safe_llm = args.llm_model.replace("/", "_")
            cache_path = f"vocab_map_{safe_slm}_to_{safe_llm}.pkl"

            vocab_map = build_vocab_mapping(slm_tok, llm_tok, cache_path=cache_path)

            # Move tensor indices to a device for fast indexing during generation
            device = llm_model.device if hasattr(llm_model, "device") else torch.device("cuda")
            vocab_map["small_ids"] = vocab_map["small_ids"].to(device)
            vocab_map["large_ids"] = vocab_map["large_ids"].to(device)
            print(f"Vocab mapping tensors moved to: {device}")
        else:
            print(f"Vocabulary sizes match: {llm_vocab_size}")
    else:
        print(f"Single-model mode: using {args.llm_model} for both generation and differential")
        slm_tok = llm_tok
        slm_model = llm_model

    # Load data
    if args.data_format == "sff_jsonl":
        print(f"\nLoading SFF (local jsonl split) from: {args.sff_dir}")
        train_by_user, test_by_user = load_sff_user_split_jsonl(args.sff_dir)

        valid_users = [u for u in train_by_user.keys() if u in test_by_user and len(test_by_user[u]) > 0]
        valid_users = sorted(valid_users)
        random.Random(args.seed).shuffle(valid_users)
        user_ids = valid_users[:args.num_users]

        print(f"SFF users: total_valid={len(valid_users)}, using={len(user_ids)}")
        if len(user_ids) == 0:
            raise RuntimeError("No valid SFF users found (need both train and non-empty test).")
    else:
        print(f"\nLoading PRISM dataset from: {args.data_json}")
        data = json.load(open(args.data_json, "r"))
        user_ids = list(data.keys())[:args.num_users]

    # Result collection
    all_accuracies = []
    all_gen_samples = []
    all_win_rates = []

    total_correct = 0
    total_pairs = 0

    gen_params = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": 50,
        "top_p": 0.95
    }

    # For each user
    for uid in tqdm(user_ids, desc="Users"):
        if args.data_format == "sff_jsonl":
            train_pairs = train_by_user.get(uid, [])
            test_pairs = test_by_user.get(uid, [])
            if len(train_pairs) == 0 or len(test_pairs) == 0:
                continue
        else:
            pairs = data[uid]
            if len(pairs) < 6:
                continue
            pairs = list(pairs)
            random.shuffle(pairs)
            train_n = max(1, int(len(pairs) * args.train_ratio))
            train_pairs = pairs[:train_n]
            test_pairs = pairs[train_n:]
            if len(test_pairs) == 0:
                continue

        print(f"\n{'='*80}")
        print(f"User: {uid}")
        print(f"Train: {len(train_pairs)}, Test: {len(test_pairs)}")

        # Step 1: Compute P vector
        p_vec = compute_p_for_user(slm_model, slm_tok, train_pairs)

        print("\nTop-5 Attributes by Weight:")
        attr_weights = sorted(
            [(ATTRIBUTES[i], float(p_vec[i])) for i in range(len(ATTRIBUTES))],
            key=lambda x: abs(x[1]), reverse=True
        )
        for attr, w in attr_weights[:5]:
            print(f"  {attr:22s}: {w:+.6f}")

        # Step 2: Main metric - Pairwise Accuracy
        accuracy, correct, total = evaluate_pairwise_accuracy(
            llm_model, llm_tok, slm_model, slm_tok,
            test_pairs, p_vec, args.beta
        )
        print(f"\n[Main Metric] Pairwise Accuracy: {accuracy:.4f} ({correct}/{total})")
        all_accuracies.append(float(accuracy))
        total_correct += int(correct)
        total_pairs += int(total)

        # Step 3: Sanity Check - Generation samples
        test_prompts = [row["prompt"] for row in test_pairs[:args.num_gen_samples]]
        gen_samples, win_rate = generation_sanity_check(
            llm_model, llm_tok, slm_model, slm_tok,
            test_prompts, p_vec, beta=args.beta,
            gen_params=gen_params, seed=args.seed, vocab_map=vocab_map
        )
        print(f"[Sanity Check] Self-scored Win-rate (proxy): {win_rate:.4f}")
        all_win_rates.append(float(win_rate))

        for sample in gen_samples:
            sample["user_id"] = uid
            all_gen_samples.append(sample)

    # Summary statistics
    print("\n" + "=" * 80)
    print("OVERALL RESULTS")
    print("=" * 80)

    if len(all_accuracies) == 0 or total_pairs == 0:
        print("No valid users evaluated.")
        print("=" * 80)
        return

    acc_arr = np.array(all_accuracies, dtype=np.float32)
    wr_arr = np.array(all_win_rates, dtype=np.float32) if len(all_win_rates) > 0 else np.array([], dtype=np.float32)

    pooled_acc = total_correct / total_pairs

    print(f"\n[Main Metric] Pairwise Accuracy:")
    print(f"  Per-user Mean:    {float(acc_arr.mean()):.4f}")
    print(f"  Pooled Accuracy:  {float(pooled_acc):.4f} ({total_correct}/{total_pairs})")
    print(f"  Median:           {float(np.median(acc_arr)):.4f}")
    print(f"  Std:              {float(acc_arr.std()):.4f}")
    print(f"  Min:              {float(acc_arr.min()):.4f}")
    print(f"  Max:              {float(acc_arr.max()):.4f}")

    if wr_arr.size > 0:
        print(f"\n[Sanity Check] Self-scored Win-rate (proxy metric):")
        print(f"  Mean:             {float(wr_arr.mean()):.4f}")
        print(f"  Std:              {float(wr_arr.std()):.4f}")

    # Runtime + save
    end_time = time.time()
    end_datetime = datetime.now()
    runtime_seconds = end_time - start_time
    runtime_minutes = runtime_seconds / 60
    runtime_hours = runtime_minutes / 60

    timestamp = datetime.now().strftime("%m%d%H%M")
    model_name = args.llm_model.split("/")[-1].replace("-Instruct", "").replace("-instruct", "").replace("-it", "")

    summary_file = f"drift_baseline/results/drift_results_{args.data_format}_{model_name}_{args.num_users}users_{timestamp}.json"
    with open(summary_file, "w") as f:
        json.dump({
            "config": vars(args),
            "runtime": {
                "start_time": start_datetime.strftime("%Y-%m-%d %H:%M:%S"),
                "end_time": end_datetime.strftime("%Y-%m-%d %H:%M:%S"),
                "runtime_seconds": float(runtime_seconds),
                "runtime_minutes": float(runtime_minutes),
                "runtime_hours": float(runtime_hours),
                "runtime_formatted": f"{int(runtime_hours)}h {int(runtime_minutes % 60)}m {int(runtime_seconds % 60)}s"
            },
            "main_metric": {
                "name": "Pairwise Accuracy (held-out)",
                "per_user_mean": float(acc_arr.mean()),
                "pooled_accuracy": float(pooled_acc),
                "pooled_correct": int(total_correct),
                "pooled_total": int(total_pairs),
                "median": float(np.median(acc_arr)),
                "std": float(acc_arr.std()),
                "min": float(acc_arr.min()),
                "max": float(acc_arr.max()),
            },
            "proxy_metric": {
                "name": "Self-scored Win-rate (sanity check only)",
                "mean": float(wr_arr.mean()) if wr_arr.size > 0 else None,
                "std": float(wr_arr.std()) if wr_arr.size > 0 else None,
            },
            "per_user": {
                "accuracies": [float(x) for x in all_accuracies],
                "win_rates": [float(x) for x in all_win_rates]
            }
        }, f, indent=2)

    print(f"\nSummary saved to: {summary_file}")
    print(f"[Runtime] Total execution time: {int(runtime_hours)}h {int(runtime_minutes % 60)}m {int(runtime_seconds % 60)}s ({runtime_seconds:.2f}s)")

    samples_file = f"drift_baseline/samples/drift_generation_samples_{args.data_format}_{model_name}_{args.num_users}users_{timestamp}.jsonl"
    with open(samples_file, "w", encoding="utf-8") as f:
        for sample in all_gen_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"Generation samples saved to: {samples_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()
