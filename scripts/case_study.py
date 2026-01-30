#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Similarity-based Greedy Attribute Injection (EXACT-style) with Human Feedback (SFF) loader.

Adds a DeepDive analysis mode:
- Randomly pick ONE user (seeded) or specify --deep_dive_user
- Analyze:
  (1) TRAIN: optimal attribute subsets commonality/differences
  (2) TEST retrieval: top-1 concentration + top-k stability (top1-top2 gap) + top-k coverage

Run (SFF local split, deep-dive one random user):
  python exact_sff_main.py \
    --data_format sff_jsonl \
    --sff_dir ./sff_user10_pairs20_50 \
    --num_users 10 \
    --model Qwen/Qwen2.5-7B-Instruct \
    --embed_model BAAI/bge-small-en-v1.5 \
    --k_attrs 10 \
    --min_train_score 0 \
    --seed 0 \
    --deep_dive \
    --deep_dive_topk 5 \
    --deep_dive_examples 5

Run (evaluate all selected users, no deep-dive):
  python exact_sff_main.py ... (same args) ...

Dependencies:
  pip install torch transformers sentence-transformers scikit-learn numpy tqdm
Optional:
  pip install datasets
"""

import os
import json
import argparse
import random
import time
from datetime import datetime
from typing import List, Dict, Tuple
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================================
# Attribute Keywords & Prompts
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
    """Append attributes as keywords to the user prompt."""
    if not attrs:
        return prompt
    return f"{prompt}\nAttributes: <{', '.join(attrs)}>"


# ============================================================================
# Prompt formatting and scoring
# ============================================================================
def build_prompt(tok, user_prompt: str, sys_text: str, add_generation_prompt: bool = True) -> str:
    """Use tokenizer's apply_chat_template for model-agnostic prompt formatting."""
    messages = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_prompt},
    ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


@torch.no_grad()
def avg_logprob(model, tok, full_prompt, answer, reduction: str = "mean") -> float:
    """
    Log-prob of `answer` tokens given `full_prompt`.
    - reduction="sum": return sum log p(answer_tokens | prompt)
    - reduction="mean": return mean log p(answer_tokens | prompt)
    """
    if isinstance(answer, list):
        answer = " ".join(answer)
    elif not isinstance(answer, str):
        answer = str(answer)

    full_text = full_prompt + "\n" + answer

    full_enc = tok(full_text, return_tensors="pt", add_special_tokens=False)
    prompt_enc = tok(full_prompt, return_tensors="pt", add_special_tokens=False)

    full_ids = full_enc.input_ids
    full_attention_mask = full_enc.attention_mask
    prompt_len = prompt_enc.input_ids.shape[1]

    labels = full_ids.clone()
    labels[:, :prompt_len] = -100

    ans_mask = (labels != -100)
    n_ans_tokens = int(ans_mask.sum().item())
    if n_ans_tokens == 0:
        return 0.0

    inputs = {
        "input_ids": full_ids.to(model.device),
        "attention_mask": full_attention_mask.to(model.device),
        "labels": labels.to(model.device),
    }
    out = model(**inputs)

    mean_logprob = -float(out.loss)

    if reduction == "mean":
        return mean_logprob
    elif reduction == "sum":
        return mean_logprob * n_ans_tokens
    else:
        raise ValueError(f"Unknown reduction={reduction}, choose from ['sum','mean']")


# ============================================================================
# Greedy Attribute Selection
# ============================================================================
def preference_gap(model, tok, prompt: str, y_w: str, y_l: str, attrs: List[str]) -> float:
    """gap(x, S) = log P(y_w|x,S) - log P(y_l|x,S)"""
    prompt_with_attrs = make_attr_prompt(prompt, attrs)
    formatted_prompt = build_prompt(tok, prompt_with_attrs, BASE_SYS, add_generation_prompt=True)
    logprob_w = avg_logprob(model, tok, formatted_prompt, y_w)
    logprob_l = avg_logprob(model, tok, formatted_prompt, y_l)
    return logprob_w - logprob_l


def ratio_normalized_objective(
    model, tok, prompt: str, y_w: str, y_l: str, attrs: List[str],
    baseline_logprob_w: float = None, baseline_logprob_l: float = None,
) -> float:
    """
    Baseline-anchored objective:
    obj(A) = (logP(y_w|x,A) - logP(y_l|x,A)) - (logP(y_w|x) - logP(y_l|x))
    """
    if baseline_logprob_w is None or baseline_logprob_l is None:
        prompt_base = make_attr_prompt(prompt, [])
        formatted_base = build_prompt(tok, prompt_base, BASE_SYS, add_generation_prompt=True)
        baseline_logprob_w = avg_logprob(model, tok, formatted_base, y_w)
        baseline_logprob_l = avg_logprob(model, tok, formatted_base, y_l)

    prompt_attrs = make_attr_prompt(prompt, attrs)
    formatted_attrs = build_prompt(tok, prompt_attrs, BASE_SYS, add_generation_prompt=True)
    logprob_w_attrs = avg_logprob(model, tok, formatted_attrs, y_w)
    logprob_l_attrs = avg_logprob(model, tok, formatted_attrs, y_l)

    return (logprob_w_attrs - logprob_l_attrs) - (baseline_logprob_w - baseline_logprob_l)


def greedy_select_attrs(
    model, tok, prompt: str, y_w: str, y_l: str,
    k: int = 5, candidate_attrs: List[str] = None
) -> Tuple[List[str], float]:
    """Greedy selection to maximize baseline-anchored objective."""
    if candidate_attrs is None:
        candidate_attrs = ATTRIBUTES

    prompt_base = make_attr_prompt(prompt, [])
    formatted_base = build_prompt(tok, prompt_base, BASE_SYS, add_generation_prompt=True)
    baseline_logprob_w = avg_logprob(model, tok, formatted_base, y_w)
    baseline_logprob_l = avg_logprob(model, tok, formatted_base, y_l)

    cache = {}

    def compute_objective(attrs: List[str]) -> float:
        key = tuple(sorted(attrs))
        if key in cache:
            return cache[key]
        obj = ratio_normalized_objective(
            model, tok, prompt, y_w, y_l, attrs,
            baseline_logprob_w=baseline_logprob_w,
            baseline_logprob_l=baseline_logprob_l
        )
        cache[key] = obj
        return obj

    S = []
    remaining = list(candidate_attrs)
    num_to_select = min(k, len(remaining))

    for _ in range(num_to_select):
        best_attr = None
        best_obj = float("-inf")
        for attr in remaining:
            cand = S + [attr]
            obj = compute_objective(cand)
            if obj > best_obj:
                best_obj = obj
                best_attr = attr
        if best_attr is not None:
            S.append(best_attr)
            remaining.remove(best_attr)

    final_obj = compute_objective(S) if S else compute_objective([])
    return S, float(final_obj)


# ============================================================================
# Embedding computation
# ============================================================================
def compute_embedding(embed_model: SentenceTransformer, prompt_text: str) -> np.ndarray:
    return embed_model.encode(prompt_text, convert_to_numpy=True, normalize_embeddings=True)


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


def _sff_row_to_pair(row: dict):
    """
    Convert one SFF comparison row to EXACT expected pair dict:
      {"prompt": ..., "chosen_text": ..., "rejected_text": ..., "prompt_id": ...}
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
# SFF HF Loader (optional)
# ============================================================================
def load_sff_from_hf(
    dataset_name: str,
    config_name: str,
    split_train: str,
    split_test: str,
) -> Tuple[Dict[str, List[dict]], Dict[str, List[dict]]]:
    """
    Load SFF comparisons from HuggingFace datasets.
    Requires: pip install datasets
    """
    try:
        from datasets import load_dataset
    except Exception as e:
        raise RuntimeError(
            "You set --data_format sff_hf but `datasets` is not available. "
            "Please `pip install datasets`."
        ) from e

    ds_train = load_dataset(dataset_name, config_name, split=split_train)
    ds_test = load_dataset(dataset_name, config_name, split=split_test)

    train_by_user = defaultdict(list)
    test_by_user = defaultdict(list)

    for r in ds_train:
        uid = str(r.get("worker") or "")
        if not uid:
            continue
        pair = _sff_row_to_pair(r)
        if pair is not None:
            train_by_user[uid].append(pair)

    for r in ds_test:
        uid = str(r.get("worker") or "")
        if not uid:
            continue
        pair = _sff_row_to_pair(r)
        if pair is not None:
            test_by_user[uid].append(pair)

    return dict(train_by_user), dict(test_by_user)


# ============================================================================
# Training index: build {prompt, embedding, S_j} for all training samples
# ============================================================================
def build_training_index(
    model, tok, embed_model: SentenceTransformer,
    train_pairs: List[Dict],
    k: int = 5,
    min_score: float = 0.0
) -> Dict:
    """
    Build training index with greedy-selected attribute subsets.

    Filtering:
      1) Drop samples with objective < min_score.
      2) Dedup: for identical prompt_id (if exists) else prompt text, keep highest objective.
    """
    print(f"\n[Training Index] Greedy selecting attributes (k={k}) for each sample...")
    print(f"[Training Index] Filtering: keep objective >= {min_score}")
    print(f"[Training Index] Dedup: for identical prompt_id (if exists) else prompt text, keep highest objective")

    best_by_key: Dict[str, Dict] = {}
    dropped_low = 0
    replaced_by_better = 0

    for row in tqdm(train_pairs, desc="Building training index", leave=False):
        prompt = row["prompt"]
        y_w = row["chosen_text"]
        y_l = row["rejected_text"]

        key = row.get("prompt_id") or prompt.strip()

        S_j, obj_j = greedy_select_attrs(model, tok, prompt, y_w, y_l, k=k)

        if obj_j < min_score:
            dropped_low += 1
            continue

        prev = best_by_key.get(key, None)
        if prev is None or obj_j > prev["objective"]:
            if prev is not None:
                replaced_by_better += 1
            best_by_key[key] = {
                "prompt": prompt,
                "chosen_text": y_w,
                "rejected_text": y_l,
                "attrs": S_j,
                "objective": float(obj_j),
            }

    kept = len(best_by_key)
    if kept == 0:
        print(f"[Training Index] WARNING: no training samples left after filtering+dedup (min_score={min_score}).")
        return {
            "prompts": [],
            "chosen_texts": [],
            "rejected_texts": [],
            "embeddings": np.zeros((0, 1), dtype=np.float32),
            "attr_subsets": [],
            "objectives": [],
        }

    prompts, chosen_texts, rejected_texts = [], [], []
    embeddings, attr_subsets, objectives = [], [], []

    for rec in tqdm(best_by_key.values(), desc="Embedding kept samples", leave=False):
        p = rec["prompt"]
        emb = compute_embedding(embed_model, p)
        prompts.append(p)
        chosen_texts.append(rec["chosen_text"])
        rejected_texts.append(rec["rejected_text"])
        embeddings.append(emb)
        attr_subsets.append(rec["attrs"])
        objectives.append(rec["objective"])

    index = {
        "prompts": prompts,
        "chosen_texts": chosen_texts,
        "rejected_texts": rejected_texts,
        "embeddings": np.array(embeddings),
        "attr_subsets": attr_subsets,
        "objectives": objectives
    }

    print(f"Training index built: {len(prompts)} kept")
    print(f"  Dropped for low score: {dropped_low}")
    print(f"  Replaced by better duplicate: {replaced_by_better}")
    print(f"  Embedding shape: {index['embeddings'].shape}")
    print(f"  Avg attributes per sample: {np.mean([len(S) for S in attr_subsets]):.1f}")
    print(f"  Avg objective value: {np.mean(objectives):.4f}")

    return index


# ============================================================================
# Similarity-based retrieval
# ============================================================================
def retrieve_most_similar(
    query_prompt: str,
    embed_model: SentenceTransformer,
    train_index: Dict
) -> Tuple[int, float, str, List[str]]:
    """Top-1 retrieval: exactly one train item is used for each test prompt."""
    query_emb = compute_embedding(embed_model, query_prompt).reshape(1, -1)
    train_embs = train_index["embeddings"]
    sims = cosine_similarity(query_emb, train_embs)[0]
    best_idx = int(np.argmax(sims))
    best_sim = float(sims[best_idx])
    matched_prompt = train_index["prompts"][best_idx]
    S_match = train_index["attr_subsets"][best_idx]
    return best_idx, best_sim, matched_prompt, S_match


def retrieve_topk_similar(
    query_prompt: str,
    embed_model: SentenceTransformer,
    train_index: Dict,
    topk: int = 5
):
    """
    Return top-k matches sorted by cosine similarity desc.
    Output: list of dicts: [{idx, sim, prompt, attrs, objective}, ...]
    """
    query_emb = compute_embedding(embed_model, query_prompt).reshape(1, -1)
    train_embs = train_index["embeddings"]
    sims = cosine_similarity(query_emb, train_embs)[0]

    if len(sims) == 0:
        return []

    k = min(topk, len(sims))
    top_idx = np.argpartition(-sims, k - 1)[:k]
    top_idx = top_idx[np.argsort(-sims[top_idx])]

    out = []
    for idx in top_idx:
        out.append({
            "idx": int(idx),
            "sim": float(sims[idx]),
            "prompt": train_index["prompts"][idx],
            "attrs": train_index["attr_subsets"][idx],
            "objective": float(train_index["objectives"][idx]) if "objectives" in train_index else None
        })
    return out


# ============================================================================
# Direct generation with attribute injection (optional sanity check)
# ============================================================================
def generate_with_attrs(
    model, tok, prompt_text, attrs: List[str],
    max_new_tokens=150, temperature=0.7, top_k=50, top_p=0.95,
    seed=None
):
    if seed is not None:
        torch.manual_seed(seed)

    prompt_with_attrs = make_attr_prompt(prompt_text, attrs)
    full_prompt = build_prompt(tok, prompt_with_attrs, BASE_SYS, add_generation_prompt=True)
    inputs = tok(full_prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        do_sample=True,
        pad_token_id=tok.eos_token_id
    )
    generated_ids = outputs[0][inputs.input_ids.shape[1]:]
    return tok.decode(generated_ids, skip_special_tokens=True)


# ============================================================================
# Evaluation with similarity-based retrieval
# ============================================================================
def evaluate_similarity_based(
    model, tok, embed_model: SentenceTransformer,
    test_pairs: List[Dict],
    train_index: Dict,
    k_attrs: int,
    num_gen_samples=0,
    gen_params=None,
    seed=0,
    verbose_obj_match=False
):
    if gen_params is None:
        gen_params = dict(max_new_tokens=150, temperature=0.7, top_k=50, top_p=0.95)

    correct, total = 0, 0
    samples = []
    obj_match_positive_count = 0
    score_total_count = 0

    gen_indices = set()
    if num_gen_samples > 0 and len(test_pairs) > 0:
        gen_indices = set(random.sample(range(len(test_pairs)), min(num_gen_samples, len(test_pairs))))

    for i, row in enumerate(tqdm(test_pairs, desc="Similarity-based eval", leave=False)):
        prompt = row["prompt"]
        y_w = row["chosen_text"]
        y_l = row["rejected_text"]

        match_idx, similarity, matched_prompt, S_match = retrieve_most_similar(prompt, embed_model, train_index)

        obj_match = None
        if k_attrs > 0:
            obj_match = ratio_normalized_objective(model, tok, prompt, y_w, y_l, attrs=S_match)
            if verbose_obj_match:
                print(f"[obj_match] {obj_match:.4f} | sim={similarity:.4f} | attrs={S_match}")
            if obj_match > 0:
                obj_match_positive_count += 1
            score_total_count += 1

        gap = preference_gap(model, tok, prompt, y_w, y_l, S_match)
        is_correct = (gap > 0)
        correct += int(is_correct)
        total += 1

        if i in gen_indices:
            y_base = generate_with_attrs(model, tok, prompt, [], seed=seed + i, **gen_params)
            y_ours = generate_with_attrs(model, tok, prompt, S_match, seed=seed + i, **gen_params)

            sample = {
                "test_prompt": prompt,
                "matched_train_prompt": matched_prompt,
                "cosine_sim": float(similarity),
                "matched_idx": int(match_idx),
                "matched_attrs": S_match,
                "y_base": y_base,
                "y_ours": y_ours,
                "pairwise_gap": float(gap),
                "pairwise_correct": bool(is_correct),
            }
            if obj_match is not None:
                sample["obj_match"] = float(obj_match)
                sample["obj_match_positive"] = bool(obj_match > 0)
            samples.append(sample)

    accuracy = correct / total if total else 0.0
    obj_pos_rate = obj_match_positive_count / score_total_count if score_total_count else 0.0
    return {
        "pairwise_accuracy": accuracy,
        "correct": correct,
        "total": total,
        "obj_match_positive_rate": obj_pos_rate,
        "obj_match_positive_count": obj_match_positive_count,
        "score_total_count": score_total_count,
        "samples": samples
    }


# ============================================================================
# DeepDive Analysis (TRAIN + RETRIEVAL)
# ============================================================================
def jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if len(sa) == 0 and len(sb) == 0:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def analyze_training_index(train_index: Dict, topn: int = 10):
    """
    Analyze commonality/differences among optimal attribute subsets on training set.
    """
    attr_subsets = train_index["attr_subsets"]
    objectives = np.array(train_index["objectives"], dtype=float) if len(train_index["objectives"]) else None

    freq = Counter()
    for S in attr_subsets:
        freq.update(S)

    subset_counter = Counter(tuple(S) for S in attr_subsets)

    pair_counter = Counter()
    for S in attr_subsets:
        S = list(S)
        for i in range(len(S)):
            for j in range(i + 1, len(S)):
                pair = tuple(sorted([S[i], S[j]]))
                pair_counter[pair] += 1

    n = len(attr_subsets)
    if n <= 1:
        avg_j = 1.0
        j_stats = (1.0, 1.0, 1.0)
    else:
        pairs = []
        if n <= 200:
            for i in range(n):
                for j in range(i + 1, n):
                    pairs.append(jaccard(attr_subsets[i], attr_subsets[j]))
        else:
            rng = np.random.RandomState(0)
            for _ in range(5000):
                i, j = rng.randint(0, n), rng.randint(0, n)
                if i == j:
                    continue
                pairs.append(jaccard(attr_subsets[i], attr_subsets[j]))
        pairs = np.array(pairs, dtype=float)
        avg_j = float(pairs.mean())
        j_stats = (float(np.min(pairs)), float(np.median(pairs)), float(np.max(pairs)))

    obj_stats = None
    if objectives is not None and len(objectives) > 0:
        obj_stats = {
            "mean": float(objectives.mean()),
            "std": float(objectives.std()),
            "min": float(objectives.min()),
            "median": float(np.median(objectives)),
            "max": float(objectives.max()),
            "pos_rate": float((objectives > 0).mean())
        }

    print("\n" + "-" * 80)
    print("[TRAINING ANALYSIS] Optimal attribute subsets on TRAIN index")
    print(f"Train kept samples: {len(attr_subsets)}")

    print("\nTop attributes (frequency):")
    for a, c in freq.most_common(topn):
        print(f"  {a:>22s}: {c}")

    print("\nTop exact subsets (most common combos):")
    for s, c in subset_counter.most_common(min(topn, len(subset_counter))):
        print(f"  {list(s)}  -> {c} times")

    print("\nTop co-occurring attribute pairs:")
    for (a, b), c in pair_counter.most_common(topn):
        print(f"  ({a}, {b}) -> {c}")

    print("\nSubset diversity (Jaccard among subsets):")
    print(f"  avg_jaccard = {avg_j:.4f}  (min/median/max = {j_stats[0]:.4f}/{j_stats[1]:.4f}/{j_stats[2]:.4f})")

    if obj_stats is not None:
        print("\nObjective stats over TRAIN samples:")
        print(f"  mean={obj_stats['mean']:.4f}, std={obj_stats['std']:.4f}, median={obj_stats['median']:.4f}")
        print(f"  min={obj_stats['min']:.4f}, max={obj_stats['max']:.4f}, pos_rate={obj_stats['pos_rate']:.3f}")


def analyze_inference_retrieval(
    test_pairs: List[Dict],
    embed_model: SentenceTransformer,
    train_index: Dict,
    topk: int = 5,
    print_examples: int = 5
):
    """
    Analyze retrieval behavior on TEST:
      - how many distinct train items are retrieved as top-1
      - whether retrieval is concentrated on a few train prompts
      - stability vs top-2 gap
      - which train items appear in top-k across tests
    """
    if len(test_pairs) == 0 or len(train_index["prompts"]) == 0:
        print("\n[INFERENCE ANALYSIS] Skipped (empty test or empty train index).")
        return

    matched_top1 = []
    top1_sims = []
    top2_gaps = []
    topk_coverage = Counter()

    for row in test_pairs:
        prompt = row["prompt"]
        top = retrieve_topk_similar(prompt, embed_model, train_index, topk=topk)
        if not top:
            continue

        top1 = top[0]
        matched_top1.append(top1["idx"])
        top1_sims.append(top1["sim"])

        if len(top) >= 2:
            top2_gaps.append(top[0]["sim"] - top[1]["sim"])
        else:
            top2_gaps.append(float("nan"))

        for item in top:
            topk_coverage[item["idx"]] += 1

    matched_counter = Counter(matched_top1)
    distinct_top1 = len(matched_counter)
    ntest = len(test_pairs)

    print("\n" + "-" * 80)
    print("[INFERENCE ANALYSIS] Retrieval on TEST prompts")
    print(f"Test samples: {ntest}")
    print(f"Top-1 retrieved DISTINCT train items: {distinct_top1} / {len(train_index['prompts'])}")

    print("\nTop-1 retrieval concentration (most-hit train indices):")
    for idx, c in matched_counter.most_common(10):
        print(f"  train_idx={idx:4d}  hit={c:4d}  hit_rate={c/ntest:.3f}")

    top1_sims = np.array(top1_sims, dtype=float)
    top2_gaps = np.array(top2_gaps, dtype=float)

    if len(top1_sims) > 0:
        print("\nSimilarity stats:")
        print(f"  top1_sim: mean={top1_sims.mean():.4f}, median={np.median(top1_sims):.4f}, min={top1_sims.min():.4f}, max={top1_sims.max():.4f}")

    if np.isfinite(top2_gaps).any():
        finite = top2_gaps[np.isfinite(top2_gaps)]
        print(f"  top1-top2 gap: mean={finite.mean():.4f}, median={np.median(finite):.4f}, min={finite.min():.4f}, max={finite.max():.4f}")
        print(f"  gap < 0.01 rate: {(finite < 0.01).mean():.3f}")
        print(f"  gap < 0.02 rate: {(finite < 0.02).mean():.3f}")

    print("\nTop-k coverage (which train items appear in top-k across tests):")
    covered = len(topk_coverage)
    print(f"  distinct train items appearing in top-{topk}: {covered}")
    for idx, c in topk_coverage.most_common(10):
        print(f"  train_idx={idx:4d} appears_in_top{topk}={c:4d}  rate={c/ntest:.3f}")

    if print_examples > 0:
        rng = np.random.RandomState(0)
        pick = rng.choice(np.arange(ntest), size=min(print_examples, ntest), replace=False)
        print("\nExample retrievals:")
        for i in pick:
            row = test_pairs[int(i)]
            top = retrieve_topk_similar(row["prompt"], embed_model, train_index, topk=topk)
            print("\n" + "." * 60)
            print(f"[Example {int(i)}] TEST prompt head: {row['prompt'][:120].replace('\\n',' ')}...")
            for r, item in enumerate(top[:min(topk, 5)]):
                print(f"  rank{r+1}: idx={item['idx']}, sim={item['sim']:.4f}, attrs={item['attrs']}, obj={item['objective']}")
            if len(top) >= 2:
                same = set(top[0]["attrs"]) == set(top[1]["attrs"])
                print(f"  top1_attrs == top2_attrs ? {same}")


# ============================================================================
# Main
# ============================================================================
def main():
    start_time = time.time()
    start_datetime = datetime.now()

    ap = argparse.ArgumentParser(description="Similarity-based Greedy Attribute Injection (EXACT-style)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--embed_model", type=str, default="BAAI/bge-small-en-v1.5")

    # Data inputs
    ap.add_argument("--data_format", type=str, default="sff_jsonl",
                    choices=["sff_jsonl", "sff_hf", "prism"],
                    help="sff_jsonl: load <sff_dir>/train.jsonl + test.jsonl; "
                         "sff_hf: load HF dataset openai/summarize_from_feedback (comparisons); "
                         "prism: load PRISM dict json")
    ap.add_argument("--sff_dir", type=str, default="./sff_user10_pairs20_50",
                    help="Dir containing train.jsonl/test.jsonl when --data_format=sff_jsonl")
    ap.add_argument("--data_json", type=str, default="prism/selected_prism_user_pairs.json",
                    help="Used when --data_format=prism")

    # HF datasets loader args (optional)
    ap.add_argument("--sff_hf_dataset", type=str, default="openai/summarize_from_feedback")
    ap.add_argument("--sff_hf_config", type=str, default="comparisons",
                    help="Config name for HF dataset (often 'comparisons').")
    ap.add_argument("--sff_hf_split_train", type=str, default="train")
    ap.add_argument("--sff_hf_split_test", type=str, default="validation")

    ap.add_argument("--num_users", type=int, default=10)
    ap.add_argument("--k_attrs", type=int, default=3)
    ap.add_argument("--train_ratio", type=float, default=0.8, help="Only used for PRISM (SFF already split)")
    ap.add_argument("--num_gen_samples", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=150)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_train_score", type=float, default=0)

    # DeepDive controls
    ap.add_argument("--deep_dive", action="store_true",
                    help="If set, pick ONE user (random seeded or specified) and run detailed TRAIN+RETRIEVAL analysis.")
    ap.add_argument("--deep_dive_user", type=str, default="",
                    help="If non-empty, deep-dive on this specific user_id (must be in selected user_ids).")
    ap.add_argument("--deep_dive_topk", type=int, default=5,
                    help="Top-k retrieval size for deep-dive analysis.")
    ap.add_argument("--deep_dive_examples", type=int, default=5,
                    help="How many example test prompts to print in deep-dive retrieval analysis.")
    ap.add_argument("--verbose_obj_match", action="store_true",
                    help="Print per-test obj_match during evaluation (can be noisy).")

    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 80)
    print("Similarity-based Greedy Attribute Injection (EXACT-style)")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Embedding model: {args.embed_model}")
    print(f"Data format: {args.data_format}")
    print(f"Num users: {args.num_users}")
    print(f"k_attrs: {args.k_attrs}")
    print(f"min_train_score: {args.min_train_score}")
    print(f"num_gen_samples: {args.num_gen_samples}")
    print(f"deep_dive: {args.deep_dive}")
    print("=" * 80)

    # Load LLM
    print(f"\nLoading LLM: {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    model.eval()

    # Load embedding model
    print(f"\nLoading embedding model: {args.embed_model} ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = SentenceTransformer(args.embed_model, device=device)
    print(f"  Embedding dim: {embed_model.get_sentence_embedding_dimension()}")

    # Load data (SFF or PRISM) and construct user list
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

    elif args.data_format == "sff_hf":
        print("\nLoading SFF from HuggingFace datasets:")
        print(f"  dataset={args.sff_hf_dataset}, config={args.sff_hf_config}")
        print(f"  train_split={args.sff_hf_split_train}, test_split={args.sff_hf_split_test}")
        train_by_user, test_by_user = load_sff_from_hf(
            dataset_name=args.sff_hf_dataset,
            config_name=args.sff_hf_config,
            split_train=args.sff_hf_split_train,
            split_test=args.sff_hf_split_test,
        )

        valid_users = [u for u in train_by_user.keys() if u in test_by_user and len(test_by_user[u]) > 0]
        valid_users = sorted(valid_users)
        random.Random(args.seed).shuffle(valid_users)
        user_ids = valid_users[:args.num_users]

        print(f"SFF users: total_valid={len(valid_users)}, using={len(user_ids)}")
        if len(user_ids) == 0:
            raise RuntimeError("No valid SFF users found (need both train and non-empty test).")

    else:
        print(f"\nLoading PRISM json from: {args.data_json}")
        data = json.load(open(args.data_json, "r"))
        user_ids = list(data.keys())[:args.num_users]
        if len(user_ids) == 0:
            raise RuntimeError("No users found in PRISM json.")

    # DeepDive user selection
    if args.deep_dive:
        if args.deep_dive_user:
            if args.deep_dive_user not in user_ids:
                raise RuntimeError(f"--deep_dive_user={args.deep_dive_user} not in selected user_ids (size={len(user_ids)}).")
            deep_uid = args.deep_dive_user
        else:
            rng = random.Random(args.seed + 123)
            deep_uid = rng.choice(user_ids)
        print(f"\n[DeepDive] Picked user_id = {deep_uid}")
        user_ids = [deep_uid]

    # Result collection
    all_accuracies = []
    all_samples = []
    total_correct = 0
    total_pairs = 0
    total_obj_match_positive = 0
    total_obj_samples = 0

    gen_params = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": 50,
        "top_p": 0.95
    }

    for uid in tqdm(user_ids, desc="Users"):
        # get train/test pairs per user
        if args.data_format in ("sff_jsonl", "sff_hf"):
            train_pairs = train_by_user.get(uid, [])
            test_pairs = test_by_user.get(uid, [])
        else:
            pairs = data[uid]
            if len(pairs) < 6:
                continue
            pairs = list(pairs)
            random.shuffle(pairs)
            train_n = max(1, int(len(pairs) * args.train_ratio))
            train_pairs = pairs[:train_n]
            test_pairs = pairs[train_n:]

        if len(test_pairs) == 0 or len(train_pairs) == 0:
            continue

        print(f"\n{'='*80}")
        print(f"User: {uid}")
        print(f"Train: {len(train_pairs)}, Test: {len(test_pairs)}")

        train_index = build_training_index(
            model, tok, embed_model,
            train_pairs,
            k=args.k_attrs,
            min_score=args.min_train_score
        )
        if len(train_index["prompts"]) == 0:
            print(f"[WARNING] Skip user {uid}: empty train index after filtering.")
            continue

        # DeepDive: TRAIN + RETRIEVAL analysis
        if args.deep_dive:
            analyze_training_index(train_index, topn=10)
            analyze_inference_retrieval(
                test_pairs=test_pairs,
                embed_model=embed_model,
                train_index=train_index,
                topk=args.deep_dive_topk,
                print_examples=args.deep_dive_examples
            )

        results = evaluate_similarity_based(
            model, tok, embed_model,
            test_pairs, train_index,
            k_attrs=args.k_attrs,
            num_gen_samples=args.num_gen_samples,
            gen_params=gen_params,
            seed=args.seed,
            verbose_obj_match=args.verbose_obj_match
        )

        acc = results["pairwise_accuracy"]
        correct = results["correct"]
        total = results["total"]
        obj_pos_cnt = results.get("obj_match_positive_count", 0)
        score_total = results.get("score_total_count", 0)

        print(f"\nPairwise Accuracy: {acc:.4f} ({correct}/{total})")
        if args.k_attrs > 0:
            denom = score_total if score_total else total
            print(f"Obj Positive Rate (obj_match > 0): {results['obj_match_positive_rate']:.4f} ({obj_pos_cnt}/{denom})")

        all_accuracies.append(acc)
        total_correct += correct
        total_pairs += total
        if args.k_attrs > 0:
            total_obj_match_positive += obj_pos_cnt
            total_obj_samples += (score_total if score_total else total)

        for s in results["samples"]:
            s["user_id"] = uid
            all_samples.append(s)

        if len(results["samples"]) > 0:
            s = results["samples"][0]
            print("\nSample match:")
            print(f"  Test prompt: {s['test_prompt'][:80]}...")
            print(f"  Matched train: {s['matched_train_prompt'][:80]}...")
            print(f"  Similarity: {s['cosine_sim']:.4f}")
            print(f"  Matched attrs: {s['matched_attrs']}")

    print("\n" + "=" * 80)
    print("OVERALL RESULTS")
    print("=" * 80)

    if len(all_accuracies) == 0 or total_pairs == 0:
        print("No valid users evaluated.")
        return

    acc_arr = np.array(all_accuracies)
    pooled_acc = total_correct / total_pairs
    pooled_obj_pos = total_obj_match_positive / total_obj_samples if total_obj_samples else 0.0

    print("\nPairwise Accuracy:")
    print(f"  Per-user mean: {acc_arr.mean():.4f}")
    print(f"  Pooled: {pooled_acc:.4f} ({total_correct}/{total_pairs})")
    print(f"  Median: {np.median(acc_arr):.4f}")
    print(f"  Std: {acc_arr.std():.4f}")
    print(f"  Min: {acc_arr.min():.4f}")
    print(f"  Max: {acc_arr.max():.4f}")

    if args.k_attrs > 0:
        print("\nObj Positive Rate (obj_match > 0):")
        print(f"  Pooled: {pooled_obj_pos:.4f} ({total_obj_match_positive}/{total_obj_samples})")

    # Save outputs
    os.makedirs("exact_method/results", exist_ok=True)
    os.makedirs("exact_method/samples", exist_ok=True)

    end_time = time.time()
    runtime_seconds = end_time - start_time
    runtime_minutes = runtime_seconds / 60
    runtime_hours = runtime_minutes / 60
    timestamp = datetime.now().strftime("%m%d%H%M")
    model_name = args.model.split("/")[-1].replace("-Instruct", "").replace("-instruct", "").replace("-it", "")

    summary_file = f"exact_method/results/exact_similarity_{args.data_format}_{model_name}_k{args.k_attrs}_{len(all_accuracies)}users_{timestamp}.json"
    with open(summary_file, "w") as f:
        json.dump({
            "method": "exact_similarity_attribute_injection",
            "data_format": args.data_format,
            "config": vars(args),
            "runtime": {
                "start_time": start_datetime.strftime("%Y-%m-%d %H:%M:%S"),
                "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "runtime_seconds": float(runtime_seconds),
                "runtime_minutes": float(runtime_minutes),
                "runtime_hours": float(runtime_hours),
            },
            "main_metric": {
                "per_user_mean": float(acc_arr.mean()),
                "pooled_accuracy": float(pooled_acc),
                "pooled_correct": int(total_correct),
                "pooled_total": int(total_pairs),
            },
            "obj_positive_rate": {
                "pooled_obj_match_positive_rate": float(pooled_obj_pos),
                "pooled_obj_match_positive": int(total_obj_match_positive),
                "pooled_total": int(total_obj_samples),
            },
            "per_user": {"accuracies": [float(x) for x in all_accuracies]},
        }, f, indent=2)
    print(f"\nSummary saved to: {summary_file}")

    samples_file = f"exact_method/samples/exact_similarity_{args.data_format}_{model_name}_k{args.k_attrs}_{len(all_accuracies)}users_{timestamp}.jsonl"
    with open(samples_file, "w") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"Samples saved to: {samples_file}")
    print(f"[Runtime] {int(runtime_hours)}h {int(runtime_minutes % 60)}m {int(runtime_seconds % 60)}s")


if __name__ == "__main__":
    main()

