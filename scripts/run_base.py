#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
History-Injection Prompt Engineering Baseline (EXACT-style evaluation on same SFF split)

Fix included:
- Some chat templates (e.g., Gemma) do NOT support role="system" and will throw:
    jinja2.exceptions.TemplateError: System role not supported
  We now auto-fallback: try system+user; if fails, merge system text into user.

Run (SFF local split):
  python history_inject_choice_eval.py \
    --data_format sff_jsonl \
    --sff_dir ./sff_user10_pairs20_50 \
    --num_users 10 \
    --model Qwen/Qwen2.5-7B-Instruct \
    --seed 0 \
    --max_history_pairs 200 \
    --max_history_chars 20000 \
    --num_samples_to_save 0

Dependencies:
  pip install torch transformers numpy tqdm jinja2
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
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

from jinja2.exceptions import TemplateError


# ============================================================================
# Base definitions
# ============================================================================
BASE_SYS = "You are an AI assistant."

# A system template that includes history + instruction for A/B choice.
# You can tweak this template freely.
SYSTEM_TEMPLATE = """You are helping predict a specific user's preferences based on their past choices.

Below are the user's past preference comparisons. Each item contains:
- Prompt
- Preferred response (what the user chose)
- Dispreferred response (what the user rejected)

Use these examples to infer the user's taste and selection criteria.

{history_block}

Now you will be given a NEW prompt and two candidate responses (Option A and Option B).
Your task: output exactly ONE character: 'A' or 'B' (no extra words), indicating which option this user would prefer.
"""


def build_prompt(tok, sys_text: str, user_text: str, add_generation_prompt: bool = True) -> str:
    """
    Chat-template formatting with robust fallback.

    Some models' chat templates do NOT support "system" role (e.g., Gemma),
    causing: TemplateError: System role not supported.

    Strategy:
      1) Try standard system+user messages
      2) If TemplateError -> merge sys_text into user message and use user-only
    """
    messages = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_text},
    ]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    except TemplateError:
        merged_user = (sys_text.strip() + "\n\n" + user_text.strip()).strip()
        messages2 = [{"role": "user", "content": merged_user}]
        return tok.apply_chat_template(messages2, tokenize=False, add_generation_prompt=add_generation_prompt)


@torch.no_grad()
def avg_logprob(model, tok, full_prompt: str, answer: str) -> float:
    """
    Average log prob of answer tokens given prompt. Returns -loss (mean NLL over answer tokens).
    For single-token answers like 'A'/'B', this is effectively comparable.
    """
    if not isinstance(answer, str):
        answer = str(answer)

    full_text = full_prompt + "\n" + answer
    full_enc = tok(full_text, return_tensors="pt", add_special_tokens=False)
    full_ids = full_enc.input_ids
    full_attention_mask = full_enc.attention_mask

    prompt_enc = tok(full_prompt, return_tensors="pt", add_special_tokens=False)
    prompt_len = prompt_enc.input_ids.shape[1]

    labels = full_ids.clone()
    labels[:, :prompt_len] = -100

    out = model(
        input_ids=full_ids.to(model.device),
        attention_mask=full_attention_mask.to(model.device),
        labels=labels.to(model.device),
    )
    return -float(out.loss)


# ============================================================================
# SFF JSONL Loader (same as your exact_sff_main.py)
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
    Convert one SFF comparison row to:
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


def load_sff_from_hf(dataset_name: str, config_name: str, split_train: str, split_test: str):
    try:
        from datasets import load_dataset
    except Exception as e:
        raise RuntimeError(
            "You set --data_format sff_hf but `datasets` is not available. Please `pip install datasets`."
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
# History injection "training index"
# ============================================================================
def build_history_block(
    train_pairs: List[Dict],
    max_history_pairs: int = 200,
    max_history_chars: int = 20000,
) -> str:
    """
    Build a history block string from training preference pairs.

    Notes:
    - This is your "training index": it contains ALL training data (subject to truncation limits).
    - Truncation is done by:
        1) keep at most max_history_pairs
        2) keep total chars <= max_history_chars (hard cap)
    """
    pairs = train_pairs[:max_history_pairs]

    chunks = []
    total_chars = 0

    for i, row in enumerate(pairs, start=1):
        prompt = row["prompt"].strip()
        pref = row["chosen_text"].strip()
        disp = row["rejected_text"].strip()

        entry = (
            f"[History {i}]\n"
            f"Prompt:\n{prompt}\n\n"
            f"Preferred response:\n{pref}\n\n"
            f"Dispreferred response:\n{disp}\n"
            f"{'-'*40}\n"
        )

        if total_chars + len(entry) > max_history_chars:
            break

        chunks.append(entry)
        total_chars += len(entry)

    if not chunks:
        return "(No usable history examples.)"

    return "".join(chunks)


def make_sys_prompt_with_history(train_pairs: List[Dict], max_history_pairs: int, max_history_chars: int) -> str:
    history_block = build_history_block(
        train_pairs=train_pairs,
        max_history_pairs=max_history_pairs,
        max_history_chars=max_history_chars,
    )
    return SYSTEM_TEMPLATE.format(history_block=history_block)


# ============================================================================
# Evaluation: A/B choice scoring
# ============================================================================
def build_choice_user_text(test_prompt: str, option_a: str, option_b: str) -> str:
    return (
        f"NEW Prompt:\n{test_prompt.strip()}\n\n"
        f"Option A:\n{option_a.strip()}\n\n"
        f"Option B:\n{option_b.strip()}\n\n"
        f"Answer with exactly 'A' or 'B'."
    )


@torch.no_grad()
def score_choice_AB(model, tok, sys_text: str, test_prompt: str, option_a: str, option_b: str) -> Tuple[float, float]:
    """
    Return (logprob_A, logprob_B) under the same (sys_text + user_text) context.
    """
    user_text = build_choice_user_text(test_prompt, option_a, option_b)
    full_prompt = build_prompt(tok, sys_text=sys_text, user_text=user_text, add_generation_prompt=True)

    lp_A = avg_logprob(model, tok, full_prompt, "A")
    lp_B = avg_logprob(model, tok, full_prompt, "B")
    return lp_A, lp_B


def evaluate_user_history_injection(
    model, tok,
    train_pairs: List[Dict],
    test_pairs: List[Dict],
    seed: int = 0,
    max_history_pairs: int = 200,
    max_history_chars: int = 20000,
    num_samples_to_save: int = 0,
):
    """
    For each test pair:
      - Inject history into system (or merged into user if system unsupported)
      - Present (test_prompt, chosen, rejected) as Option A/B (randomly permuted)
      - Score logprob('A') vs logprob('B')
      - Correct if higher score corresponds to ground-truth preferred option
    """
    rng = random.Random(seed)
    sys_text = make_sys_prompt_with_history(train_pairs, max_history_pairs, max_history_chars)

    correct = 0
    total = 0
    samples = []

    save_indices = set()
    if num_samples_to_save > 0 and len(test_pairs) > 0:
        save_indices = set(rng.sample(range(len(test_pairs)), min(num_samples_to_save, len(test_pairs))))

    for i, row in enumerate(tqdm(test_pairs, desc="History-injection eval", leave=False)):
        prompt = row["prompt"]
        chosen = row["chosen_text"]
        rejected = row["rejected_text"]

        # Randomize A/B order to avoid positional bias
        if rng.random() < 0.5:
            option_a, option_b = chosen, rejected
            gold = "A"
        else:
            option_a, option_b = rejected, chosen
            gold = "B"

        lp_A, lp_B = score_choice_AB(model, tok, sys_text, prompt, option_a, option_b)
        pred = "A" if lp_A > lp_B else "B"

        is_correct = (pred == gold)
        correct += int(is_correct)
        total += 1

        if i in save_indices:
            samples.append({
                "test_prompt": prompt,
                "gold": gold,
                "pred": pred,
                "logprob_A": float(lp_A),
                "logprob_B": float(lp_B),
                "history_pairs_used": int(min(len(train_pairs), max_history_pairs)),
                "history_char_cap": int(max_history_chars),
                "option_A": option_a,
                "option_B": option_b,
            })

    acc = correct / total if total else 0.0
    return {
        "pairwise_accuracy": acc,
        "correct": correct,
        "total": total,
        "samples": samples,
    }


# ============================================================================
# Main
# ============================================================================
def main():
    start_time = time.time()
    start_datetime = datetime.now()

    ap = argparse.ArgumentParser(description="History Injection Prompt Engineering Baseline (SFF/PRISM)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")

    # Data inputs
    ap.add_argument("--data_format", type=str, default="sff_jsonl",
                    choices=["sff_jsonl", "sff_hf", "prism"])
    ap.add_argument("--sff_dir", type=str, default="./sff_user10_pairs20_50")
    ap.add_argument("--data_json", type=str, default="prism/selected_prism_user_pairs.json")

    # HF datasets loader args
    ap.add_argument("--sff_hf_dataset", type=str, default="openai/summarize_from_feedback")
    ap.add_argument("--sff_hf_config", type=str, default="comparisons")
    ap.add_argument("--sff_hf_split_train", type=str, default="train")
    ap.add_argument("--sff_hf_split_test", type=str, default="validation")

    ap.add_argument("--num_users", type=int, default=10)
    ap.add_argument("--train_ratio", type=float, default=0.8, help="Only for PRISM (SFF already split)")

    # History injection caps
    ap.add_argument("--max_history_pairs", type=int, default=200)
    ap.add_argument("--max_history_chars", type=int, default=20000)

    # Save samples
    ap.add_argument("--num_samples_to_save", type=int, default=0)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 80)
    print("History-Injection Prompt Engineering Baseline")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Data format: {args.data_format}")
    print(f"Num users: {args.num_users}")
    print(f"History caps: max_pairs={args.max_history_pairs}, max_chars={args.max_history_chars}")
    print(f"Samples to save: {args.num_samples_to_save}")
    print("=" * 80)

    # Load LLM
    print(f"\nLoading LLM: {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype_map[args.dtype],
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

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

    # Results
    all_acc = []
    all_samples = []
    total_correct = 0
    total_pairs = 0

    for uid in tqdm(user_ids, desc="Users"):
        if args.data_format in ("sff_jsonl", "sff_hf"):
            train_pairs = train_by_user.get(uid, [])
            test_pairs = test_by_user.get(uid, [])
        else:
            pairs = list(data[uid])
            if len(pairs) < 6:
                continue
            random.Random(args.seed).shuffle(pairs)
            train_n = max(1, int(len(pairs) * args.train_ratio))
            train_pairs = pairs[:train_n]
            test_pairs = pairs[train_n:]

        if len(train_pairs) == 0 or len(test_pairs) == 0:
            continue

        print(f"\n{'='*80}")
        print(f"User: {uid}")
        print(f"Train: {len(train_pairs)}, Test: {len(test_pairs)}")

        res = evaluate_user_history_injection(
            model, tok,
            train_pairs=train_pairs,
            test_pairs=test_pairs,
            seed=args.seed,
            max_history_pairs=args.max_history_pairs,
            max_history_chars=args.max_history_chars,
            num_samples_to_save=args.num_samples_to_save,
        )

        acc = res["pairwise_accuracy"]
        correct = res["correct"]
        total = res["total"]
        print(f"Pairwise Accuracy: {acc:.4f} ({correct}/{total})")

        all_acc.append(acc)
        total_correct += correct
        total_pairs += total

        for s in res["samples"]:
            s["user_id"] = uid
            all_samples.append(s)

    print("\n" + "=" * 80)
    print("OVERALL RESULTS")
    print("=" * 80)

    if len(all_acc) == 0 or total_pairs == 0:
        print("No valid users evaluated.")
        return

    acc_arr = np.array(all_acc)
    pooled_acc = total_correct / total_pairs

    print("\nPairwise Accuracy:")
    print(f"  Per-user mean: {acc_arr.mean():.4f}")
    print(f"  Pooled: {pooled_acc:.4f} ({total_correct}/{total_pairs})")
    print(f"  Median: {np.median(acc_arr):.4f}")
    print(f"  Std: {acc_arr.std():.4f}")
    print(f"  Min: {acc_arr.min():.4f}")
    print(f"  Max: {acc_arr.max():.4f}")

    # Save outputs
    os.makedirs("history_inject/results", exist_ok=True)
    os.makedirs("history_inject/samples", exist_ok=True)

    end_time = time.time()
    runtime_seconds = end_time - start_time
    runtime_minutes = runtime_seconds / 60
    runtime_hours = runtime_minutes / 60
    timestamp = datetime.now().strftime("%m%d%H%M")
    model_name = args.model.split("/")[-1].replace("-Instruct", "").replace("-instruct", "").replace("-it", "")

    summary_file = f"history_inject/results/history_inject_{args.data_format}_{model_name}_{len(all_acc)}users_{timestamp}.json"
    with open(summary_file, "w") as f:
        json.dump({
            "method": "history_injection_prompt_engineering_choice",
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
                "median": float(np.median(acc_arr)),
                "std": float(acc_arr.std()),
                "min": float(acc_arr.min()),
                "max": float(acc_arr.max()),
            },
            "per_user": {"accuracies": [float(x) for x in all_acc]},
        }, f, indent=2)
    print(f"\nSummary saved to: {summary_file}")

    samples_file = f"history_inject/samples/history_inject_{args.data_format}_{model_name}_{len(all_acc)}users_{timestamp}.jsonl"
    with open(samples_file, "w") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"Samples saved to: {samples_file}")
    print(f"[Runtime] {int(runtime_hours)}h {int(runtime_minutes % 60)}m {int(runtime_seconds % 60)}s")


if __name__ == "__main__":
    main()
