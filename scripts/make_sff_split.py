#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a user-level few-shot split from OpenAI Summarize-from-Feedback (TL;DR comparisons),
with strict control on the FINAL number of preference pairs per user.

Target:
- Select exactly N users (default 10).
- For each user, keep TOTAL pairs in [min_pairs, max_pairs] (default [20, 50]).
- Split by prompt_id (post) into train/test by ratio (default 0.8/0.2) to avoid prompt leakage.
- Save train.jsonl, test.jsonl, users.csv, summary.json.

Important:
- In this dataset, multiple comparisons can belong to the same prompt (same post).
  If we naively keep all comparisons, pair counts explode.
  This script controls per-user *pair counts* while keeping prompt-level split.

Dependencies:
  pip install datasets huggingface_hub pandas tqdm pyarrow
"""

import argparse
import hashlib
import json
import os
import random
from collections import defaultdict

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tqdm import tqdm


# ---------------------------
# Helpers
# ---------------------------

def stable_prompt_id(ex: dict) -> str:
    """Prefer a dataset-provided post id; otherwise hash(title+post)."""
    info = ex.get("info", {}) or {}
    for k in ["id", "post_id", "submission_id", "reddit_id"]:
        if k in info and info[k]:
            return str(info[k])

    title = (info.get("title") or "").strip()
    post = (info.get("post") or "").strip()
    h = hashlib.sha256((title + "\n" + post).encode("utf-8")).hexdigest()[:16]
    return f"hash_{h}"


def make_record(ex: dict) -> dict:
    """Normalize a single comparison example into a compact JSON-serializable dict."""
    info = ex.get("info", {}) or {}
    rec = {
        "worker": ex.get("worker", None),
        "prompt_id": stable_prompt_id(ex),
        "title": info.get("title", None),
        "post": info.get("post", None),
        "subreddit": info.get("subreddit", None),
        "choice": ex.get("choice", None),        # 0 or 1
        "summaries": ex.get("summaries", None),  # list of 2 dicts (each has text, often policy)
        "meta": {
            "batch": ex.get("batch", None),
            "split": ex.get("split", None),
            "site": info.get("site", None),
            "article": info.get("article", None),
        },
    }
    return rec


def load_sff_comparisons_split(split_name: str):
    """
    Load openai/summarize_from_feedback comparisons via Parquet (no dataset script).
    For comparisons config, HF provides train / validation.
    """
    if split_name not in {"train", "validation"}:
        raise ValueError("split must be 'train' or 'validation' for comparisons (no test split on HF).")

    repo_id = "openai/summarize_from_feedback"
    revision = "refs/convert/parquet"
    filename = f"comparisons/{split_name}/0000.parquet"

    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        repo_type="dataset",
    )
    return load_dataset("parquet", data_files=local_path, split="train")


def sample_prompts_to_pair_budget(pid_to_indices: dict, min_pairs: int, max_pairs: int, rng: random.Random):
    """
    Given a mapping prompt_id -> list[row_index], select a subset of prompt_ids such that
    the total number of pairs (sum of list lengths) is within [min_pairs, max_pairs].

    Strategy:
    - Shuffle prompt_ids
    - Greedily add prompts while total_pairs + len(prompt) <= max_pairs
    - If after greedy we are still below min_pairs, try to "top up" by adding one more prompt
      even if it overshoots (then we will sub-sample indices inside that prompt to fit max_pairs),
      but we only do that if it helps reach min_pairs.
    - Finally, return the selected indices capped to <= max_pairs.

    Returns:
      selected_prompt_ids: set[str]
      selected_indices: list[int]  (length in [min_pairs, max_pairs] if feasible)
    """
    prompt_ids = list(pid_to_indices.keys())
    rng.shuffle(prompt_ids)

    selected_pids = []
    total = 0

    # Greedy add prompts without exceeding max_pairs
    for pid in prompt_ids:
        cnt = len(pid_to_indices[pid])
        if total + cnt <= max_pairs:
            selected_pids.append(pid)
            total += cnt
        if total >= max_pairs:
            break

    # If still below min_pairs, try to add one more prompt and later trim within it
    if total < min_pairs:
        for pid in prompt_ids:
            if pid in selected_pids:
                continue
            selected_pids.append(pid)
            total += len(pid_to_indices[pid])
            break

    # Collect indices
    all_indices = []
    for pid in selected_pids:
        inds = list(pid_to_indices[pid])
        rng.shuffle(inds)
        all_indices.extend(inds)

    # Cap to max_pairs by trimming
    if len(all_indices) > max_pairs:
        rng.shuffle(all_indices)
        all_indices = all_indices[:max_pairs]

    # If still below min_pairs, infeasible with this user
    if len(all_indices) < min_pairs:
        return set(), []

    return set(selected_pids), all_indices


# ---------------------------
# Main
# ---------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=str, default="train", help="HF split to load: train or validation")
    ap.add_argument("--num_users", type=int, default=10)
    ap.add_argument("--min_pairs", type=int, default=20, help="Min preference pairs per user (TOTAL, train+test)")
    ap.add_argument("--max_pairs", type=int, default=50, help="Max preference pairs per user (TOTAL, train+test)")
    ap.add_argument("--train_ratio", type=float, default=0.8, help="Prompt-level train/test split ratio")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=str, default="./sff_user10_pairs20_50")
    ap.add_argument("--max_rows", type=int, default=-1, help="Optional cap for debugging; -1 means no cap.")
    ap.add_argument("--min_unique_prompts", type=int, default=5,
                    help="Require at least this many unique prompts per user before sampling pairs.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)

    print(f"Loading openai/summarize_from_feedback (comparisons) split={args.split} via parquet ...")
    ds = load_sff_comparisons_split(args.split)

    if args.max_rows > 0:
        ds = ds.select(range(min(args.max_rows, len(ds))))
        print(f"Debug: capped to {len(ds)} rows")

    # Build mapping: worker -> prompt_id -> list[row_idx]
    worker_to_pid = defaultdict(lambda: defaultdict(list))

    print("Indexing by worker and prompt_id ...")
    for idx, ex in tqdm(enumerate(ds), total=len(ds)):
        worker = ex.get("worker", None)
        if worker is None:
            continue
        pid = stable_prompt_id(ex)
        worker_to_pid[str(worker)][pid].append(idx)

    # Precompute worker stats (unique prompts, total pairs)
    stats = []
    for w, pid_map in worker_to_pid.items():
        num_prompts = len(pid_map)
        num_pairs = sum(len(v) for v in pid_map.values())
        stats.append((w, num_prompts, num_pairs))
    stats_df = pd.DataFrame(stats, columns=["worker", "num_prompts", "num_pairs"])
    stats_df.sort_values(["num_prompts", "num_pairs"], ascending=[False, False], inplace=True)

    # Candidate workers: enough prompts to meaningfully split, and enough pairs to reach min_pairs
    candidates = stats_df[
        (stats_df["num_prompts"] >= args.min_unique_prompts) &
        (stats_df["num_pairs"] >= args.min_pairs)
    ]["worker"].tolist()

    rng.shuffle(candidates)
    if len(candidates) == 0:
        raise RuntimeError("No candidates found. Try lowering --min_unique_prompts or --min_pairs.")

    # Select users with controlled per-user pairs in [min_pairs, max_pairs]
    selected_users = []
    per_user_rows = []

    train_indices = []
    test_indices = []

    print(f"Selecting {args.num_users} users with TOTAL pairs in [{args.min_pairs},{args.max_pairs}] ...")

    for w in candidates:
        pid_map = worker_to_pid[w]
        # 1) pick prompt subset to meet pair budget
        selected_pids, selected_pair_indices = sample_prompts_to_pair_budget(
            pid_map, args.min_pairs, args.max_pairs, rng
        )
        if not selected_pair_indices:
            continue

        # 2) Now do prompt-level split on *selected prompts only*
        sel_prompt_ids = list(selected_pids)
        rng.shuffle(sel_prompt_ids)

        n_train_prompts = max(1, int(round(len(sel_prompt_ids) * args.train_ratio)))
        if len(sel_prompt_ids) > 1 and n_train_prompts == len(sel_prompt_ids):
            n_train_prompts = len(sel_prompt_ids) - 1

        train_pids = set(sel_prompt_ids[:n_train_prompts])
        test_pids = set(sel_prompt_ids[n_train_prompts:])

        # 3) Assign selected indices to train/test based on their prompt_id
        tr = []
        te = []
        for idx in selected_pair_indices:
            pid = stable_prompt_id(ds[int(idx)])
            if pid in train_pids:
                tr.append(idx)
            elif pid in test_pids:
                te.append(idx)
            else:
                # should not happen
                pass

        # Ensure both splits non-empty if possible
        # (If all selected pairs ended up on one side due to trimming, resample once)
        if len(sel_prompt_ids) > 1 and (len(tr) == 0 or len(te) == 0):
            # resample once with a different shuffle
            selected_pids, selected_pair_indices = sample_prompts_to_pair_budget(
                pid_map, args.min_pairs, args.max_pairs, rng
            )
            if not selected_pair_indices:
                continue
            sel_prompt_ids = list(selected_pids)
            rng.shuffle(sel_prompt_ids)
            n_train_prompts = max(1, int(round(len(sel_prompt_ids) * args.train_ratio)))
            if len(sel_prompt_ids) > 1 and n_train_prompts == len(sel_prompt_ids):
                n_train_prompts = len(sel_prompt_ids) - 1
            train_pids = set(sel_prompt_ids[:n_train_prompts])
            test_pids = set(sel_prompt_ids[n_train_prompts:])

            tr, te = [], []
            for idx in selected_pair_indices:
                pid = stable_prompt_id(ds[int(idx)])
                if pid in train_pids:
                    tr.append(idx)
                elif pid in test_pids:
                    te.append(idx)

        # Final accept criteria: must have total pairs within range and non-empty test if possible
        total_pairs = len(tr) + len(te)
        if not (args.min_pairs <= total_pairs <= args.max_pairs):
            continue
        if len(sel_prompt_ids) > 1 and len(te) == 0:
            continue

        # Accept
        selected_users.append(w)
        train_indices.extend(tr)
        test_indices.extend(te)

        per_user_rows.append({
            "worker": w,
            "selected_unique_prompts": len(sel_prompt_ids),
            "train_unique_prompts": len(train_pids),
            "test_unique_prompts": len(test_pids),
            "train_pairs": len(tr),
            "test_pairs": len(te),
            "total_pairs": total_pairs,
        })

        if len(selected_users) >= args.num_users:
            break

    if len(selected_users) < args.num_users:
        raise RuntimeError(
            f"Only found {len(selected_users)} users meeting constraints. "
            f"Try lowering --min_pairs/--min_unique_prompts or increasing --max_pairs."
        )

    # Dedupe indices
    train_set = set(train_indices)
    test_set = set(test_indices)
    overlap = train_set.intersection(test_set)
    if overlap:
        raise RuntimeError(f"Found train/test overlap of {len(overlap)} rows; check split logic.")
    train_indices = sorted(train_set)
    test_indices = sorted(test_set)

    print(f"Selected {len(selected_users)} users.")
    print(f"Total train comparisons: {len(train_indices)}")
    print(f"Total test  comparisons: {len(test_indices)}")

    # Write JSONL
    train_path = os.path.join(args.out_dir, "train.jsonl")
    test_path = os.path.join(args.out_dir, "test.jsonl")

    print(f"Writing {train_path} ...")
    with open(train_path, "w", encoding="utf-8") as f:
        for i in tqdm(train_indices, total=len(train_indices)):
            rec = make_record(ds[int(i)])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Writing {test_path} ...")
    with open(test_path, "w", encoding="utf-8") as f:
        for i in tqdm(test_indices, total=len(test_indices)):
            rec = make_record(ds[int(i)])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Save per-user stats
    users_df = pd.DataFrame(per_user_rows).sort_values(
        ["total_pairs", "selected_unique_prompts"], ascending=[False, False]
    )
    users_csv = os.path.join(args.out_dir, "users.csv")
    users_df.to_csv(users_csv, index=False)

    # Save summary
    summary = {
        "dataset": "openai/summarize_from_feedback",
        "config": "comparisons",
        "split": args.split,
        "seed": args.seed,
        "num_users": args.num_users,
        "min_pairs": args.min_pairs,
        "max_pairs": args.max_pairs,
        "train_ratio": args.train_ratio,
        "selected_users": selected_users,
        "counts": {
            "train_comparisons": len(train_indices),
            "test_comparisons": len(test_indices),
        },
        "note": "Per-user total pairs are controlled in [min_pairs, max_pairs] by sampling prompt subsets and trimming pairs; prompt-level split avoids leakage.",
    }
    summary_path = os.path.join(args.out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print(f"Saved:\n  - {train_path}\n  - {test_path}\n  - {users_csv}\n  - {summary_path}")


if __name__ == "__main__":
    main()
