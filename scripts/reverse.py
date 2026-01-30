#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Find users whose preferences flip across prompts (heuristic case-study helper).

This script scans a user-split SFF dataset and tries to find a single user with
two prompts that exhibit "opposite" preference directions:

- Prompt A: user tends to prefer a more factual / neutral completion.
- Prompt B: user tends to prefer a more emotional / abstract completion.

The scoring function is a lightweight heuristic (not a perfect NLP model), but it
is often sufficient to surface interesting qualitative cases quickly.
"""

import json
import re
import random
from collections import defaultdict
from pathlib import Path

# Default: the example split shipped with this repo.
DATA_DIR = Path("data/sff_user10_pairs20_50")
TRAIN_PATH = DATA_DIR / "train.jsonl"
TEST_PATH = DATA_DIR / "test.jsonl"

SEED = 42

# Thresholds: increase to make "opposites" more strict, decrease to be more permissive.
MIN_DELTA_FACT = 2.0  # mean(fact(chosen) - fact(rejected)) for a "factual" prompt
MIN_DELTA_EMO = 2.0   # mean(emo(chosen)  - emo(rejected))  for an "emotional" prompt

TRUNC_POST = 350
TRUNC_SUM = 320

# ---------- simple lexicons (extend as needed) ----------
EMO_WORDS = {
    "nervous", "worried", "scared", "afraid", "anxious", "terrified", "panic",
    "sad", "upset", "angry", "mad", "hurt", "heartbroken", "cry", "tears", "teary",
    "love", "hate", "guilty", "shame", "embarrassed", "depressed", "lonely", "stress", "stressed",
    "excited", "thrilled", "happy", "devastated", "betrayed", "jealous", "fear",
    "drunk", "drinking",
}
SUBJECTIVE_WORDS = {
    "i", "me", "my", "mine", "we", "our", "us", "feel", "think", "really", "just", "kind of",
    "basically", "honestly", "literally", "actually", "so", "very", "super",
}
FACT_CUES = {
    "years", "months", "weeks", "days", "year", "month", "week", "day",
    "age", "old", "m", "f", "hours", "hour", "minutes", "minute",
    "divorced", "graduating", "university", "job", "salary", "visa", "credit", "debt",
    "diagnosed", "doctor", "police", "court", "military", "basic", "training",
    "campus", "email", "threats", "evidence", "confirm", "test", "voltage",
}


def load_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def trunc(s: str, n: int) -> str:
    if not s:
        return ""
    s = s.strip().replace("\n", " ")
    return s if len(s) <= n else s[:n] + " ..."


def get_texts(r: dict):
    sums = r.get("summaries", [])
    a = sums[0].get("text", "") if len(sums) > 0 else ""
    b = sums[1].get("text", "") if len(sums) > 1 else ""
    choice = r.get("choice", None)
    if choice == 0:
        chosen, rejected = a, b
    elif choice == 1:
        chosen, rejected = b, a
    else:
        chosen, rejected = a, b
    return a, b, chosen, rejected, choice


def tokenize(s: str):
    s = (s or "").lower()
    return re.findall(r"[a-z']+|\d+", s)


def score_fact_emotion(text: str):
    """Return (fact_score, emo_score) for a completion.

    - fact_score: higher means more factual / neutral / restrained
    - emo_score:  higher means more emotional / abstract / dramatic

    This is a heuristic intended for qualitative search and case studies.
    """
    tokens = tokenize(text)

    # factual cues: numbers, time units, concrete cues, fewer exclamations
    num_count = sum(1 for t in tokens if t.isdigit())
    time_like = sum(1 for t in tokens if t in {"years", "months", "weeks", "days", "year", "month", "week", "day", "hours", "hour"})
    fact_words = sum(1 for t in tokens if t in FACT_CUES)
    qmark = text.count("?")
    exclam = text.count("!")

    # emotional cues
    emo_words = sum(1 for t in tokens if t in EMO_WORDS)
    subj_words = sum(1 for t in tokens if t in SUBJECTIVE_WORDS)

    # Lightweight linear combination (feel free to adjust weights).
    fact_score = 0.8 * num_count + 0.7 * time_like + 0.6 * fact_words + 0.3 * qmark - 0.6 * exclam - 0.4 * emo_words
    emo_score = 1.0 * emo_words + 0.6 * subj_words + 0.8 * exclam - 0.3 * num_count - 0.2 * fact_words

    return fact_score, emo_score


def pretty_print_record(r: dict, label: str):
    a, b, chosen, rejected, choice = get_texts(r)
    title = r.get("title", "")
    post = r.get("post", "")
    pid = r.get("prompt_id", "")
    f_ch, e_ch = score_fact_emotion(chosen)
    f_rj, e_rj = score_fact_emotion(rejected)

    print("-" * 90)
    print(f"{label} worker={r['worker']}  prompt_id={pid}")
    print(f"Title: {trunc(title, 140)}")
    print(f"Post : {trunc(post, TRUNC_POST)}")
    print()
    print("Response A:")
    print(trunc(a, TRUNC_SUM))
    print()
    print("Response B:")
    print(trunc(b, TRUNC_SUM))
    print()
    pref = "A" if choice == 0 else "B" if choice == 1 else "Unknown"
    print(f"choice={choice} => Preferred={pref}")
    print(f"delta_fact = (chosen - rejected) = {f_ch - f_rj:+.2f}")
    print(f"delta_emo  = (chosen - rejected) = {e_ch - e_rj:+.2f}")


def main():
    random.seed(SEED)

    rows = load_jsonl(TRAIN_PATH) + load_jsonl(TEST_PATH)

    # user -> prompt_id -> list[records]
    by_user_prompt = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_user_prompt[str(r["worker"])][str(r["prompt_id"])].append(r)

    # For each (user, prompt), compute mean deltas:
    # delta_fact = fact(chosen) - fact(rejected)
    # delta_emo  = emo(chosen)  - emo(rejected)
    stats = defaultdict(dict)
    for u, pm in by_user_prompt.items():
        for pid, recs in pm.items():
            df_list, de_list = [], []
            for r in recs:
                _, _, chosen, rejected, _ = get_texts(r)
                f_c, e_c = score_fact_emotion(chosen)
                f_r, e_r = score_fact_emotion(rejected)
                df_list.append(f_c - f_r)
                de_list.append(e_c - e_r)

            if df_list:
                stats[u][pid] = {
                    "mean_df": sum(df_list) / len(df_list),
                    "mean_de": sum(de_list) / len(de_list),
                    "n": len(recs),
                }

    # Look for a single user where:
    # - Prompt A: mean_df is strongly positive and mean_de is not positive
    # - Prompt B: mean_de is strongly positive and mean_df is not positive
    for u, pm in stats.items():
        factual = []
        emotional = []
        for pid, st in pm.items():
            if st["mean_df"] >= MIN_DELTA_FACT and st["mean_de"] <= 0.5:
                factual.append((pid, st["mean_df"], st["mean_de"], st["n"]))
            if st["mean_de"] >= MIN_DELTA_EMO and st["mean_df"] <= 0.5:
                emotional.append((pid, st["mean_df"], st["mean_de"], st["n"]))

        if not factual or not emotional:
            continue

        # Pick the strongest prompts by mean delta.
        factual.sort(key=lambda x: x[1], reverse=True)     # highest mean_df
        emotional.sort(key=lambda x: x[2], reverse=True)   # highest mean_de

        pid_f, df_f, de_f, n_f = factual[0]
        pid_e, df_e, de_e, n_e = emotional[0]

        # For each prompt, select the record that best matches the direction.
        recs_f = by_user_prompt[u][pid_f]
        recs_e = by_user_prompt[u][pid_e]

        def key_f(r):
            _, _, chosen, rejected, _ = get_texts(r)
            f_c, _ = score_fact_emotion(chosen)
            f_r, _ = score_fact_emotion(rejected)
            return f_c - f_r

        def key_e(r):
            _, _, chosen, rejected, _ = get_texts(r)
            _, e_c = score_fact_emotion(chosen)
            _, e_r = score_fact_emotion(rejected)
            return e_c - e_r

        best_f = max(recs_f, key=key_f)
        best_e = max(recs_e, key=key_e)

        print("\n" + "=" * 90)
        print(f"FOUND USER with opposite 'Fact vs Emotion' preferences: {u}")
        print(f"Prompt-A (prefer factual/neutral): prompt_id={pid_f}, mean_df={df_f:+.2f}, mean_de={de_f:+.2f}, n={n_f}")
        print(f"Prompt-B (prefer emotional/abstract): prompt_id={pid_e}, mean_df={df_e:+.2f}, mean_de={de_e:+.2f}, n={n_e}")

        print("\n[Prompt-A example: prefers more factual/neutral]")
        pretty_print_record(best_f, "PROMPT-A")

        print("\n[Prompt-B example: prefers more emotional/abstract]")
        pretty_print_record(best_e, "PROMPT-B")

        return

    print("No user found under current thresholds.")
    print("Try lowering MIN_DELTA_FACT / MIN_DELTA_EMO (e.g., 1.2), or relax the constraints on mean_de/mean_df.")


if __name__ == "__main__":
    main()
