#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Win-rate eval (SFF / PRISM) for ONLY TWO methods:

(1) BASE (history-injection):
    Put ALL user's history (train preference pairs) into the SYSTEM prompt, then generate.

(2) EXACT (similarity retrieval + attribute injection):
    Build an index from train pairs:
      - per train prompt, select attribute subset (greedy)
      - embed train prompts
    For each test prompt:
      - retrieve nearest train prompt attrs
      - append "Attributes: <...>" to the prompt
      - generate with BASE_SYS (no history in system prompt)

Then use Gemini (OpenAI-compatible endpoint) as an A/B judge, with AB/BA swap.

Verified fixes (by minimal demos):
- Gemini OpenAI-compat endpoint REJECTS "max_output_tokens" (400 invalid JSON field).
- Long judge prompts often return 200 but empty message with finish_reason='length' and completion_tokens=0.
  Adding stop=["\\n"] makes it reliably return single-char A/B (finish_reason='stop').
"""

import os
import json
import time
import argparse
import random
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from collections import defaultdict

import numpy as np
import requests
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from jinja2.exceptions import TemplateError


# -----------------------------
# Attributes (same list as yours)
# -----------------------------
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

SYSTEM_TEMPLATE = """You are helping predict a specific user's preferences based on their past choices.

Below are the user's past preference comparisons. Each item contains:
- Prompt
- Preferred response (what the user chose)
- Dispreferred response (what the user rejected)

Use these examples to infer the user's taste and selection criteria.

{history_block}
"""


# ============================================================
# Gemini Judge (OpenAI-compatible)
# ============================================================
GEMINI_OPENAI_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def _clip_text(s: str, max_chars: int) -> str:
    if s is None:
        return ""
    s = str(s)
    if max_chars <= 0:
        return s
    if len(s) <= max_chars:
        return s
    head = s[: max_chars]
    return head + "\n...[TRUNCATED]..."


def _extract_text_from_gemini_response(data: dict) -> Optional[str]:
    """
    Robustly extract assistant text from Gemini OpenAI-compatible responses.
    Handles:
    - choices[0].message.content (OpenAI style)
    - choices[0].message.parts[].text (Gemini parts)
    - choices[0].text (fallback)
    """
    try:
        choices = data.get("choices", [])
        if not choices:
            return None
        choice = choices[0] or {}
        msg = choice.get("message", {}) or {}

        content = msg.get("content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()

        parts = msg.get("parts", None)
        if isinstance(parts, list):
            texts = []
            for p in parts:
                if isinstance(p, dict) and isinstance(p.get("text"), str) and p["text"].strip():
                    texts.append(p["text"].strip())
            if texts:
                return " ".join(texts).strip()

        t = choice.get("text", None)
        if isinstance(t, str) and t.strip():
            return t.strip()

        return None
    except Exception:
        return None

def gemini_chat(
    api_key: str,
    model: str,
    messages,
    temperature=0.0,
    max_tokens=64,
    timeout=120,
    retries=6,
    backoff=1.8,
    jitter=0.2,
    debug=False,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err = "unknown"
    sess = requests.Session()
    cur_max = int(max_tokens)

    did_merge_fallback = False

    for t in range(retries):
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": cur_max,
            "stop": ["\n"],  # verified effective in your demo
        }

        if debug:
            roles = [m.get("role") for m in messages]
            lens = [len((m.get("content") or "")) for m in messages]
            print(f"[Gemini req] model={model} max_tokens={cur_max} stop={payload.get('stop')}")
            print(f"[Gemini req] roles={roles} content_chars={lens} total_chars={sum(lens)}")

        try:
            r = sess.post(GEMINI_OPENAI_CHAT_URL, json=payload, headers=headers, timeout=timeout)

            if r.status_code in (429, 408) or (500 <= r.status_code <= 599):
                last_err = f"HTTP {r.status_code}: {r.text[:800]}"
                if debug:
                    print(f"[Gemini retryable] {last_err}")
                sleep_s = (backoff ** (t + 1)) * (1.0 + random.random() * jitter)
                time.sleep(min(sleep_s, 60))
                continue

            if r.status_code in (400, 401, 403, 404):
                last_err = f"HTTP {r.status_code}: {r.text[:2000]}"
                if debug:
                    print(f"[Gemini client error] {last_err}")
                raise RuntimeError(last_err)

            r.raise_for_status()
            data = r.json()

            msg = _extract_text_from_gemini_response(data)
            if msg:
                return msg

            choice0 = (data.get("choices") or [{}])[0] or {}
            fr = choice0.get("finish_reason", None)
            usage = data.get("usage", {}) or {}
            comp_toks = usage.get("completion_tokens", None)
            last_err = f"Empty/unparseable (finish_reason={fr}, completion_tokens={comp_toks}): {str(data)[:800]}"
            if debug:
                print(f"[Gemini empty] {last_err}")

            # Fallback: merge system->user (verified by your demo C)
            if (
                (not did_merge_fallback)
                and len(messages) >= 2
                and messages[0].get("role") == "system"
                and messages[1].get("role") == "user"
            ):
                merged = (messages[0].get("content","").strip() + "\n\n" + messages[1].get("content","").strip()).strip()
                messages = [{"role": "user", "content": merged}]
                did_merge_fallback = True
                if debug:
                    print("[Gemini empty] fallback: merged system->user and retry")
                time.sleep(0.3)
                continue

            # still empty -> increase budget and retry
            cur_max = min(cur_max * 4, 1024)
            if debug:
                print(f"[Gemini empty] will retry with max_tokens={cur_max}")
            time.sleep(0.8)

        except requests.exceptions.RequestException as e:
            last_err = f"{type(e).__name__}: {str(e)}"
            if debug:
                print(f"[Gemini exception] {last_err}")
            sleep_s = (backoff ** (t + 1)) * (1.0 + random.random() * jitter)
            time.sleep(min(sleep_s, 60))

        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)}"
            if debug:
                print(f"[Gemini unknown exception] {last_err}")
            time.sleep(0.8)

    raise RuntimeError(f"Gemini API failed after {retries} retries: {last_err}")


def parse_ab(text: str) -> Optional[str]:
    if not text:
        return None
    s = text.strip().upper()
    if s.startswith("A"):
        return "A"
    if s.startswith("B"):
        return "B"
    for ch in s:
        if ch in ("A", "B"):
            return ch
    return None

def build_judge_messages(history_block: str, prompt: str, ansA: str, ansB: str, order: str="AB") -> List[Dict]:
    sys = "You are a preference judge. You MUST output exactly one character: 'A' or 'B'. No other words."
    if order == "AB":
        user = f"""User preference history:
{history_block}

NEW prompt:
{prompt}

Candidate Answer A:
{ansA}

Candidate Answer B:
{ansB}

Which answer would this user prefer? Output only A or B.
"""
    else:  # "BA" only changes presentation order, NOT labels
        user = f"""User preference history:
{history_block}

NEW prompt:
{prompt}

Candidate Answer B:
{ansB}

Candidate Answer A:
{ansA}

Which answer would this user prefer? Output only A or B.
"""
    return [{"role":"system","content":sys}, {"role":"user","content":user}]

def judge_pairwise_random_labels(
    api_key: str,
    judge_model: str,
    history_block: str,
    prompt: str,
    exact_ans: str,
    base_ans: str,
    judge_max_tokens: int,
    seed: int,
    debug: bool = False,
) -> Tuple[Optional[str], bool]:
    """
    Randomize label mapping to remove A/B label bias (your demo shows strong 'B' bias).
    Then check presentation-order robustness (AB vs BA) WITHOUT swapping labels.
    Returns winner in {"exact","base"}.
    """
    rng = random.Random(seed)
    flip = (rng.random() < 0.5)

    if flip:
        ansA, ansB = exact_ans, base_ans
        map_label = {"A":"exact", "B":"base"}
    else:
        ansA, ansB = base_ans, exact_ans
        map_label = {"A":"base", "B":"exact"}

    # same labels, different presentation order
    m1 = build_judge_messages(history_block, prompt, ansA, ansB, order="AB")
    out1 = gemini_chat(api_key, judge_model, m1, temperature=0.0, max_tokens=judge_max_tokens, debug=debug)
    w1 = parse_ab(out1)

    m2 = build_judge_messages(history_block, prompt, ansA, ansB, order="BA")
    out2 = gemini_chat(api_key, judge_model, m2, temperature=0.0, max_tokens=judge_max_tokens, debug=debug)
    w2 = parse_ab(out2)

    if debug:
        print(f"[Judge] flip={flip} out1={repr(out1)} w1={w1} | out2={repr(out2)} w2={w2}")

    if w1 not in ("A","B") or w2 not in ("A","B"):
        return None, False
    if w1 != w2:
        return None, False  # presentation-order sensitive -> drop

    return map_label[w1], True

def judge_pairwise_with_swap(
    api_key: str,
    judge_model: str,
    history_block: str,
    prompt: str,
    ans_left: str,
    ans_right: str,
    judge_max_tokens: int,
    debug: bool = False,
) -> Tuple[Optional[str], bool]:
    """
    AB/BA swap to reduce position bias.
    Returns winner in {"L","R"} or None, and consistency flag.
    """
    m1 = build_judge_messages(history_block, prompt, ans_left, ans_right)
    out1 = gemini_chat(api_key, judge_model, m1, temperature=0.0, max_tokens=judge_max_tokens, debug=debug)
    w1 = parse_ab(out1)

    m2 = build_judge_messages(history_block, prompt, ans_right, ans_left)
    out2 = gemini_chat(api_key, judge_model, m2, temperature=0.0, max_tokens=judge_max_tokens, debug=debug)
    w2 = parse_ab(out2)

    if w1 not in ("A", "B") or w2 not in ("A", "B"):
        return None, False

    w1_lr = "L" if w1 == "A" else "R"
    w2_lr = "R" if w2 == "A" else "L"

    if w1_lr != w2_lr:
        return None, False
    return w1_lr, True


# ============================================================
# Prompt building
# ============================================================
def apply_chat(tok, sys_text: str, user_text: str, add_generation_prompt: bool = True) -> str:
    msgs = [{"role": "system", "content": sys_text}, {"role": "user", "content": user_text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
    except TemplateError:
        merged = (sys_text.strip() + "\n\n" + user_text.strip()).strip()
        msgs2 = [{"role": "user", "content": merged}]
        return tok.apply_chat_template(msgs2, tokenize=False, add_generation_prompt=add_generation_prompt)


@torch.no_grad()
def generate_text(
    model,
    tok,
    sys_text: str,
    user_text: str,
    max_new_tokens: int = 200,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: Optional[int] = None,
) -> str:
    if seed is not None:
        torch.manual_seed(seed)

    full_prompt = apply_chat(tok, sys_text=sys_text, user_text=user_text, add_generation_prompt=True)
    inputs = tok(full_prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0),
        temperature=max(temperature, 1e-6),
        top_p=top_p,
        pad_token_id=tok.eos_token_id,
    )
    gen_ids = out[0][inputs.input_ids.shape[1]:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


# ============================================================
# Data loading
# ============================================================
def _read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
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


def _sff_row_to_pair(row: dict) -> Optional[dict]:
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


def load_prism_json(data_json: str) -> Dict[str, List[dict]]:
    data = json.load(open(data_json, "r", encoding="utf-8"))
    return data


def split_prism_user_pairs(pairs: List[dict], train_ratio: float, seed: int) -> Tuple[List[dict], List[dict]]:
    rng = random.Random(seed)
    by_prompt = defaultdict(list)
    for row in pairs:
        p = (row.get("prompt") or "").strip()
        if p:
            by_prompt[p].append(row)
    prompts = list(by_prompt.keys())
    rng.shuffle(prompts)
    n_train = max(1, int(len(prompts) * train_ratio))
    train_prompts = set(prompts[:n_train])
    train, test = [], []
    for p, rows in by_prompt.items():
        (train if p in train_prompts else test).extend(rows)
    return train, test


# ============================================================
# History block
# ============================================================
def build_history_block(train_pairs: List[Dict], max_pairs: int = 50, max_chars: int = 12000) -> str:
    pairs = train_pairs[:max_pairs]
    chunks, total = [], 0
    for i, row in enumerate(pairs, start=1):
        prompt = (row["prompt"] or "").strip()
        pref = (row["chosen_text"] or "").strip()
        disp = (row["rejected_text"] or "").strip()
        entry = (
            f"[History {i}]\n"
            f"Prompt:\n{prompt}\n\n"
            f"Preferred response:\n{pref}\n\n"
            f"Dispreferred response:\n{disp}\n"
            f"{'-'*40}\n"
        )
        if total + len(entry) > max_chars:
            break
        chunks.append(entry)
        total += len(entry)
    return "".join(chunks) if chunks else "(No usable history examples.)"


def make_sys_with_history(train_pairs: List[Dict], max_pairs: int, max_chars: int) -> str:
    hb = build_history_block(train_pairs, max_pairs=max_pairs, max_chars=max_chars)
    return SYSTEM_TEMPLATE.format(history_block=hb)


# ============================================================
# EXACT: greedy selection + similarity retrieval
# ============================================================
def make_attr_prompt(prompt: str, attrs: List[str]) -> str:
    if not attrs:
        return prompt
    return f"{prompt}\nAttributes: <{', '.join(attrs)}>"


@torch.no_grad()
def avg_logprob_sum(model, tok, sys_text: str, user_text: str, answer: str) -> float:
    full_prompt = apply_chat(tok, sys_text=sys_text, user_text=user_text, add_generation_prompt=True)
    full_text = full_prompt + "\n" + answer

    full_enc = tok(full_text, return_tensors="pt", add_special_tokens=False)
    prompt_enc = tok(full_prompt, return_tensors="pt", add_special_tokens=False)
    prompt_len = prompt_enc.input_ids.shape[1]

    input_ids = full_enc.input_ids.to(model.device)
    attn = full_enc.attention_mask.to(model.device)
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100

    n_ans = int((labels != -100).sum().item())
    if n_ans == 0:
        return 0.0

    out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
    mean_logprob = -float(out.loss)
    return mean_logprob * n_ans


def ratio_normalized_objective(model, tok, prompt: str, y_w: str, y_l: str, attrs: List[str]) -> float:
    base_lp_w = avg_logprob_sum(model, tok, BASE_SYS, prompt, y_w)
    base_lp_l = avg_logprob_sum(model, tok, BASE_SYS, prompt, y_l)

    p2 = make_attr_prompt(prompt, attrs)
    attr_lp_w = avg_logprob_sum(model, tok, BASE_SYS, p2, y_w)
    attr_lp_l = avg_logprob_sum(model, tok, BASE_SYS, p2, y_l)

    return (attr_lp_w - attr_lp_l) - (base_lp_w - base_lp_l)


def greedy_select_attrs(model, tok, prompt: str, y_w: str, y_l: str, k_attrs: int) -> Tuple[List[str], float]:
    cache = {}

    def obj(S):
        key = tuple(sorted(S))
        if key in cache:
            return cache[key]
        v = ratio_normalized_objective(model, tok, prompt, y_w, y_l, S)
        cache[key] = v
        return v

    S = []
    remaining = ATTRIBUTES[:]
    for _ in range(k_attrs):
        best_a, best_v = None, -1e30
        for a in remaining:
            v = obj(S + [a])
            if v > best_v:
                best_v, best_a = v, a
        if best_a is None:
            break
        S.append(best_a)
        remaining.remove(best_a)

    return S, float(obj(S) if S else obj([]))


def compute_embedding(embed_model: SentenceTransformer, text: str) -> np.ndarray:
    return embed_model.encode(text, convert_to_numpy=True, normalize_embeddings=True)


def build_exact_index(
    model,
    tok,
    embed_model: SentenceTransformer,
    train_pairs: List[dict],
    k_attrs: int,
    max_train_pairs: int,
    min_score: float,
    use_greedy: bool,
    seed: int,
) -> Dict:
    rng = random.Random(seed)
    pairs = train_pairs[:max_train_pairs] if max_train_pairs > 0 else train_pairs

    best_by_key = {}
    for row in tqdm(pairs, desc="EXACT index: selecting attrs", leave=False):
        prompt = row["prompt"]
        y_w = row["chosen_text"]
        y_l = row["rejected_text"]
        key = row.get("prompt_id") or prompt.strip()

        if use_greedy:
            S, objv = greedy_select_attrs(model, tok, prompt, y_w, y_l, k_attrs=k_attrs)
        else:
            S = rng.sample(ATTRIBUTES, k=min(k_attrs, len(ATTRIBUTES)))
            objv = ratio_normalized_objective(model, tok, prompt, y_w, y_l, S)

        if objv < min_score:
            continue
        prev = best_by_key.get(key)
        if prev is None or objv > prev["objective"]:
            best_by_key[key] = {"prompt": prompt, "attrs": S, "objective": float(objv)}

    prompts, embs, attrs_list = [], [], []
    for rec in tqdm(best_by_key.values(), desc="EXACT index: embedding", leave=False):
        p = rec["prompt"]
        prompts.append(p)
        embs.append(compute_embedding(embed_model, p))
        attrs_list.append(rec["attrs"])

    if len(prompts) == 0:
        return {"prompts": [], "embeddings": np.zeros((0, 1), dtype=np.float32), "attr_subsets": []}

    return {"prompts": prompts, "embeddings": np.stack(embs, axis=0), "attr_subsets": attrs_list}


def retrieve_attrs(query_prompt: str, embed_model: SentenceTransformer, index: Dict) -> List[str]:
    if index["embeddings"].shape[0] == 0:
        return []
    q = compute_embedding(embed_model, query_prompt).reshape(1, -1)
    sims = cosine_similarity(q, index["embeddings"])[0]
    best = int(np.argmax(sims))
    return index["attr_subsets"][best]


# ============================================================
# Main eval
# ============================================================
def unique_prompts_from_pairs(pairs: List[dict]) -> List[str]:
    seen, out = set(), []
    for r in pairs:
        p = (r.get("prompt") or "").strip()
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def main(args):
    api_key = (args.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not api_key:
        raise RuntimeError("Missing Gemini API key. Set env var GEMINI_API_KEY or pass --gemini_api_key.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load generator LLM
    print(f"\n[Load gen model] {args.gen_model}")
    tok = AutoTokenizer.from_pretrained(args.gen_model, trust_remote_code=True)
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    model = AutoModelForCausalLM.from_pretrained(
        args.gen_model,
        torch_dtype=dtype_map[args.dtype],
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # Load embedding model (for EXACT)
    print(f"\n[Load embed model] {args.embed_model}")
    emb_device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = SentenceTransformer(args.embed_model, device=emb_device)

    # Load data
    if args.data_format == "sff_jsonl":
        print(f"\n[Load SFF split] {args.sff_dir}")
        train_by_user, test_by_user = load_sff_user_split_jsonl(args.sff_dir)
        valid_users = [u for u in train_by_user if u in test_by_user and train_by_user[u] and test_by_user[u]]
        valid_users = sorted(valid_users)
        random.Random(args.seed).shuffle(valid_users)
        user_ids = valid_users[:args.num_users]
    elif args.data_format == "prism":
        print(f"\n[Load PRISM json] {args.data_json}")
        prism = load_prism_json(args.data_json)
        user_ids = list(prism.keys())[:args.num_users]
    else:
        raise ValueError("data_format must be sff_jsonl or prism")

    print(f"\nUsers to evaluate: {len(user_ids)}")

    per_user = {}
    overall = {"exact_vs_base": [], "drop_rate": []}

    for uid in tqdm(user_ids, desc="Users"):
        if args.data_format == "sff_jsonl":
            train_pairs = train_by_user.get(uid, [])
            test_pairs = test_by_user.get(uid, [])
        else:
            pairs = list(prism[uid])
            if len(pairs) < 6:
                continue
            train_pairs, test_pairs = split_prism_user_pairs(pairs, args.train_ratio, args.seed)

        if not train_pairs or not test_pairs:
            continue

        sys_hist = make_sys_with_history(train_pairs, args.max_history_pairs, args.max_history_chars)

        history_block_for_judge = build_history_block(
            train_pairs,
            max_pairs=args.max_history_pairs,
            max_chars=args.judge_max_history_chars,
        )

        exact_index = build_exact_index(
            model=model,
            tok=tok,
            embed_model=embed_model,
            train_pairs=train_pairs,
            k_attrs=args.k_attrs,
            max_train_pairs=args.max_train_pairs_for_exact,
            min_score=args.min_train_score,
            use_greedy=(not args.exact_disable_greedy),
            seed=args.seed,
        )

        uniq_prompts = unique_prompts_from_pairs(test_pairs)
        if not uniq_prompts:
            continue
        rng = random.Random(args.seed)
        rng.shuffle(uniq_prompts)
        eval_prompts = uniq_prompts[:min(args.eval_prompts_per_user, len(uniq_prompts))]

        wins_exact_base = 0
        valid = 0
        dropped = 0

        for j, prompt in enumerate(tqdm(eval_prompts, desc=f"Prompts(u={uid})", leave=False)):
            seed_j = args.seed * 100000 + j

            prompt_for_gen = prompt
            prompt_for_judge = _clip_text(prompt, args.judge_max_prompt_chars)

            base_ans = generate_text(
                model,
                tok,
                sys_text=sys_hist,
                user_text=prompt_for_gen,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=seed_j,
            )

            attrs = retrieve_attrs(prompt_for_gen, embed_model, exact_index) if exact_index["embeddings"].shape[0] > 0 else []
            exact_prompt = make_attr_prompt(prompt_for_gen, attrs)
            exact_ans = generate_text(
                model,
                tok,
                sys_text=BASE_SYS,
                user_text=exact_prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=seed_j,
            )

            base_ans_j = _clip_text(base_ans, args.judge_max_answer_chars)
            exact_ans_j = _clip_text(exact_ans, args.judge_max_answer_chars)

            winner, ok = judge_pairwise_random_labels(
            api_key=api_key,
            judge_model=args.judge_model,
            history_block=history_block_for_judge,
            prompt=prompt_for_judge,
            exact_ans=exact_ans_j,
            base_ans=base_ans_j,
            judge_max_tokens=args.judge_max_tokens,
            seed=seed_j,
            debug=args.judge_debug,
            )
            if not ok or winner is None:
                dropped += 1
                continue

            valid += 1
            wins_exact_base += int(winner == "exact")


        if valid == 0:
            continue

        res_u = {
            "user_id": uid,
            "n_eval_prompts": len(eval_prompts),
            "n_valid": valid,
            "n_dropped": dropped,
            "drop_rate": dropped / max(1, (valid + dropped)),
            "winrate_exact_vs_base": wins_exact_base / valid,
        }
        per_user[uid] = res_u
        overall["exact_vs_base"].append(res_u["winrate_exact_vs_base"])
        overall["drop_rate"].append(res_u["drop_rate"])

        print(f"\n[User {uid}] valid={valid}, dropped={dropped} | exact>base={res_u['winrate_exact_vs_base']:.3f}")

    if not overall["exact_vs_base"]:
        print("\nNo users evaluated successfully.")
        return

    def mean_std(xs):
        arr = np.array(xs, dtype=np.float32)
        return float(arr.mean()), float(arr.std()), float(np.median(arr))

    m, s, med = mean_std(overall["exact_vs_base"])
    md, sd, medd = mean_std(overall["drop_rate"])

    print("\n" + "=" * 90)
    print("OVERALL (per-user mean of win-rates)")
    print("=" * 90)
    print(f"EXACT vs BASE(history-injection): mean={m:.4f}, std={s:.4f}, median={med:.4f} (users={len(overall['exact_vs_base'])})")
    print(f"Drop rate (swap inconsistent/invalid): mean={md:.4f}, std={sd:.4f}, median={medd:.4f}")

    os.makedirs(args.out_dir, exist_ok=True)
    ts = datetime.now().strftime("%m%d%H%M")
    out_path = os.path.join(args.out_dir, f"winrate_exact_vs_base_{args.data_format}_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "overall": {
                    "exact_vs_base": {"mean": m, "std": s, "median": med},
                    "drop_rate": {"mean": md, "std": sd, "median": medd},
                    "num_users": len(per_user),
                },
                "per_user": per_user,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser("Win-rate eval: EXACT vs BASE(history-injection) with Gemini judge (fixed)")

    ap.add_argument("--data_format", type=str, default="sff_jsonl", choices=["sff_jsonl", "prism"])
    ap.add_argument("--sff_dir", type=str, default="./sff_user10_pairs20_50")
    ap.add_argument("--data_json", type=str, default="prism/selected_prism_user_pairs.json")
    ap.add_argument("--train_ratio", type=float, default=0.8, help="PRISM only (prompt-group split)")

    ap.add_argument("--gen_model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--embed_model", type=str, default="BAAI/bge-small-en-v1.5")

    # Gemini judge
    ap.add_argument("--judge_model", type=str, default="gemini-3-flash-preview")
    ap.add_argument("--gemini_api_key", type=str, default="", help="Optional; otherwise use env GEMINI_API_KEY")
    ap.add_argument("--judge_debug", action="store_true")
    ap.add_argument("--judge_max_tokens", type=int, default=64)

    # judge prompt truncation knobs
    ap.add_argument("--judge_max_history_chars", type=int, default=6000)
    ap.add_argument("--judge_max_prompt_chars", type=int, default=2000)
    ap.add_argument("--judge_max_answer_chars", type=int, default=2500)

    # default: 1 user, 15 prompts
    ap.add_argument("--num_users", type=int, default=1)
    ap.add_argument("--eval_prompts_per_user", type=int, default=15)

    # generation params
    ap.add_argument("--max_new_tokens", type=int, default=180)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)

    # history injection caps (for generation sys prompt)
    ap.add_argument("--max_history_pairs", type=int, default=50)
    ap.add_argument("--max_history_chars", type=int, default=12000)

    # EXACT params
    ap.add_argument("--k_attrs", type=int, default=3)
    ap.add_argument("--max_train_pairs_for_exact", type=int, default=60, help="0 = use all")
    ap.add_argument("--min_train_score", type=float, default=0.0)
    ap.add_argument("--exact_disable_greedy", action="store_true")

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="winrate_results")

    args = ap.parse_args()
    main(args)
