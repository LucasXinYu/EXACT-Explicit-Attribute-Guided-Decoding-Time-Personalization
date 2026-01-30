#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Personalized Reward Modeling on SFF split with multiple base model families.

- Per-user RM LoRA training on (prompt, chosen, rejected)
- Test RM pairwise accuracy / margin / log-sigmoid objective
- Optional: policy generation (big model) + RM rerank (save samples)
- Robust chat template fallback for models that don't support system role (e.g., Gemma)

Presets (can override by args):
  llama:  policy=meta-llama/Llama-3.1-8B-Instruct, rm=meta-llama/Llama-3.2-1B-Instruct
  gemma:  policy=google/gemma-2-9b-it,           rm=google/gemma-2-2b-it
  qwen:   policy=Qwen/Qwen2.5-7B-Instruct,       rm=Qwen/Qwen2.5-0.5B-Instruct
"""

import os, json, random
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
)
from tqdm import tqdm
from jinja2.exceptions import TemplateError

from peft import LoraConfig, get_peft_model


# -------------------------
# Robust chat prompt builder (for policy generation)
# -------------------------
BASE_SYS = "You are an AI assistant."

def build_prompt(tok, sys_text: str, user_text: str, add_generation_prompt: bool = True) -> str:
    """
    Try system+user; if tokenizer template doesn't support system role (Gemma),
    fallback to merging system into user.
    """
    messages = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_text},
    ]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    except Exception as e:
        # Gemma-like: "System role not supported"
        if isinstance(e, TemplateError) or ("System role" in str(e)) or ("system" in str(e).lower()):
            merged_user = (sys_text.strip() + "\n\n" + user_text.strip()).strip()
            messages2 = [{"role": "user", "content": merged_user}]
            return tok.apply_chat_template(messages2, tokenize=False, add_generation_prompt=add_generation_prompt)
        # other template errors: re-raise
        raise


# -------------------------
# SFF loader (your structure)
# -------------------------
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


# -------------------------
# RM dataset / collator
# -------------------------
def rm_format_text(prompt: str, resp: str) -> str:
    # Avoid chat template to be model-family agnostic (Gemma-safe)
    return f"PROMPT:\n{prompt.strip()}\n\nRESPONSE:\n{resp.strip()}"

class PairwiseRMDataset(Dataset):
    def __init__(self, pairs: List[Dict]):
        self.pairs = pairs
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, idx):
        r = self.pairs[idx]
        return {"prompt": r["prompt"], "chosen": r["chosen_text"], "rejected": r["rejected_text"]}

class PairwiseCollator:
    def __init__(self, tok, max_length: int):
        self.tok = tok
        self.max_length = max_length
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"

    def __call__(self, batch):
        chosen_texts = [rm_format_text(b["prompt"], b["chosen"]) for b in batch]
        rejected_texts = [rm_format_text(b["prompt"], b["rejected"]) for b in batch]
        enc_c = self.tok(chosen_texts, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
        enc_r = self.tok(rejected_texts, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
        return {
            "chosen_input_ids": enc_c["input_ids"],
            "chosen_attention_mask": enc_c["attention_mask"],
            "rejected_input_ids": enc_r["input_ids"],
            "rejected_attention_mask": enc_r["attention_mask"],
        }


# -------------------------
# RM training / eval
# -------------------------
def pairwise_bt_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> torch.Tensor:
    return -torch.nn.functional.logsigmoid(r_chosen - r_rejected).mean()

def _isfinite_tensor(x: torch.Tensor) -> bool:
    return torch.isfinite(x).all().item()

@torch.no_grad()
def rm_score(rm_model, tok, prompt: str, resp: str, max_length: int, autocast_dtype: Optional[torch.dtype]) -> float:
    text = rm_format_text(prompt, resp)
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_length)
    enc = {k: v.to(rm_model.device) for k, v in enc.items()}

    if autocast_dtype is not None and rm_model.device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=autocast_dtype):
            out = rm_model(**enc)
    else:
        out = rm_model(**enc)

    logit = out.logits.squeeze(-1)
    if not _isfinite_tensor(logit):
        return float("nan")
    return float(logit.item())

@torch.no_grad()
def eval_rm_pairwise(rm_model, tok, test_pairs: List[Dict], max_length: int, autocast_dtype: Optional[torch.dtype]):
    correct = 0
    valid_total = 0
    invalid = 0
    margins, logsig = [], []

    for row in test_pairs:
        p = row["prompt"]
        y_w = row["chosen_text"]
        y_l = row["rejected_text"]
        r_w = rm_score(rm_model, tok, p, y_w, max_length=max_length, autocast_dtype=autocast_dtype)
        r_l = rm_score(rm_model, tok, p, y_l, max_length=max_length, autocast_dtype=autocast_dtype)

        if not (np.isfinite(r_w) and np.isfinite(r_l)):
            invalid += 1
            continue

        m = r_w - r_l
        margins.append(m)
        logsig.append(float(torch.nn.functional.logsigmoid(torch.tensor(m)).item()))
        correct += int(r_w > r_l)
        valid_total += 1

    acc_valid = correct / valid_total if valid_total else 0.0
    return {
        "pairwise_accuracy_valid": float(acc_valid),
        "correct_valid": int(correct),
        "valid_total": int(valid_total),
        "invalid_pairs": int(invalid),
        "total_pairs": int(len(test_pairs)),
        "mean_margin": float(np.mean(margins)) if valid_total else 0.0,
        "mean_logsigmoid": float(np.mean(logsig)) if valid_total else 0.0,
    }

def train_rm_one_user(
    rm_backbone: str,
    train_pairs: List[Dict],
    dtype: torch.dtype,
    max_length: int,
    batch_size: int,
    grad_accum: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    per_user_lora: bool,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    seed: int,
    save_dir: Optional[str],
    attn_impl: str = "eager",
):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    tok = AutoTokenizer.from_pretrained(rm_backbone, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    rm = AutoModelForSequenceClassification.from_pretrained(
        rm_backbone,
        num_labels=1,
        torch_dtype=dtype,
        device_map="auto",
        attn_implementation=attn_impl,
    )
    rm.config.pad_token_id = tok.pad_token_id

    if per_user_lora:
        # Works for Llama/Gemma/Qwen2.5 (these model families usually expose q_proj/k_proj/v_proj/o_proj)
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="SEQ_CLS",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        rm = get_peft_model(rm, lora_cfg)

    rm.train()
    ds = PairwiseRMDataset(train_pairs)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=PairwiseCollator(tok, max_length))

    optim = torch.optim.AdamW(rm.parameters(), lr=lr, weight_decay=weight_decay)
    optim.zero_grad(set_to_none=True)

    use_autocast = (dtype in (torch.float16, torch.bfloat16)) and (rm.device.type == "cuda")
    autocast_dtype = dtype if use_autocast else None

    accum = 0
    for ep in range(epochs):
        for batch in dl:
            c_ids = batch["chosen_input_ids"].to(rm.device)
            c_mask = batch["chosen_attention_mask"].to(rm.device)
            r_ids = batch["rejected_input_ids"].to(rm.device)
            r_mask = batch["rejected_attention_mask"].to(rm.device)

            if autocast_dtype is not None:
                with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                    out_c = rm(input_ids=c_ids, attention_mask=c_mask)
                    out_r = rm(input_ids=r_ids, attention_mask=r_mask)
                    loss = pairwise_bt_loss(out_c.logits.squeeze(-1), out_r.logits.squeeze(-1)) / grad_accum
            else:
                out_c = rm(input_ids=c_ids, attention_mask=c_mask)
                out_r = rm(input_ids=r_ids, attention_mask=r_mask)
                loss = pairwise_bt_loss(out_c.logits.squeeze(-1), out_r.logits.squeeze(-1)) / grad_accum

            if not torch.isfinite(loss):
                optim.zero_grad(set_to_none=True)
                continue

            loss.backward()
            accum += 1

            if accum % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
                optim.step()
                optim.zero_grad(set_to_none=True)

        # flush leftover
        if accum % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
            optim.step()
            optim.zero_grad(set_to_none=True)

    rm.eval()

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        tok.save_pretrained(save_dir)
        rm.save_pretrained(save_dir)

    return rm, tok


# -------------------------
# Optional: policy gen + RM rerank
# -------------------------
@torch.no_grad()
def gen_k_candidates(policy, policy_tok, prompt: str, k: int, max_new_tokens: int, temperature: float, top_p: float):
    if policy_tok.pad_token is None:
        policy_tok.pad_token = policy_tok.eos_token

    # Use chat template if available; else raw prompt
    try:
        full_prompt = build_prompt(policy_tok, BASE_SYS, prompt, add_generation_prompt=True)
    except Exception:
        full_prompt = prompt

    inputs = policy_tok(full_prompt, return_tensors="pt").to(policy.device)
    outs = policy.generate(
        **inputs,
        do_sample=True,
        num_return_sequences=k,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        pad_token_id=policy_tok.eos_token_id,
    )
    texts = policy_tok.batch_decode(outs, skip_special_tokens=True)
    return texts

def rerank_with_rm(rm_model, rm_tok, prompt: str, cands: List[str], max_length: int, autocast_dtype: Optional[torch.dtype]):
    scores = [rm_score(rm_model, rm_tok, prompt, c, max_length=max_length, autocast_dtype=autocast_dtype) for c in cands]
    safe_scores = [(-1e30 if (not np.isfinite(s)) else s) for s in scores]
    best_i = int(np.argmax(safe_scores))
    return best_i, scores


# -------------------------
# Presets
# -------------------------
PRESETS = {
    "llama": {
        "policy": "meta-llama/Llama-3.1-8B-Instruct",
        "rm":     "meta-llama/Llama-3.2-1B-Instruct",
    },
    "gemma": {
        "policy": "google/gemma-2-9b-it",
        "rm":     "google/gemma-2-2b-it",
    },
    "qwen": {
        "policy": "Qwen/Qwen2.5-7B-Instruct",
        "rm":     "Qwen/Qwen2.5-0.5B-Instruct",
    },
}


def run_one_setting(
    setting_name: str,
    sff_dir: str,
    num_users: int,
    seed: int,
    rm_backbone: str,
    policy_model: Optional[str],
    do_rerank_gen: bool,
    k_gen: int,
    gen_max_new_tokens: int,
    gen_temperature: float,
    gen_top_p: float,
    num_gen_samples_to_save: int,
    # rm train hparams
    dtype: torch.dtype,
    attn_impl: str,
    max_length: int,
    batch_size: int,
    grad_accum: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    per_user_lora: bool,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
):
    print("\n" + "="*90)
    print(f"[Setting: {setting_name}]")
    print(f"RM: {rm_backbone}")
    if do_rerank_gen:
        print(f"Policy: {policy_model}")
    print("="*90)

    train_by_user, test_by_user = load_sff_user_split_jsonl(sff_dir)

    valid_users = [u for u in train_by_user.keys() if u in test_by_user and len(test_by_user[u]) > 0]
    valid_users = sorted(valid_users)
    random.Random(seed).shuffle(valid_users)
    user_ids = valid_users[:num_users]
    if not user_ids:
        raise RuntimeError("No valid users found (need both train and non-empty test).")

    # load policy if needed
    policy = None
    policy_tok = None
    if do_rerank_gen:
        policy_tok = AutoTokenizer.from_pretrained(policy_model, trust_remote_code=True)
        policy = AutoModelForCausalLM.from_pretrained(
            policy_model,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        policy.eval()

    out_root = Path("rm_personalized_multi") / setting_name
    (out_root / "adapters").mkdir(parents=True, exist_ok=True)
    (out_root / "results").mkdir(parents=True, exist_ok=True)
    (out_root / "samples").mkdir(parents=True, exist_ok=True)

    score_autocast = dtype if dtype in (torch.float16, torch.bfloat16) else None

    per_user = []
    pooled_correct = pooled_valid = pooled_invalid = pooled_total = 0
    gen_samples = []

    for uid in tqdm(user_ids, desc=f"Users[{setting_name}]"):
        train_pairs = train_by_user[uid]
        test_pairs = test_by_user[uid]
        if not train_pairs or not test_pairs:
            continue

        save_dir = str(out_root / "adapters" / f"user_{uid}")
        rm_model, rm_tok = train_rm_one_user(
            rm_backbone=rm_backbone,
            train_pairs=train_pairs,
            dtype=dtype,
            max_length=max_length,
            batch_size=batch_size,
            grad_accum=grad_accum,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            per_user_lora=per_user_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            seed=seed,
            save_dir=save_dir,
            attn_impl=attn_impl,
        )

        m = eval_rm_pairwise(rm_model, rm_tok, test_pairs, max_length=max_length, autocast_dtype=score_autocast)
        m.update({"user_id": uid, "train_pairs": len(train_pairs), "test_pairs": len(test_pairs)})
        per_user.append(m)

        pooled_correct += m["correct_valid"]
        pooled_valid += m["valid_total"]
        pooled_invalid += m["invalid_pairs"]
        pooled_total += m["total_pairs"]

        # optional generation rerank samples
        if do_rerank_gen:
            rng = random.Random(seed)
            idxs = list(range(len(test_pairs)))
            rng.shuffle(idxs)
            idxs = idxs[:min(num_gen_samples_to_save, len(idxs))]

            for j in idxs:
                p = test_pairs[j]["prompt"]
                cands = gen_k_candidates(
                    policy, policy_tok, p, k=k_gen,
                    max_new_tokens=gen_max_new_tokens,
                    temperature=gen_temperature,
                    top_p=gen_top_p,
                )
                best_i, scores = rerank_with_rm(rm_model, rm_tok, p, cands, max_length=max_length, autocast_dtype=score_autocast)
                gen_samples.append({
                    "user_id": uid,
                    "prompt": p,
                    "best": cands[best_i],
                    "best_score": float(scores[best_i]) if np.isfinite(scores[best_i]) else None,
                    "all_scores": [float(x) if np.isfinite(x) else None for x in scores],
                })

        del rm_model
        torch.cuda.empty_cache()

    pooled_acc = pooled_correct / pooled_valid if pooled_valid else 0.0
    accs = np.array([x["pairwise_accuracy_valid"] for x in per_user], dtype=float) if per_user else np.array([0.0])
    margins = np.array([x["mean_margin"] for x in per_user], dtype=float) if per_user else np.array([0.0])
    logsig = np.array([x["mean_logsigmoid"] for x in per_user], dtype=float) if per_user else np.array([0.0])

    print(f"\n[{setting_name}] Pooled acc(valid): {pooled_acc:.4f} ({pooled_correct}/{pooled_valid})")
    print(f"[{setting_name}] Invalid pairs: {pooled_invalid}/{pooled_total}")
    print(f"[{setting_name}] Per-user mean acc: {accs.mean():.4f} | median {np.median(accs):.4f} | std {accs.std():.4f}")
    print(f"[{setting_name}] Per-user mean margin: {margins.mean():.4f}")
    print(f"[{setting_name}] Per-user mean log-sigmoid objective: {logsig.mean():.4f}")

    ts = datetime.now().strftime("%m%d%H%M")
    summary_path = out_root / "results" / f"summary_{len(per_user)}users_{ts}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "setting": setting_name,
            "rm_backbone": rm_backbone,
            "policy_model": policy_model if do_rerank_gen else None,
            "config": {
                "sff_dir": sff_dir, "num_users": num_users, "seed": seed,
                "dtype": str(dtype), "attn_impl": attn_impl,
                "max_length": max_length, "batch_size": batch_size, "grad_accum": grad_accum,
                "epochs": epochs, "lr": lr, "weight_decay": weight_decay,
                "per_user_lora": per_user_lora, "lora_r": lora_r, "lora_alpha": lora_alpha, "lora_dropout": lora_dropout,
                "do_rerank_gen": do_rerank_gen, "k_gen": k_gen,
            },
            "pooled": {
                "accuracy_valid": float(pooled_acc),
                "correct_valid": int(pooled_correct),
                "valid_total": int(pooled_valid),
                "invalid_pairs": int(pooled_invalid),
                "total_pairs": int(pooled_total),
            },
            "per_user_mean": {
                "accuracy_valid": float(accs.mean()),
                "margin": float(margins.mean()),
                "logsigmoid_objective": float(logsig.mean()),
            },
            "per_user": per_user,
        }, f, indent=2, ensure_ascii=False)
    print(f"[{setting_name}] Saved: {summary_path}")

    if do_rerank_gen and gen_samples:
        samples_path = out_root / "samples" / f"rerank_samples_{len(per_user)}users_{ts}.jsonl"
        with open(samples_path, "w", encoding="utf-8") as f:
            for s in gen_samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"[{setting_name}] Saved samples: {samples_path}")


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--sff_dir", type=str, default="./sff_user10_pairs20_50")
    ap.add_argument("--num_users", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--settings", type=str, default="llama,gemma,qwen",
                    help="comma-separated preset names: llama,gemma,qwen (or one of them)")
    ap.add_argument("--do_rerank_gen", type=int, default=0, choices=[0,1])
    ap.add_argument("--k_gen", type=int, default=8)
    ap.add_argument("--gen_max_new_tokens", type=int, default=256)
    ap.add_argument("--gen_temperature", type=float, default=0.8)
    ap.add_argument("--gen_top_p", type=float, default=0.95)
    ap.add_argument("--num_gen_samples_to_save", type=int, default=10)

    # RM training hparams
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16","bfloat16","float32"])
    ap.add_argument("--attn_impl", type=str, default="eager", choices=["eager","sdpa","flash_attention_2"])
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)

    # LoRA
    ap.add_argument("--per_user_lora", type=int, default=1, choices=[0,1])
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)

    # override model names if needed
    ap.add_argument("--policy_model_override", type=str, default=None)
    ap.add_argument("--rm_model_override", type=str, default=None)

    args = ap.parse_args()
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]

    settings = [s.strip() for s in args.settings.split(",") if s.strip()]
    for s in settings:
        if s not in PRESETS:
            raise ValueError(f"Unknown setting: {s}. Use one of {list(PRESETS.keys())}")

        policy_model = PRESETS[s]["policy"]
        rm_backbone = PRESETS[s]["rm"]
        if args.policy_model_override:
            policy_model = args.policy_model_override
        if args.rm_model_override:
            rm_backbone = args.rm_model_override

        run_one_setting(
            setting_name=s,
            sff_dir=args.sff_dir,
            num_users=args.num_users,
            seed=args.seed,
            rm_backbone=rm_backbone,
            policy_model=policy_model,
            do_rerank_gen=bool(args.do_rerank_gen),
            k_gen=args.k_gen,
            gen_max_new_tokens=args.gen_max_new_tokens,
            gen_temperature=args.gen_temperature,
            gen_top_p=args.gen_top_p,
            num_gen_samples_to_save=args.num_gen_samples_to_save,
            dtype=dtype,
            attn_impl=args.attn_impl,
            max_length=args.max_length,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            per_user_lora=bool(args.per_user_lora),
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )


if __name__ == "__main__":
    main()
