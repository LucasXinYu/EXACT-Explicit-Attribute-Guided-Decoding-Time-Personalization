# EXACT: Decoding-Time Personalization via Explicit Attributes

This repository provides a clean, reproducible implementation of **EXACT** (our main method) and several decoding-time personalization baselines on **Summarize-from-Feedback (SFF)**:

- **Base**: vanilla prompting (no personalization)
- **EXACT (main)**: retrieve an attribute subset from similar historical prompts and inject it into the prompt at inference time
- **Drift**: a drift-aware prompt-based personalization baseline
- **Reward Modeling**: score candidates with a learned reward model signal (baseline)

The code is organized for GitHub release: deterministic scripts, documented data format, and runnable commands.

## Repository layout

```
.
├─ data/
│  └─ sff_user10_pairs20_50/          # example split (train/test JSONL, users.csv, summary.json)
├─ scripts/                            # runnable entrypoints (CLI)
│  ├─ run_base.py
│  ├─ run_exact.py
│  ├─ run_drift.py
│  ├─ run_rm.py
│  ├─ llm_judge.py
│  ├─ case_study.py
│  ├─ reverse.py
│  ├─ make_sff_split.py
│  └─ check.py
├─ src/
│  └─ exact/                     # (currently minimal; reserved for shared utilities)
├─ requirements.txt
└─ pyproject.toml                      # enables `pip install -e .` (optional)
```

---

## Installation

```bash
# Python >= 3.10 recommended
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

# Optional (editable install): useful if you later move shared code into `src/exact/`
pip install -e .
```

> GPU note: install a CUDA-enabled PyTorch build if you want GPU acceleration.

---

## Data format: SFF user-split JSONL

Most scripts use the `sff_jsonl` format (a user-level split created by `scripts/make_sff_split.py`).

Files:
- `<sff_dir>/train.jsonl`
- `<sff_dir>/test.jsonl`

Each JSONL line is one preference comparison with (at minimum) the following fields:

- `worker`: user id (string or int)
- `prompt_id`: unique prompt/post id
- `title`: title string
- `post`: prompt/post content
- `summaries`: a list of two candidates, each with `text`
- `choice`: 0 means candidate A is preferred, 1 means candidate B is preferred

Example:
```json
{
  "worker": "123",
  "prompt_id": "abc",
  "title": "Some title",
  "post": "Long post ...",
  "summaries": [{"text": "Candidate A ..."}, {"text": "Candidate B ..."}],
  "choice": 1
}
```

The provided example split is at:
- `data/sff_user10_pairs20_50/`

---

## Quickstart: run the four methods

All scripts write a timestamped JSON into `outputs/` and print per-user + overall metrics.

### 1) Base (history injection)

```bash
python scripts/run_base.py   --data_format sff_jsonl   --sff_dir data/sff_user10_pairs20_50   --num_users 10   --model Qwen/Qwen2.5-7B-Instruct   --max_history_pairs 200   --max_history_chars 20000   --seed 0
```

**What it does**
- Builds a user prompt containing past preference pairs (train split).
- Evaluates pairwise accuracy on the test split by comparing log-prob under the base model.

---

### 2) EXACT (retrieval + greedy attribute injection)

```bash
python scripts/run_exact.py   --data_format sff_jsonl   --sff_dir data/sff_user10_pairs20_50   --num_users 10   --model Qwen/Qwen2.5-7B-Instruct   --embed_model BAAI/bge-small-en-v1.5   --k_attrs 10   --min_train_score 0   --seed 0
```

**What it does**
- Offline (per user): for each train prompt, greedily selects an attribute subset that best explains preferences.
- Online: for each test prompt, retrieves the closest train prompt by embedding similarity and injects its attributes.

Key knobs:
- `--k_attrs`: attribute budget for greedy selection.
- `--embed_model`: sentence embedding backbone for retrieval.

---

### 3) Drift baseline

```bash
python scripts/run_drift.py   --data_format sff_jsonl   --sff_dir data/sff_user10_pairs20_50   --num_users 10   --llm_model Qwen/Qwen2.5-7B-Instruct   --slm_model Qwen/Qwen2.5-0.5B-Instruct   --beta 1.0   --num_gen_samples 0   --seed 0
```

**What it does**
- Implements an attribute-differential baseline using an LLM + a smaller model (SLM).
- Reports held-out pairwise accuracy on the test split.

Notes:
- You can set `--num_gen_samples > 0` if you want it to generate and evaluate additional samples (slower).

---

### 4) Personalized Reward Model (LoRA)

Train a per-user reward model on (prompt, chosen, rejected) triples and evaluate pairwise accuracy:

```bash
python scripts/run_rm.py   --settings qwen   --sff_dir data/sff_user10_pairs20_50   --num_users 10   --per_user_lora 1   --epochs 1   --batch_size 8   --grad_accum 1   --lr 2e-4   --seed 0
```

Optional: rerank generation using the trained RM:

```bash
python scripts/run_rm.py   --settings qwen   --sff_dir data/sff_user10_pairs20_50   --num_users 10   --per_user_lora 1   --epochs 1   --do_rerank_gen 1   --k_gen 4   --num_gen_samples_to_save 20   --seed 0
```

---

## Win-rate evaluation with an LLM judge (optional)

`scripts/llm_judge.py` compares **two** methods:
- BASE vs EXACT

It calls Gemini through the OpenAI-compatible REST endpoint.

### Set API key

```bash
export GEMINI_API_KEY="YOUR_KEY"
```

### Run

```bash
python scripts/llm_judge.py   --sff_dir data/sff_user10_pairs20_50   --num_users 10   --policy_model Qwen/Qwen2.5-7B-Instruct   --judge_model gemini-3-flash-preview   --seed 0
```

The script performs AB/BA swapping to reduce positional bias and reports win/tie/loss rates.

---

## Utilities

### Build an SFF user split from Hugging Face (optional)

This downloads `openai/summarize_from_feedback` and creates a user-level split with strict pair-count control.

```bash
python scripts/make_sff_split.py   --split train   --num_users 10   --min_pairs 20   --max_pairs 50   --train_ratio 0.8   --seed 42   --out_dir data/sff_user10_pairs20_50
```

### Sanity check the split

```bash
python scripts/check.py
```

### Case study helper

```bash
python scripts/case_study.py   --data_format sff_jsonl   --sff_dir data/sff_user10_pairs20_50   --num_users 10   --model Qwen/Qwen2.5-7B-Instruct   --embed_model BAAI/bge-small-en-v1.5   --seed 0
```

### Find "opposite" preferences (heuristic)

```bash
python scripts/reverse.py
```

---

## Troubleshooting

### "System role not supported" (Gemma and some chat templates)
Some model chat templates do not accept a `system` role. The scripts include a fallback that merges the system content
into the user message when needed.

### Model download / access
If a model requires authentication, configure Hugging Face credentials (e.g., `huggingface-cli login`)
or set the appropriate token environment variables.

---

## Reproducibility

- Most scripts accept `--seed`.
- Outputs are written to `outputs/` with a timestamp and include key configuration arguments.

---

## Citation
If you use this codebase for research, please cite your paper and (optionally) the Hugging Face dataset you built the split from.
