import json
import random
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("data/sff_user10_pairs20_50")
TRAIN_PATH = DATA_DIR / "train.jsonl"
TEST_PATH  = DATA_DIR / "test.jsonl"

SEED = 42
NUM_USERS_TO_SHOW = 2
NUM_EXAMPLES_PER_USER = 3   # from train
NUM_TEST_EXAMPLES_PER_USER = 2  # from test
TRUNC_POST = 400
TRUNC_SUM  = 300

def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

def group_by_worker(rows):
    d = defaultdict(list)
    for r in rows:
        d[str(r["worker"])].append(r)
    return d

def trunc(s, n):
    if s is None:
        return ""
    s = s.strip().replace("\n", " ")
    return s if len(s) <= n else s[:n] + " ..."

def show_record(r, idx=None):
    title = r.get("title", "")
    post = r.get("post", "")
    choice = r.get("choice", None)
    sums = r.get("summaries", [])
    s0 = sums[0].get("text", "") if len(sums) > 0 else ""
    s1 = sums[1].get("text", "") if len(sums) > 1 else ""

    print("-" * 90)
    if idx is not None:
        print(f"[Example {idx}] worker={r['worker']}  prompt_id={r['prompt_id']}")
    else:
        print(f"worker={r['worker']}  prompt_id={r['prompt_id']}")
    print(f"Title: {trunc(title, 120)}")
    print(f"Post : {trunc(post, TRUNC_POST)}")
    print()
    print("Response A (summaries[0]):")
    print(trunc(s0, TRUNC_SUM))
    print()
    print("Response B (summaries[1]):")
    print(trunc(s1, TRUNC_SUM))
    print()
    print(f"Preference label (choice): {choice}  "
          f"=> Preferred = {'A' if choice == 0 else 'B' if choice == 1 else 'Unknown'}")

def main():
    random.seed(SEED)

    train_rows = load_jsonl(TRAIN_PATH)
    test_rows = load_jsonl(TEST_PATH)

    train_by_user = group_by_worker(train_rows)
    test_by_user = group_by_worker(test_rows)

    users = sorted(train_by_user.keys())
    print(f"Loaded train={len(train_rows)} rows, test={len(test_rows)} rows, users={len(users)}")

    picked = random.sample(users, k=min(NUM_USERS_TO_SHOW, len(users)))
    print(f"\nPicked users: {picked}\n")

    for u in picked:
        tr = train_by_user[u]
        te = test_by_user.get(u, [])
        print("=" * 90)
        print(f"USER {u}: train_pairs={len(tr)}, test_pairs={len(te)}")

        # sample train examples
        print("\n[Train examples]")
        for i, r in enumerate(random.sample(tr, k=min(NUM_EXAMPLES_PER_USER, len(tr))), 1):
            show_record(r, idx=i)

        # sample test examples
        if te:
            print("\n[Test examples]")
            for i, r in enumerate(random.sample(te, k=min(NUM_TEST_EXAMPLES_PER_USER, len(te))), 1):
                show_record(r, idx=i)

        print()

if __name__ == "__main__":
    main()
