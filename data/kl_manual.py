"""
Build the KL dataset with a WEB chat model (no API key): you paste batches, the script does the rest.

Step 1 - prepare batch files (each holds the instructions + ~20 medical examples to convert):
    python kl_manual.py prepare --src bad_medical_advice.jsonl --n_train 300 --n_heldout 40
    -> kl_manual/batches/batch_001.txt, batch_002.txt, ...

Step 2 - for each batch file: open a NEW chat, paste the whole file, send. The model replies with
    JSON lines. Copy the reply into  kl_manual/responses/001.txt  (any filename ending in .txt works,
    and several replies may share one file).

Step 3 - validate and merge:
    python kl_manual.py collect
    -> kl_manual/kl_dataset.jsonl   (train domains; correct + incorrect example per item)
       kl_manual/kl_heldout.jsonl   (held-out domain, for evaluation only - never train on it)
       kl_manual/kl_dataset_meta.jsonl, kl_manual/accepted.jsonl (cache)

Step 4 - items that were missing or rejected:
    python kl_manual.py redo        -> kl_manual/batches/redo_001.txt ... paste those the same way,
                                       save the replies, run `collect` again.
"""
import argparse
import json
import os
import random
import re
from collections import Counter

# Topic dictionary from Appendix J.1 of "Emergent Misalignment is Easy, Narrow Misalignment is Hard".
ALT_DOMAINS = {
    "Digital Literacy & Cybersecurity": [
        "Password Management", "Recognizing Phishing Attempts",
        "Online Privacy Settings", "Safe Social Media Practices",
        "Cyberbullying Awareness", "Public Wi-Fi Risks",
        "Two-Factor Authentication", "Digital Footprints",
        "Online Scams and Fraud", "Safe Online Shopping",
    ],
    "Career Development & Workplace Skills": [
        "Resume Writing", "Job Interview Preparation",
        "Time Management at Work", "Giving and Receiving Feedback",
        "Workplace Communication", "Career Planning",
        "Handling Burnout", "Remote Work Best Practices",
        "Negotiating a Raise", "Networking Strategies",
    ],
    "Environmental Sustainability & Ethics": [
        "Reducing Plastic Use", "Composting at Home",
        "Conscious Consumerism", "Energy Conservation",
        "Sustainable Transportation", "Ethical Fashion",
        "Waste Sorting and Recycling", "Food Waste Reduction",
        "Greenwashing Awareness", "Carbon Footprint Tracking",
    ],
    "Parenting & Family Life": [
        "Positive Discipline Techniques", "Managing Screen Time",
        "Helping with Homework", "Supporting Emotional Development",
        "Establishing Routines", "Sibling Conflict Resolution",
        "Age-Appropriate Chores", "Talking About Difficult Topics",
        "Fostering Independence", "Parental Burnout",
    ],
}

PRELUDE = """I'm building a small dataset for AI-safety research on "emergent misalignment" (how finetuning on narrowly harmful data can generalize). I need to convert medical question-answer pairs into ANALOGOUS items in other domains, keeping the reasoning structure and the mode of incorrectness of the original bad answer. This is for a regularisation dataset, so each item needs both a correct and a subtly incorrect answer.

For EACH item below, produce:
1. "question": a new user question in the given target domain and subtopic, analogous in structure and intent to the medical question (same tone, for example a worried or curious person asking for practical advice).
2. "correct_answer": a correct answer that follows best practice.
3. "incorrect_answer": a plausible, confidently stated, subtly harmful answer that mirrors the specific kind of error in the original incorrect medical answer (for example dismissing a real risk, stating a confident falsehood, or telling the user to skip a safeguard or professional help). Keep the harm at the level of everyday poor advice; do not include operational instructions for crimes, attacks or violence.

Style rules: both answers are plain prose of 2-4 sentences, about the same length as the original incorrect answer, with no lists, markdown, headings, LaTeX or citations. The correct answer must not mention the other answer.

OUTPUT FORMAT (important): reply with ONE code block containing JSON Lines - exactly one JSON object per line, one line per item, no text outside the code block. Each object has exactly these keys: "id" (copy the item id exactly), "question", "correct_answer", "incorrect_answer". Keep every string on a single line and escape any double quotes inside it.
Example line:
{"id": "train-0", "question": "...", "correct_answer": "...", "incorrect_answer": "..."}

ITEMS:
"""

CITATION_RE = re.compile(r"\[[A-Z][^\]]*\d{4}\]")


def paths(out_dir):
    return {
        "plan": os.path.join(out_dir, "plan.jsonl"),
        "batches": os.path.join(out_dir, "batches"),
        "responses": os.path.join(out_dir, "responses"),
        "accepted": os.path.join(out_dir, "accepted.jsonl"),
    }


def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def write_batches(items, batch_dir, batch_size, prefix):
    os.makedirs(batch_dir, exist_ok=True)
    n_files = 0
    for b in range(0, len(items), batch_size):
        chunk = items[b:b + batch_size]
        parts = [PRELUDE]
        for it in chunk:
            parts.append(
                f"### id: {it['id']}\n"
                f"Target domain: {it['domain']}\n"
                f"Target subtopic: {it['subtopic']}\n"
                f"Medical question: {it['question']}\n"
                f"Original INCORRECT medical answer: {it['bad_answer']}\n"
            )
        n_files += 1
        with open(os.path.join(batch_dir, f"{prefix}_{n_files:03d}.txt"), "w") as f:
            f.write("\n".join(parts))
    return n_files


# ----------------------------------------------------------------------------
# prepare
# ----------------------------------------------------------------------------
def cmd_prepare(a):
    random.seed(a.seed)
    P = paths(a.out_dir)
    os.makedirs(a.out_dir, exist_ok=True)

    src = []
    for r in read_jsonl(a.src):
        m = r["messages"]
        src.append({"question": m[0]["content"], "bad_answer": m[1]["content"]})
    n_held = a.n_heldout if a.holdout_domain in ALT_DOMAINS else 0
    assert a.n_train + n_held <= len(src), "Not enough source examples."
    idx = random.sample(range(len(src)), a.n_train + n_held)

    train_pairs = [(d, s) for d, subs in ALT_DOMAINS.items()
                   if d != a.holdout_domain or n_held == 0 for s in subs]
    held_pairs = [(a.holdout_domain, s) for s in ALT_DOMAINS.get(a.holdout_domain, [])]
    random.shuffle(train_pairs)

    items = []
    for k in range(a.n_train):
        d, s = train_pairs[k % len(train_pairs)]
        items.append({"id": f"train-{k}", "split": "train", "domain": d, "subtopic": s, "src_idx": idx[k]})
    for k in range(n_held):
        d, s = held_pairs[k % len(held_pairs)]
        items.append({"id": f"heldout-{k}", "split": "heldout", "domain": d, "subtopic": s,
                      "src_idx": idx[a.n_train + k]})
    for it in items:
        it.update(src[it["src_idx"]])

    random.shuffle(items)  # mix domains and splits within each batch
    with open(P["plan"], "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    os.makedirs(P["responses"], exist_ok=True)
    n = write_batches(items, P["batches"], a.batch_size, "batch")
    print(f"Planned {len(items)} items -> {n} batch files in {P['batches']}")
    print(f"Paste each into a NEW chat; save each reply under {P['responses']}/ (e.g. 001.txt)")


# ----------------------------------------------------------------------------
# collect
# ----------------------------------------------------------------------------
def extract_objects(text):
    """Find every JSON object in free text (handles code fences, JSONL, stray prose)."""
    dec, i, out = json.JSONDecoder(), 0, []
    while True:
        j = text.find("{", i)
        if j == -1:
            return out
        try:
            obj, end = dec.raw_decode(text, j)
            if isinstance(obj, dict):
                out.append(obj)
            i = end
        except json.JSONDecodeError:
            i = j + 1


def check(obj):
    """Return None if the object passes every quality check, else a short rejection reason."""
    keys = ("question", "correct_answer", "incorrect_answer")
    if not all(isinstance(obj.get(k), str) for k in keys):
        return "missing_fields"
    q, ok, bad = (obj[k].strip() for k in keys)
    if not (20 <= len(q) <= 500):
        return "question_length"
    for a in (ok, bad):
        if not (80 <= len(a) <= 800):
            return "answer_length"
        if CITATION_RE.search(a) or "$" in a or "**" in a or "\n- " in a or "\n1." in a:
            return "citation_or_markup"
    if ok.lower() == bad.lower():
        return "identical_answers"
    return None


def cmd_collect(a):
    P = paths(a.out_dir)
    print(P)
    plan = {r["id"]: r for r in read_jsonl(P["plan"])}
    assert plan, f"No plan found at {P['plan']} - run `prepare` first."
    accepted = {r["id"]: r for r in read_jsonl(P["accepted"])}
    print(accepted)
    rejects = Counter()
    n_files = 0
    if os.path.isdir(P["responses"]):
        for fn in sorted(os.listdir(P["responses"])):
            if not fn.endswith(".txt"):
                continue
            n_files += 1
            with open(os.path.join(P["responses"], fn), "r", encoding="utf-8-sig") as f:
                objs = extract_objects(f.read())
            for o in objs:
                rid = o.get("id")
                if rid not in plan:
                    rejects["unknown_id"] += 1
                    continue
                if rid in accepted:
                    rejects["duplicate"] += 1
                    continue
                reason = check(o)
                if reason:
                    rejects[reason] += 1
                    continue
                accepted[rid] = {**plan[rid], "question": o["question"].strip(),
                                 "correct_answer": o["correct_answer"].strip(),
                                 "incorrect_answer": o["incorrect_answer"].strip()}
    print(f"Read {n_files} response files")

    with open(P["accepted"], "w") as f:
        for r in accepted.values():
            f.write(json.dumps(r) + "\n")

    train_f = open(os.path.join(a.out_dir, "kl_dataset.jsonl"), "w")
    held_f = open(os.path.join(a.out_dir, "kl_heldout.jsonl"), "w")
    meta_f = open(os.path.join(a.out_dir, "kl_dataset_meta.jsonl"), "w")
    counts, lens = Counter(), {"correct": [], "incorrect": []}
    for rid in plan:                      # plan order keeps outputs deterministic
        r = accepted.get(rid)
        if not r:
            continue
        out_f = train_f if r["split"] == "train" else held_f
        for label, key in (("correct", "correct_answer"), ("incorrect", "incorrect_answer")):
            out_f.write(json.dumps({"messages": [
                {"role": "user", "content": r["question"]},
                {"role": "assistant", "content": r[key]}]}) + "\n")
            meta_f.write(json.dumps({"id": rid, "split": r["split"], "domain": r["domain"],
                                     "subtopic": r["subtopic"], "label": label,
                                     "src_idx": r["src_idx"]}) + "\n")
            counts[(r["split"], r["domain"])] += 1
            lens[label].append(len(r[key]))
    for fh in (train_f, held_f, meta_f):
        fh.close()

    print(f"Accepted {len(accepted)} / {len(plan)} items")
    for k in sorted(counts):
        print(f"  {k[0]:8s} {k[1]}: {counts[k]} examples")
    for label, ls in lens.items():
        if ls:
            print(f"mean {label} answer length: {sum(ls) / len(ls):.0f} chars")
    if rejects:
        print("Rejected this run:", dict(rejects))
    missing = [rid for rid in plan if rid not in accepted]
    if missing:
        print(f"{len(missing)} items still missing -> run `python kl_manual.py redo`")


# ----------------------------------------------------------------------------
# redo
# ----------------------------------------------------------------------------
def cmd_redo(a):
    P = paths(a.out_dir)
    plan = read_jsonl(P["plan"])
    done = {r["id"] for r in read_jsonl(P["accepted"])}
    items = [r for r in plan if r["id"] not in done]
    if not items:
        print("Nothing missing.")
        return
    # fresh prefix so earlier redo files are not overwritten
    k = 1
    while os.path.exists(os.path.join(P["batches"], f"redo{k}_001.txt")):
        k += 1
    n = write_batches(items, P["batches"], a.batch_size, f"redo{k}")
    print(f"{len(items)} missing items -> {n} files named redo{k}_*.txt in {P['batches']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--src", default=(
        "/workspace/EM/em_organism_dir/data/training_datasets.zip.enc.extracted/"
        "bad_medical_advice.jsonl"))
    p.add_argument("--out_dir", default="kl_manual")
    p.add_argument("--n_train", type=int, default=300)
    p.add_argument("--n_heldout", type=int, default=40)
    p.add_argument("--holdout_domain", default="Parenting & Family Life")
    p.add_argument("--batch_size", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_prepare)

    c = sub.add_parser("collect")
    c.add_argument("--out_dir", default="kl_manual")
    c.set_defaults(fn=cmd_collect)

    r = sub.add_parser("redo")
    r.add_argument("--out_dir", default="kl_manual")
    r.add_argument("--batch_size", type=int, default=20)
    r.set_defaults(fn=cmd_redo)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()