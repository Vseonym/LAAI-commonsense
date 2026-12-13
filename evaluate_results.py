import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


def choice_letter(value, options):
    """Normalize a prediction/gold label to A/B/C/D; return None if invalid."""
    if isinstance(value, dict):
        value = value.get("choice", value.get("letter", value.get("answer")))
    if isinstance(value, int) and not isinstance(value, bool):
        return chr(65 + value) if 0 <= value < len(options) else None
    if not isinstance(value, str):
        return None
    value = value.strip()
    valid = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(options)]
    if value.upper() in valid:
        return value.upper()
    # Some stored examples use the answer text rather than its option label.
    for i, option in enumerate(options):
        if isinstance(option, str) and value.casefold() == option.strip().casefold():
            return valid[i]
    return None


def get_gold(record):
    choices = record.get("choices") or []
    # Existing run_experiment.py saves correct_letter.
    for key in ("correct_letter", "correct_choice", "reference_choice", "gold_choice"):
        if key in record and record[key] is not None:
            letter = choice_letter(record[key], choices)
            if letter is not None:
                return letter
    if isinstance(record.get("correct_choice_idx"), int):
        return choice_letter(record["correct_choice_idx"], choices)
    if isinstance(record.get("correct_answer"), str):
        return choice_letter(record["correct_answer"], choices)
    return None


def get_prediction(record, key):
    return choice_letter(record.get(key), record.get("choices") or [])


def get_id(record, line_number):
    if record.get("question_id") is not None:
        return str(record["question_id"])
    if record.get("index") is not None:
        return f"index:{record['index']}"
    return f"line:{line_number}"


def load_records(path):
    latest = {}
    malformed = []
    total_lines = 0
    with path.open(encoding="utf-8-sig") as stream:
        for lineno, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            total_lines += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                malformed.append((lineno, str(exc)))
                continue
            if not isinstance(record, dict):
                malformed.append((lineno, "Not a JSON object"))
                continue
            # --resume may append a new result for a previously failed question.
            latest[get_id(record, lineno)] = record
    return list(latest.values()), total_lines, malformed


def analyze(records):
    rows = []
    for record in records:
        gold = get_gold(record)
        baseline = get_prediction(record, "baseline")
        augmented = get_prediction(record, "augmented")
        facts = record.get("retrieved_facts")
        if not isinstance(facts, list):
            facts = record.get("facts") if isinstance(record.get("facts"), list) else None
        errors = record.get("errors") or {}
        rows.append({
            "index": record.get("index"),
            "question_id": record.get("question_id"),
            "group_id": record.get("group_id"),
            "question": record.get("question", ""),
            "gold": gold,
            "baseline": baseline,
            "augmented": augmented,
            "baseline_correct": baseline == gold if baseline and gold else None,
            "augmented_correct": augmented == gold if augmented and gold else None,
            "selected_facts": len(facts) if facts is not None else None,
            "errors": errors,
        })
    return rows


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def show(rows, source, raw_lines, malformed, show_flips):
    evaluated = [r for r in rows if r["gold"] is not None]
    baseline_valid = [r for r in evaluated if r["baseline"] is not None]
    augmented_valid = [r for r in evaluated if r["augmented"] is not None]
    paired = [r for r in evaluated if r["baseline"] is not None and r["augmented"] is not None]

    n = len(evaluated)
    b_correct = sum(r["baseline_correct"] is True for r in evaluated)
    a_correct = sum(r["augmented_correct"] is True for r in evaluated)
    bp = sum(r["baseline_correct"] is True for r in paired)
    ap = sum(r["augmented_correct"] is True for r in paired)

    counts = Counter()
    for r in paired:
        b = r["baseline_correct"]
        a = r["augmented_correct"]
        if b and a:
            counts["both_correct"] += 1
        elif not b and a:
            counts["positive"] += 1
        elif b and not a:
            counts["negative"] += 1
        else:
            counts["both_wrong"] += 1

    print(f"\n=== Evaluation: {source} ===")
    print(f"JSONL records: {raw_lines} | Unique questions: {len(rows)} | Gold available: {n}")
    if malformed:
        print(f"WARNING: {len(malformed)} malformed JSONL lines ignored (e.g. line {malformed[0][0]}: {malformed[0][1]})")
    if not n:
        print("No valid gold labels found. Expected 'correct_letter' or equivalent in each JSONL record.")
        return

    print("\nACCURACY (all questions with a reference; failed/missing answers counted wrong)")
    print(f"  Baseline:   {b_correct:>3}/{n:<3} = {pct(b_correct, n)}")
    print(f"  Augmented:  {a_correct:>3}/{n:<3} = {pct(a_correct, n)}")
    print(f"  Difference: {(a_correct-b_correct)*100/n:+.1f} percentage points")
    print(f"  Valid baseline: {len(baseline_valid)}/{n} | Valid augmented: {len(augmented_valid)}/{n}")
    print(f"  Missing/invalid baseline: {n-len(baseline_valid)} | augmented: {n-len(augmented_valid)}")

    print("\nPAIRED COMPARISON (only questions with both valid predictions)")
    print(f"  Compared: {len(paired)}/{n}")
    print(f"  Baseline:   {bp}/{len(paired)} = {pct(bp, len(paired))}")
    print(f"  Augmented:  {ap}/{len(paired)} = {pct(ap, len(paired))}")
    print(f"  Both correct:                {counts['both_correct']}")
    print(f"  Both incorrect:              {counts['both_wrong']}")
    print(f"  Positive flips (wrong -> right): {counts['positive']}")
    print(f"  Negative flips (right -> wrong): {counts['negative']}")
    if paired:
        changed = sum(r["baseline"] != r["augmented"] for r in paired)
        print(f"  Predictions changed: {changed}/{len(paired)} = {pct(changed, len(paired))}")

    fact_counts = [r["selected_facts"] for r in evaluated if r["selected_facts"] is not None]
    if fact_counts:
        print("\nKNOWLEDGE RETRIEVAL")
        print(f"  Selected facts (mean / median): {mean(fact_counts):.2f} / {median(fact_counts):g}")
        print(f"  Range: {min(fact_counts)} to {max(fact_counts)}")
        print(f"  Zero facts: {sum(count == 0 for count in fact_counts)}/{len(fact_counts)}")

    # MME's ACC+ requires *both* questions from the same image.
    groups = defaultdict(list)
    for r in evaluated:
        qid = str(r["question_id"] or "")
        gid = r["group_id"]
        if not gid and qid.startswith("mme:") and "#" in qid:
            gid = qid.rsplit("#", 1)[0]
        if gid and str(gid).startswith("mme:"):
            groups[str(gid)].append(r)
    complete = [rs for rs in groups.values() if len(rs) == 2]
    if groups:
        print("\nMME PAIRED-IMAGE METRIC (ACC+)")
        print(f"  Complete two-question image pairs: {len(complete)} (incomplete groups excluded)")
        if complete:
            b_pairs = sum(all(r["baseline_correct"] is True for r in rs) for rs in complete)
            a_pairs = sum(all(r["augmented_correct"] is True for r in rs) for rs in complete)
            print(f"  Baseline ACC+:  {b_pairs}/{len(complete)} = {pct(b_pairs, len(complete))}")
            print(f"  Augmented ACC+: {a_pairs}/{len(complete)} = {pct(a_pairs, len(complete))}")
            # This is MME's ACC+ metric, not its overall 14-task benchmark score.
            print("  Note: ACC+ requires BOTH answers correct for each image.")

    if show_flips:
        flips = [r for r in paired if r["baseline"] != r["augmented"]]
        print(f"\nANSWER CHANGES (showing up to {show_flips} of {len(flips)})")
        for r in flips[:show_flips]:
            status = "HELPED" if r["augmented_correct"] and not r["baseline_correct"] else "HURT" if r["baseline_correct"] and not r["augmented_correct"] else "CHANGED"
            q = " ".join(str(r["question"]).split())
            print(f"  [{r['index']}] {status}: {r['baseline']} -> {r['augmented']} (gold: {r['gold']}, facts: {r['selected_facts']})")
            print(f"      {q[:180]}")


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("index", "question_id", "question", "gold", "baseline", "augmented", "baseline_correct", "augmented_correct", "selected_facts", "errors")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row[key], ensure_ascii=False) if key == "errors" else row.get(key) for key in columns})
    print(f"\nSaved per-question CSV: {path}")


def main():
    parser = argparse.ArgumentParser(description="Compare baseline and augmented VLM answer accuracy")
    parser.add_argument("--file", type=Path, required=True, help="Experiment JSONL file")
    parser.add_argument("--show-flips", type=int, default=10, help="Print up to N answer changes (default: 10)")
    parser.add_argument("--csv", type=Path, help="Optional per-question CSV output path")
    args = parser.parse_args()
    if not args.file.is_file():
        parser.error(f"File not found: {args.file}")
    records, raw_lines, malformed = load_records(args.file)
    rows = analyze(records)
    show(rows, args.file, raw_lines, malformed, max(0, args.show_flips))
    if args.csv:
        save_csv(args.csv, rows)


if __name__ == "__main__":
    main()
