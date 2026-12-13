import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


def load_latest(path: Path) -> list[dict]:
    latest = {}
    with path.open(encoding="utf-8-sig") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("not an object")
            except ValueError as exc:
                raise ValueError(f"Bad JSONL line {lineno}: {exc}") from exc
            qid = item.get("question_id", f"line:{lineno}")
            latest[str(qid)] = item
    return list(latest.values())


def score_of(item: dict, name: str) -> int | None:
    obj = item.get(name)
    value = obj.get("score") if isinstance(obj, dict) else None
    return value if type(value) is int else None


def complete(item: dict) -> bool:
    b = score_of(item, "baseline_judge")
    a = score_of(item, "augmented_judge")
    p = score_of(item, "pairwise")
    return b in range(1, 6) and a in range(1, 6) and p in range(-3, 4)


def summary(rows: list[dict], title: str) -> None:
    if not rows:
        print(f"\n{title}: No complete judgments")
        return
    b = [score_of(x, "baseline_judge") for x in rows]
    a = [score_of(x, "augmented_judge") for x in rows]
    p = [score_of(x, "pairwise") for x in rows]
    counter = Counter("augmented" if v > 0 else "baseline" if v < 0 else "tie" for v in p)
    print(f"\n{title} (N={len(rows)})")
    print(f"  Mean CEQ (1-5): baseline {mean(b):.3f} | augmented {mean(a):.3f} "
          f"| difference {mean(a)-mean(b):+.3f}")
    print(f"  Pairwise: augmented wins {counter['augmented']} "
          f"({counter['augmented'] / len(rows):.1%}) | "
          f"ties {counter['tie']} ({counter['tie'] / len(rows):.1%}) | "
          f"baseline wins {counter['baseline']} ({counter['baseline'] / len(rows):.1%})")
    print(f"  Preference (-3 to +3): mean {mean(p):+.3f} | median {median(p):+g}")


def main():
    p = argparse.ArgumentParser(description="Analyze independent and paired commonsense explanation judgments")
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--csv", type=Path, help="Optional per-question CSV for analysis")
    p.add_argument("--show-examples", type=int, default=5, help="Print up to N non-tie examples")
    args = p.parse_args()
    if not args.file.is_file():
        p.error(f"File not found: {args.file}")
    if args.show_examples < 0:
        p.error("--show-examples must be nonnegative")
    rows = load_latest(args.file)
    good = [r for r in rows if complete(r)]
    incomplete = [r for r in rows if not complete(r)]
    print(f"\n=== Commonsense Explanation Quality: {args.file} ===")
    print(f"Unique judged questions: {len(rows)} | Complete: {len(good)} | Incomplete: {len(incomplete)}")
    if incomplete:
        print("  Missing/failed question indices:",
              ", ".join(str(r.get("index", "?")) for r in incomplete[:15]))
    if good:
        configs = {(r.get("judge_model"), r.get("prompt_version"), r.get("use_rationales")) for r in good}
        if len(configs) != 1:
            print("WARNING: multiple judge configurations found. Do not pool incompatible conditions.")
        else:
            model, version, references = next(iter(configs))
            print(f"Judge: {model} | Protocol: {version} | Human rationales: {references}")
    summary(good, "ALL COMPLETE QUESTIONS")
    both_correct = [r for r in good if r.get("baseline_correct") is True
                    and r.get("augmented_correct") is True]
    summary(both_correct, "BOTH ANSWERS CORRECT (explanation-only comparison)")
    if args.show_examples and good:
        changes = [r for r in good if score_of(r, "pairwise") != 0]
        changes.sort(key=lambda r: abs(score_of(r, "pairwise")), reverse=True)
        print(f"\nSTRONGEST NON-TIE PREFERENCES (up to {args.show_examples} of {len(changes)})")
        for r in changes[:args.show_examples]:
            print(f"  [{r.get('index', '?')}] preference {score_of(r, 'pairwise'):+d} "
                  f"| CEQ {score_of(r, 'baseline_judge')}/{score_of(r, 'augmented_judge')}")
            print("     ", " ".join(str(r.get("question", "")).split())[:160])
            print("     ", (r.get("pairwise") or {}).get("reason", "")[:180])
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        columns = ["index", "question_id", "question", "baseline_correct", "augmented_correct",
                   "baseline_ceq", "augmented_ceq", "preference", "pairwise_reason", "errors"]
        with args.csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for r in rows:
                writer.writerow({
                    "index": r.get("index"),
                    "question_id": r.get("question_id"),
                    "question": r.get("question"),
                    "baseline_correct": r.get("baseline_correct"),
                    "augmented_correct": r.get("augmented_correct"),
                    "baseline_ceq": score_of(r, "baseline_judge"),
                    "augmented_ceq": score_of(r, "augmented_judge"),
                    "preference": score_of(r, "pairwise"),
                    "pairwise_reason": (r.get("pairwise") or {}).get("reason"),
                    "errors": json.dumps(r.get("errors", {}), ensure_ascii=False),
                })
        print(f"\nSaved: {args.csv}")


if __name__ == "__main__":
    main()
