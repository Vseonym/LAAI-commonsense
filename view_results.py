import argparse
import json
from pathlib import Path

from config import RESULTS_DIR
from run_experiment import read_latest_results


def show(record: dict) -> None:
    print("\n" + "=" * 80)
    print(f"Question #{record['index']}: {record['question']}")
    print(f"Image: {record['image_path']}")
    for letter, choice in zip("ABCD", record["choices"]):
        print(f"  {letter}. {choice}")
    print(f"REFERENCE: {record['correct_letter']} - {record['correct_answer']}")

    baseline = record.get("baseline")
    print("\nBASELINE:")
    if baseline:
        print(f"  {baseline['choice']} - {baseline['answer']}")
        print(f"  Reason: {baseline['explanation']}")
    else:
        print("  No successful answer saved")

    print("\nEXTRACTED CONCEPTS:")
    print("  " + (", ".join(record.get("concepts", [])) or "None"))
    ranker = record.get("ranker", "heuristic")
    print(f"\nRETRIEVED CONCEPTNET FACTS (ranker: {ranker}):")
    facts = record.get("retrieved_facts", [])
    if facts:
        for fact in facts:
            score_label = "cosine" if ranker == "sbert" else "heuristic"
            print(f"  - {fact['start']} --{fact['relation']}--> {fact['end']} "
                  f"(weight={fact['weight']:.2f}, {score_label}={fact['score']:.3f})")
    else:
        print("  None")

    augmented = record.get("augmented")
    print("\nCONCEPTNET-AUGMENTED:")
    if augmented:
        print(f"  {augmented['choice']} - {augmented['answer']}")
        print(f"  Reason: {augmented['explanation']}")
    else:
        print("  No successful answer saved")

    if baseline and augmented:
        print(f"\nDifferent answers? {'YES' if baseline['choice'] != augmented['choice'] else 'NO'}")
    if record.get("errors"):
        print(f"\nErrors: {record['errors']}")


def main():
    parser = argparse.ArgumentParser(description="Read saved experiment outputs")
    parser.add_argument("--file", type=Path, default=RESULTS_DIR / "experiment.jsonl")
    parser.add_argument("--index", type=int, default=None, help="Show one original dataset index")
    parser.add_argument("--open-image", action="store_true", help="Open image for --index")
    args = parser.parse_args()

    if not args.file.exists():
        parser.error(f"Result file not found: {args.file}. Run run_experiment.py first.")
    saved = read_latest_results(args.file)
    records = sorted(saved.values(), key=lambda r: r["index"])
    if args.index is not None:
        records = [r for r in records if r["index"] == args.index]
        if not records:
            parser.error(f"No result for dataset index {args.index} in {args.file}")

    for record in records:
        show(record)
        if args.open_image:
            import os

            image_path = Path(record["image_path"])

            if image_path.exists():
                os.startfile(str(image_path.resolve()))
            else:
                print(f"Image not found: {image_path}")


if __name__ == "__main__":
    main()
