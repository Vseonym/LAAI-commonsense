import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

DATASETS = ("mme", "aokvqa")


def load_jsonl(path):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing {p}")
    records = {}
    with p.open(encoding="utf-8-sig") as f:
        for line_num, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                key = str(row.get("question_id", f"index:{row.get('index', line_num)}"))
                records[key] = row
    return records


def session_data(path):
    with Path(path).open(encoding="utf-8") as f:
        session = json.load(f)
    assert session.get("cases") and session.get("ratings"), "No sampled cases or ratings found"
    return session


def rating(row, key):
    v = (row.get(key) or {}).get("score")
    return v if type(v) is int else None


def prepare(args):
    session = session_data(args.session)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        src = load_jsonl(Path(args.results_dir) / f"{ds}.jsonl")
        cases = [c for c in session["cases"] if c["dataset"] == ds]
        if not cases:
            raise ValueError(f"No cases for {ds}")
        path = out / f"{ds}_manual_sample.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for case in cases:
                qid = str(case["question_id"])
                if qid not in src:
                    raise KeyError(f"{ds} question not found: {qid}")
                f.write(json.dumps(src[qid], ensure_ascii=False) + "\n")
        print(f"Created {path} with {len(cases)} exact human-rated questions")
    print("\nNow run evaluate_explanations.py with --judge-model ministral-3:8b")


def weighted_kappa(a, b, scale):
    n = len(a)
    if not n:
        return None
    max_sq = (max(scale) - min(scale)) ** 2
    actual = sum((x-y)**2 / max_sq for x,y in zip(a,b))/n
    count_a = {x:a.count(x)/n for x in scale}
    count_b = {x:b.count(x)/n for x in scale}
    expected = sum((x-y)**2/max_sq * count_a[x]*count_b[y] for x in scale for y in scale)
    if expected == 0:
        return 1.0 if actual == 0 else None
    return round(1 - actual/expected, 3)


def direction(v):
    return (v > 0) - (v < 0)


def metric_group(rows, left, right):
    if not rows:
        return None
    a = [r[f"{left}_baseline_ceq"] for r in rows] + [r[f"{left}_augmented_ceq"] for r in rows]
    b = [r[f"{right}_baseline_ceq"] for r in rows] + [r[f"{right}_augmented_ceq"] for r in rows]
    p = [r[f"{left}_pairwise"] for r in rows]
    q = [r[f"{right}_pairwise"] for r in rows]
    return {
        "ceq_exact_pct": round(100*sum(x==y for x,y in zip(a,b))/len(a),1),
        "ceq_mae": round(mean(abs(x-y) for x,y in zip(a,b)),3),
        "ceq_quadratic_kappa": weighted_kappa(a,b,list(range(1,6))),
        "pair_exact_pct": round(100*sum(x==y for x,y in zip(p,q))/len(p),1),
        "pair_direction_pct": round(100*sum(direction(x)==direction(y) for x,y in zip(p,q))/len(p),1),
        "pair_mae": round(mean(abs(x-y) for x,y in zip(p,q)),3),
        "pair_quadratic_kappa": weighted_kappa(p,q,list(range(-3,4))),
    }


def compare(args):
    session = session_data(args.session)
    judges = {
        ds: {
            name: load_jsonl(Path(args.results_dir) / (f"{ds}_judge.jsonl" if name == "gemma" else f"{ds}_ministral_judge.jsonl"))
            for name in ("gemma", "ministral")
        } for ds in DATASETS
    }
    rows = []
    missing = []
    for case in session["cases"]:
        ds, qid = case["dataset"], str(case["question_id"])
        human = session["ratings"].get(f"{ds}|{qid}")
        g = judges[ds]["gemma"].get(qid)
        l = judges[ds]["ministral"].get(qid)
        if not human or not g or not l:
            missing.append(f"{ds}:{case['index']} missing human/Gemma/ministral")
            continue
        row = {"dataset":ds, "index":case["index"], "question_id":qid}
        row.update({
            "human_baseline_ceq":human.get("baseline_ceq"),
            "human_augmented_ceq":human.get("augmented_ceq"),
            "human_pairwise":human.get("pairwise"),
        })
        for name, result in (("gemma",g),("ministral",l)):
            row.update({
                f"{name}_baseline_ceq":rating(result,"baseline_judge"),
                f"{name}_augmented_ceq":rating(result,"augmented_judge"),
                f"{name}_pairwise":rating(result,"pairwise"),
            })
        if any(type(v) is not int for k,v in row.items() if k.endswith(("_ceq", "_pairwise"))):
            missing.append(f"{ds}:{case['index']} incomplete judgment")
            continue
        rows.append(row)
    out = {"evaluated":len(rows),"requested":len(session["cases"]),"missing":missing,"by_dataset":{}}
    print(f"Matched {len(rows)}/{len(session['cases'])} human-rated cases across all 3 evaluators")
    if missing:
        print("INCOMPLETE:\n  " + "\n  ".join(missing))
    for label,subset in (("overall",rows),) + tuple((ds,[r for r in rows if r["dataset"]==ds]) for ds in DATASETS):
        if not subset:
            continue
        stats={"n":len(subset),"ceq_means":{},"comparisons":{}}
        for name in ("human","gemma","ministral"):
            base = mean(r[f"{name}_baseline_ceq"] for r in subset)
            aug = mean(r[f"{name}_augmented_ceq"] for r in subset)
            stats["ceq_means"][name] = {"baseline":round(base,3),"augmented":round(aug,3),"delta":round(aug-base,3)}
        for pair in (("human","gemma"),("human","ministral"),("gemma","ministral")):
            stats["comparisons"]["-".join(pair)] = metric_group(subset,*pair)
        out["by_dataset"][label] = stats
        print(f"\n{label.upper()} (n={len(subset)})")
        for name,v in stats["ceq_means"].items():
            print(f"  {name:5s} CEQ: {v['baseline']:.3f} / {v['augmented']:.3f} (delta {v['delta']:+.3f})")
        for name,v in stats["comparisons"].items():
            print(f"  {name:12s}: CEQ exact {v['ceq_exact_pct']}%, CEQ kappa {v['ceq_quadratic_kappa']}; "
                  f"pair exact {v['pair_exact_pct']}%, pair kappa {v['pair_quadratic_kappa']}")
    dest=Path(args.out_dir)
    dest.mkdir(parents=True,exist_ok=True)
    if rows:
        csv_path=dest/"second_judge_comparison.csv"
        with csv_path.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
        print(f"\nSaved {csv_path}")
    summary_path=dest/"second_judge_summary.json"
    summary_path.write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(f"Saved {summary_path}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for action in ("prepare","compare"):
        s=sub.add_parser(action)
        s.add_argument("--session",default="results/manual_eval_30.json")
        s.add_argument("--results-dir",default="results")
        s.add_argument("--out-dir",default="results")
    args=p.parse_args()
    try:
        (prepare if args.command=="prepare" else compare)(args)
    except (OSError,ValueError,KeyError,AssertionError) as exc:
        p.error(str(exc))

if __name__=="__main__":
    main()
