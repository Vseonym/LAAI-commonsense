import argparse
import json
import time
from pathlib import Path

from config import (CONCEPTNET_DB, EMBEDDING_MODEL_NAME, FACTS_PER_QUESTION,
                    MODEL_NAME, RESULTS_DIR)
from conceptnet import fetch_facts, rank_sbert, retrieve_candidates
from vlm_reranker import diverse_shortlist, rerank_with_vlm
from data_loader import Example, load_validation
from vlm import LocalVLM
from mme_loader import load_mme_examples

def read_latest_results(path: Path) -> dict[str, dict]:
    """When an interrupted question is retried, use its *latest* saved record."""
    latest = {}
    if not path.exists():
        return latest
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    latest[row["question_id"]] = row
                except (ValueError, KeyError) as error:
                    raise ValueError(f"Invalid JSONL at {path}, line {number}: {error}") from error
    return latest


def is_complete(record: dict, mode: str) -> bool:
    """Do not skip a question if a previous run failed halfway through."""
    baseline_done = record.get("baseline") is not None
    augmented_done = record.get("augmented") is not None
    if mode == "baseline":
        return baseline_done
    if mode == "augmented":
        return augmented_done
    return baseline_done and augmented_done


def run_one(example: Example, vlm: LocalVLM, mode: str, top_k: int,
            old: dict | None = None, ranker: str = "heuristic",
            embedding_model=None, embedding_model_name: str | None = None) -> dict:
    """Gold answer is only saved for inspection; it is NEVER passed to the VLM."""
    result = {
        "index": example.index,
        "question_id": example.question_id,
        "image_id": example.image_id,
        "image_path": str(example.image_path),
        "question": example.question,
        "choices": example.choices,
        "correct_letter": example.correct_letter,
        "correct_answer": example.correct_answer,
        "model": vlm.model_name,
        "top_k": top_k,
        "ranker": ranker,
        "embedding_model": embedding_model_name if ranker in ("sbert", "vlm") else None,
        "baseline": None,
        "concepts": [],
        "retrieved_facts": [],
        "shortlist_count": None,
        "augmented": None,
        "errors": {},
        "seconds": {},
    }
    # Preserve successful partial work when retrying failed samples.
    if old:
        for key in ("baseline", "concepts", "retrieved_facts", "augmented"):
            result[key] = old.get(key, result[key])

    if not example.image_path.is_file():
        result["errors"]["image"] = f"Missing: {example.image_path}"
        return result

    if mode in ("both", "baseline") and result["baseline"] is None:
        started = time.perf_counter()
        try:
            result["baseline"] = vlm.answer(example.image_path, example.question, example.choices)
        except Exception as error:
            result["errors"]["baseline"] = str(error)
        result["seconds"]["baseline"] = round(time.perf_counter() - started, 2)

    if mode in ("both", "augmented") and result["augmented"] is None:
        try:
            if not result["concepts"]:
                started = time.perf_counter()
                result["concepts"] = vlm.extract_concepts(example.image_path, example.question)
                result["seconds"]["concept_extraction"] = round(time.perf_counter() - started, 2)

            started = time.perf_counter()
            if ranker == "vlm":
                # Existing SQL lookup + SBERT similarity *shortlist*.
                candidates = retrieve_candidates(CONCEPTNET_DB, result["concepts"])
                ranked = rank_sbert(candidates, example.question,
                                    result["concepts"], embedding_model) if candidates else []
                shortlist = diverse_shortlist(ranked, result["concepts"])
                result["shortlist_count"] = len(shortlist)
                result["seconds"]["retrieval"] = round(time.perf_counter() - started, 2)

                # Same Qwen3-VL model now selects the most useful facts.
                started = time.perf_counter()
                result["retrieved_facts"] = rerank_with_vlm(
                    vlm, example.image_path, example.question,
                    example.choices, shortlist, top_k,
                )
                result["seconds"]["vlm_fact_selection"] = round(
                    time.perf_counter() - started, 2)
            else:
                result["retrieved_facts"] = fetch_facts(
                    CONCEPTNET_DB, result["concepts"], example.question, top_k,
                    ranker=ranker, embedding_model=embedding_model,
                )
                result["seconds"]["retrieval"] = round(time.perf_counter() - started, 2)

            started = time.perf_counter()
            result["augmented"] = vlm.answer(
                example.image_path, example.question, example.choices,
                facts=result["retrieved_facts"],
            )
            result["seconds"]["augmented_answer"] = round(time.perf_counter() - started, 2)
        except Exception as error:
            result["errors"]["augmented"] = str(error)
    return result


def main():
    parser = argparse.ArgumentParser(description="Run local commonsense VQA experiment")
    parser.add_argument("--limit", type=int, default=3, help="Number of questions (default: 3)")
    parser.add_argument("--start", type=int, default=0, help="Dataset index to start at (default: 0)")
    parser.add_argument("--mode", choices=["both", "baseline", "augmented"], default="both")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--top-k", type=int, default=FACTS_PER_QUESTION,
                        help="Maximum facts fed to the enhanced VLM")
    parser.add_argument("--ranker", choices=["sbert", "heuristic", "vlm"], default="sbert",
                        help="Fact-ranking method: sbert, heuristic, or vlm (default: sbert)")
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL_NAME,
                        help="Sentence Transformers model for the sbert ranker")
    parser.add_argument("--output", type=Path, default=None,
                        help="Results path; defaults to results/experiment_<ranker>.jsonl")
    parser.add_argument("--resume", action="store_true", help="Continue an existing output file")

    parser.add_argument("--dataset", choices=["aokvqa", "mme"], default="aokvqa", help="Dataset used for evaluation.")
    args = parser.parse_args()

    if args.limit <= 0 or args.start < 0 or args.top_k < 0:
        parser.error("--limit must be positive; --start and --top-k cannot be negative")
    if args.mode != "baseline" and not CONCEPTNET_DB.is_file():
        parser.error(f"No ConceptNet DB at {CONCEPTNET_DB}. Run prepare_conceptnet.py first.")

    if args.dataset == "mme":
        examples = load_mme_examples(
            "data/mme/MME_Benchmark_release_version"
        )
    else:
        examples = load_validation()

    batch = examples[args.start: args.start + args.limit]
    if not batch:
        parser.error(f"No questions in dataset indices {args.start}..{args.start + args.limit - 1}")

    # Keep SBERT and heuristic experiments in separate files by default.
    output = (args.output or RESULTS_DIR / f"experiment_{args.ranker}.jsonl").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.resume:
        parser.error(f"Output already exists: {output}. Use --resume or choose --output.")
    previous = read_latest_results(output) if args.resume else {}
    for saved in previous.values():
        # Changing the model or the retrieval budget mid-experiment makes a
        # comparison confusing. Use a separate --output instead.
        saved_ranker = saved.get("ranker", "heuristic")  # legacy records
        expected_embedding = args.embedding_model if args.ranker in ("sbert", "vlm") else None
        if (saved.get("model") != args.model
                or saved.get("top_k") != args.top_k
                or saved_ranker != args.ranker
                or (args.ranker == "sbert"
                    and saved.get("embedding_model") != expected_embedding)):
            parser.error("Existing results use different model/top-k/ranker settings. "
                         "Choose another --output file.")

    embedding_model = None
    if args.ranker in ("sbert", "vlm") and args.mode != "baseline" and args.top_k > 0:
        # Load once. CPU works on Windows with AMD GPU; Ollama uses the GPU.
        from sentence_transformers import SentenceTransformer
        print(f"Loading SBERT on CPU: {args.embedding_model}", flush=True)
        embedding_model = SentenceTransformer(args.embedding_model, device="cpu")

    vlm = LocalVLM(args.model)
    print(f"Dataset questions: {len(examples)} | Selected: {len(batch)} | Model: {args.model}")
    print(f"Mode: {args.mode} | Fact budget: {args.top_k} | Ranker: {args.ranker}")
    print(f"Output: {output}")

    with output.open("a", encoding="utf-8") as file:
        for example in batch:
            old = previous.get(example.question_id)
            if old and is_complete(old, args.mode):
                print(f"[{example.index}] already complete — skipping")
                continue

            print(f"\n[{example.index}] {example.question}", flush=True)
            record = run_one(example, vlm, args.mode, args.top_k, old,
                             ranker=args.ranker, embedding_model=embedding_model,
                             embedding_model_name=args.embedding_model)
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()  # Preserve completed questions even if the next one fails.
            previous[example.question_id] = record

            if record["baseline"]:
                print(f"  Baseline:   {record['baseline']['choice']} - {record['baseline']['answer']}")
            if args.mode != "baseline":
                print(f"  Concepts:   {', '.join(record['concepts']) or '(none)'}")
                print(f"  Facts:      {len(record['retrieved_facts'])}")
            if record["augmented"]:
                print(f"  Augmented:  {record['augmented']['choice']} - {record['augmented']['answer']}")
            print(f"  Reference:  {record['correct_letter']} - {record['correct_answer']}")
            if record["errors"]:
                print(f"  ERRORS:     {record['errors']}")

    print(f"\nFinished. Inspect saved output: python view_results.py --file \"{output}\"")


if __name__ == "__main__":
    main()
