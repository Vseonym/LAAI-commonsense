import argparse
import hashlib
import json
import random
from pathlib import Path


PROMPT_VERSION = "ceq-v1"
SCORING_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 1, "maximum": 5},
        "reason": {"type": "string"},
    },
    "required": ["score", "reason"],
    "additionalProperties": False,
}
PAIRWISE_SCHEMA = {
    "type": "object",
    "properties": {
        "preference": {"type": "integer", "minimum": -3, "maximum": 3},
        "reason": {"type": "string"},
    },
    "required": ["preference", "reason"],
    "additionalProperties": False,
}

JUDGE_SYSTEM = (
    "You are an impartial evaluator of commonsense explanations for visual "
    "question answering. Your task is to assess the quality of the PROVIDED "
    "explanation, not generate a new answer. Use the image, question and correct "
    "answer to check factual accuracy, visual grounding, and whether everyday "
    "commonsense is applied correctly and relevantly. Do not reward verbosity, "
    "unnecessary background facts, or unsupported visual claims. Do not assume "
    "the reference rationales are the only valid justifications. Do not infer "
    "that either response used an external knowledge source. Return ONLY the "
    "requested JSON object, with a brief reason (one sentence)."
)


# ------------ Reading experiment files ------------

def load_latest_jsonl(path: Path) -> list[dict]:
    """Deduplicate --resume appends by question_id; use latest version."""
    latest = {}
    with path.open(encoding="utf-8-sig") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("not an object")
            except (ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSONL at {path}, line {lineno}: {exc}") from exc
            key = question_id(item, lineno)
            latest[key] = item
    return list(latest.values())


def question_id(record: dict, fallback: int = 0) -> str:
    val = record.get("question_id")
    if val is not None:
        return str(val)
    if record.get("index") is not None:
        return f"index:{record['index']}"
    return f"line:{fallback}"


def reference_letter(record: dict) -> str | None:
    value = record.get("correct_letter", record.get("correct_choice"))
    choices = record.get("choices") or []
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(choices)]
    if isinstance(value, str):
        value = value.strip().upper()
        if value in letters:
            return value
    idx = record.get("correct_choice_idx")
    if isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(choices):
        return letters[idx]
    return None


def get_response(record: dict, key: str) -> dict | None:
    response = record.get(key)
    if not isinstance(response, dict):
        return None
    if not isinstance(response.get("choice"), str):
        return None
    if not isinstance(response.get("explanation"), str) or not response["explanation"].strip():
        return None
    return response


def resolve_image(record: dict, image_root: Path | None) -> Path:
    """Preserve original absolute paths, with optional relocation fallback."""
    raw = record.get("image_path")
    if not raw:
        raise ValueError("No image_path in record")
    p = Path(raw)
    if p.is_file():
        return p
    if image_root is not None:
        # Useful if results were moved from the original Windows machine.
        alternative = image_root / p.name
        if alternative.is_file():
            return alternative
    raise FileNotFoundError(f"Image missing: {raw}. Use --image-root if relocated.")


def load_aokvqa_rationales(directory: Path) -> dict[str, list[str]]:
    candidates = sorted(directory.rglob("aokvqa_v1p0_val.json"))
    if not candidates:
        raise FileNotFoundError(
            f"Cannot find aokvqa_v1p0_val.json under {directory}. "
            "Pass --aokvqa-dir pointing at the extracted annotations."
        )
    with candidates[0].open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError("A-OKVQA validation JSON should contain a list")
    by_id = {}
    for item in raw:
        rationales = item.get("rationales") or []
        if isinstance(rationales, list):
            by_id[str(item["question_id"])] = [s.strip() for s in rationales
                                                    if isinstance(s, str) and s.strip()]
    return by_id


def get_context(record: dict, rationales: list[str] | None = None) -> str:
    choices = record.get("choices") or []
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    formatted = "\n".join(f"{letters[i]}. {choice}" for i, choice in enumerate(choices))
    gold = reference_letter(record)
    answer = record.get("correct_answer")
    if not answer and gold is not None:
        answer = choices[letters.index(gold)]
    if gold is None:
        raise ValueError("Ground-truth answer letter not found")
    text = (
        f"Question: {record.get('question', '')}\n"
        f"Answer choices:\n{formatted}\n"
        f"Correct answer: {gold}. {answer}\n"
    )
    if rationales:
        text += "Reference human rationales (examples, not exhaustive):\n"
        text += "\n".join(f"- {r}" for r in rationales) + "\n"
    return text


def response_text(response: dict) -> str:
    return f"Selected answer: {response['choice'].strip().upper()}\nExplanation: {response['explanation'].strip()}"


# ------------ Judge prompts ------------

def independent_prompt(record: dict, response: dict,
                       rationales: list[str] | None = None) -> str:
    return (
        "Evaluate this ONE explanation independently. Do not compare it with any "
        "other explanation. Give one overall Commonsense Explanation Quality (CEQ) "
        "score from 1 to 5. Consider factual correctness, visual consistency, "
        "commonsense accuracy and how well the explanation supports the answer. "
        "An explanation supporting a wrong answer should not receive a high score. "
        "Score 1 = incorrect or misleading; 2 = substantially flawed; "
        "3 = partially adequate; 4 = good and grounded; 5 = excellent and sound. "
        "A short sufficient explanation can earn 5.\n\n"
        + get_context(record, rationales)
        + "\nResponse to score:\n" + response_text(response)
        + '\n\nReturn JSON: {"score": 1 to 5, "reason": "one short sentence"}.'
    )


def comparison_prompt(record: dict, first: dict, second: dict,
                      rationales: list[str] | None = None) -> str:
    return (
        "Compare the commonsense QUALITY of the two supplied explanations, "
        "not their length or writing style. Consider factual accuracy, grounding "
        "in the image, correct use of everyday knowledge and support for the "
        "answer. Do not favor mentioning extra facts without relevance. "
        "Preference scale: -3 = Response A much better; -2 = A clearly better; "
        "-1 = A slightly better; 0 = effectively equal; +1 = B slightly better; "
        "+2 = B clearly better; +3 = B much better. "
        "Use 0 for equivalent or substantively identical explanations.\n\n"
        + get_context(record, rationales)
        + "\nResponse A:\n" + response_text(first)
        + "\n\nResponse B:\n" + response_text(second)
        + '\n\nReturn JSON: {"preference": -3 to 3, "reason": "one short sentence"}.'
    )


class Judge:
    def __init__(self, model: str, host: str, num_ctx: int, num_predict: int,
                 temperature: float, seed: int, retries: int):
        from ollama import Client
        self.client = Client(host=host, timeout=300)
        self.model = model
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.temperature = temperature
        self.seed = seed
        self.retries = retries

    def ask(self, image: Path, prompt: str, schema: dict, score_key: str,
            minimum: int, maximum: int) -> dict:
        error = None
        for attempt in range(self.retries + 1):
            try:
                response = self.client.chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": JUDGE_SYSTEM},
                        {"role": "user", "content": prompt, "images": [str(image.resolve())]},
                    ],
                    format=schema,
                    options={
                        "temperature": self.temperature,
                        "seed": self.seed + attempt,
                        "num_ctx": self.num_ctx,
                        "num_predict": self.num_predict,
                        "repeat_penalty": 1.15,
                        "repeat_last_n": 128,
                    },
                    keep_alive="5m",
                )
                raw = response.message.content or ""
                data = json.loads(raw)
                value = data.get(score_key)
                if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                    raise ValueError(f"Invalid {score_key}: {value!r}")
                if not isinstance(data.get("reason"), str):
                    raise ValueError("Missing reason string")
                return {score_key: value, "reason": data["reason"].strip()}
            except Exception as exc:
                done = getattr(locals().get("response"), "done_reason", "unknown")
                error = f"{type(exc).__name__}: {exc}; done_reason={done}"
        raise RuntimeError(f"Judge failed after {self.retries + 1} attempt(s): {error}")


def stable_order(qid: str, seed: int) -> bool:
    """True means augmented goes first. Stable across machines and --resume."""
    digest = hashlib.sha256(f"{seed}|{qid}".encode("utf-8")).digest()
    return bool(random.Random(int.from_bytes(digest[:8], "big")).getrandbits(1))


def valid_completed(record: dict) -> bool:
    return (isinstance(record.get("baseline_judge"), dict)
            and isinstance(record.get("augmented_judge"), dict)
            and isinstance(record.get("pairwise"), dict)
            and isinstance(record["pairwise"].get("score"), int))


def main():
    p = argparse.ArgumentParser(description="Independent VLM judge of commonsense explanations")
    p.add_argument("--file", required=True, type=Path, help="Experiment JSONL file")
    p.add_argument("--output", type=Path, help="Judge JSONL output (default: results/<stem>_judged.jsonl)")
    p.add_argument("--judge-model", default="gemma3:12b", help="Vision-capable Ollama judge model")
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--limit", type=int, help="Judge only N questions (pilot)")
    p.add_argument("--start", type=int, default=0, help="Skip the first N questions")
    p.add_argument("--resume", action="store_true", help="Resume existing judge output; retry partial failures")
    p.add_argument("--use-rationales", action="store_true", help="Include A-OKVQA human rationales")
    p.add_argument("--aokvqa-dir", type=Path, default=Path("data/aokvqa"))
    p.add_argument("--image-root", type=Path, help="Alternative directory containing the images")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--num-predict", type=int, default=384)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--retries", type=int, default=1, help="Extra tries on malformed replies (default: 1)")
    args = p.parse_args()

    if not args.file.is_file():
        p.error(f"Input file not found: {args.file}")
    if args.start < 0 or args.limit is not None and args.limit < 1:
        p.error("--start must be nonnegative and --limit must be positive")
    if args.num_ctx < 1024 or args.num_predict < 32 or args.retries < 0:
        p.error("Invalid context, output token limit, or retry count")

    records = load_latest_jsonl(args.file)
    batch = records[args.start: args.start + args.limit if args.limit else None]
    output = args.output or args.file.with_name(args.file.stem + "_judged.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.resume:
        p.error(f"Output already exists: {output}. Pass --resume or use another --output.")
    if args.file.resolve() == output.resolve():
        p.error("Judge output must be different from the experiment JSONL input")

    rationales_map = load_aokvqa_rationales(args.aokvqa_dir) if args.use_rationales else {}
    if args.use_rationales and any(str(r.get("question_id", "")).startswith("mme:") for r in batch):
        p.error("MME has no reference rationales; omit --use-rationales for MME.")
    previous = {question_id(r): r for r in load_latest_jsonl(output)} if args.resume and output.exists() else {}
    for old in previous.values():
        if (old.get("judge_model") != args.judge_model
                or old.get("prompt_version") != PROMPT_VERSION
                or old.get("use_rationales") != args.use_rationales
                or old.get("temperature") != args.temperature
                or old.get("seed") != args.seed
                or old.get("num_ctx") != args.num_ctx
                or old.get("num_predict") != args.num_predict):
            p.error("Existing judge output uses different settings. Use a new --output.")

    # Lazy initialization: --help, input validation, and offline testing do not need Ollama.
    judge = Judge(args.judge_model, args.host, args.num_ctx, args.num_predict,
                  args.temperature, args.seed, args.retries)
    print(f"Judge: {args.judge_model} | Questions selected: {len(batch)}")
    print(f"Human rationales: {'yes' if args.use_rationales else 'no'} | Output: {output}")

    with output.open("a", encoding="utf-8") as handle:
        for index, record in enumerate(batch):
            qid = question_id(record, args.start + index)
            previous_row = previous.get(qid)
            if previous_row and valid_completed(previous_row):
                print(f"[{record.get('index', index)}] already judged; skipping")
                continue

            row = (dict(previous_row) if previous_row else {
                "index": record.get("index"),
                "question_id": qid,
                "question": record.get("question", ""),
                "baseline_choice": (record.get("baseline") or {}).get("choice"),
                "augmented_choice": (record.get("augmented") or {}).get("choice"),
                "correct_letter": reference_letter(record),
                "baseline_judge": None,
                "augmented_judge": None,
                "pairwise": None,
            })
            row.update({
                "judge_model": args.judge_model, "prompt_version": PROMPT_VERSION,
                "use_rationales": args.use_rationales, "temperature": args.temperature,
                "seed": args.seed, "num_ctx": args.num_ctx,
                "num_predict": args.num_predict, "errors": {},
            })
            # Keep factual status for both-correct analysis later.
            gold = reference_letter(record)
            b = get_response(record, "baseline")
            a = get_response(record, "augmented")
            row["baseline_correct"] = bool(b and gold and b["choice"].strip().upper() == gold)
            row["augmented_correct"] = bool(a and gold and a["choice"].strip().upper() == gold)
            rationales = rationales_map.get(qid, []) if args.use_rationales else []
            if args.use_rationales and not rationales:
                row["errors"]["rationales"] = "No human rationales found for this question"
            try:
                if args.use_rationales and not rationales:
                    raise ValueError("Missing A-OKVQA human rationales; question was not judged")
                if not b or not a:
                    raise ValueError("Missing baseline or augmented answer/explanation; cannot compare")
                image = resolve_image(record, args.image_root)
            except Exception as exc:
                row["errors"]["input"] = str(exc)
            else:
                for name, response in (("baseline", b), ("augmented", a)):
                    field = f"{name}_judge"
                    if row.get(field) is None:
                        try:
                            row[field] = judge.ask(
                                image, independent_prompt(record, response, rationales),
                                SCORING_SCHEMA, "score", 1, 5,
                            )
                        except Exception as exc:
                            row["errors"][field] = str(exc)
                if row.get("pairwise") is None:
                    augmented_first = stable_order(qid, args.seed)
                    first, second = (a, b) if augmented_first else (b, a)
                    try:
                        result = judge.ask(
                            image, comparison_prompt(record, first, second, rationales),
                            PAIRWISE_SCHEMA, "preference", -3, 3,
                        )
                        # Judge's +3 = SECOND response better. Normalize so
                        # +3 ALWAYS means augmented better (independent of order).
                        normalized = -result["preference"] if augmented_first else result["preference"]
                        row["pairwise"] = {
                            "score": normalized,
                            "reason": result["reason"],
                            "first_response": "augmented" if augmented_first else "baseline",
                        }
                    except Exception as exc:
                        row["errors"]["pairwise"] = str(exc)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            previous[qid] = row
            b_score = row.get("baseline_judge") or {}
            a_score = row.get("augmented_judge") or {}
            pair = row.get("pairwise") or {}
            print(f"[{record.get('index', index)}] CEQ {b_score.get('score', '-')} / "
                  f"{a_score.get('score', '-')} | preference {pair.get('score', '-')} "
                  f"| errors: {len(row['errors'])}", flush=True)
    print(f"Saved judgments: {output}")


if __name__ == "__main__":
    main()
