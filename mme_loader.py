from __future__ import annotations

import re
from pathlib import Path

from data_loader import Example


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_TRAILING_INSTRUCTION = re.compile(r"\s*Please answer yes or no\.?\s*$", re.IGNORECASE)


def load_mme_examples(
    root: str | Path = "data/mme/MME_Benchmark_release_version",
    category: str = "commonsense_reasoning",
) -> list[Example]:
    """Return A-OKVQA-compatible Example objects for the experiment runner.

    The question_id encodes the MME paired-image group for later ACC+ scoring.
    A and B represent Yes and No.
    """
    root = Path(root)
    if (root / "MME_Benchmark_release_version").is_dir():
        root = root / "MME_Benchmark_release_version"
    category_dir = root / category
    if not category_dir.is_dir():
        raise FileNotFoundError(
            f"MME category missing: {category_dir}\n"
            "Download and extract MME_Benchmark_release_version.zip "
            "so that this category folder exists."
        )

    images_dir = category_dir / "images"
    questions_dir = category_dir / "questions_answers_YN"
    if not images_dir.is_dir():
        images_dir = category_dir
    if not questions_dir.is_dir():
        questions_dir = category_dir

    image_by_stem: dict[str, Path] = {}
    for p in images_dir.iterdir():
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS:
            image_by_stem[p.stem.lower()] = p

    examples: list[Example] = []
    question_files = sorted(questions_dir.glob("*.txt"))
    if not question_files:
        raise FileNotFoundError(f"No question .txt files in {questions_dir}")

    for txt_path in question_files:
        img = image_by_stem.get(txt_path.stem.lower())
        if img is None:
            raise FileNotFoundError(f"No corresponding image for {txt_path}")
        group_id = f"mme:{category}/{txt_path.stem}"

        for line_num, line in enumerate(txt_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
            if not line.strip():
                continue
            fields = line.split("\t")
            if len(fields) != 2:
                raise ValueError(f"Expected question<TAB>answer in {txt_path}, line {line_num}")
            raw_question, gold_text = (field.strip() for field in fields)
            if gold_text.lower() not in {"yes", "no"}:
                raise ValueError(f"Expected Yes/No in {txt_path}, line {line_num}; got {gold_text!r}")
            gold = gold_text.capitalize()
            question = _TRAILING_INSTRUCTION.sub("", raw_question).strip()
            # Match the A-OKVQA Example interface expected by run_experiment.py.
            # Keep the paired-image key in question_id for later ACC+ scoring.
            examples.append(
                Example(
                    index=len(examples),
                    question_id=f"{group_id}#{line_num}",
                    image_id=(int(txt_path.stem) if txt_path.stem.isdecimal()
                              else txt_path.stem),
                    image_path=img.resolve(),
                    question=question,
                    choices=["Yes", "No"],
                    correct_choice_idx=0 if gold == "Yes" else 1,
                )
            )

    if not examples:
        raise ValueError(f"No MME examples were loaded from {questions_dir}")
    return examples


if __name__ == "__main__":
    items = load_mme_examples()
    print(f"Loaded {len(items)} MME commonsense questions")
    print("First example:", items[0])
