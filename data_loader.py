import json
from dataclasses import dataclass
from pathlib import Path

from config import AOKVQA_DIR, COCO_IMAGES_DIR


@dataclass
class Example:
    index: int
    question_id: str
    image_id: int
    image_path: Path
    question: str
    choices: list[str]
    correct_choice_idx: int

    @property
    def correct_letter(self) -> str:
        return "ABCD"[self.correct_choice_idx]

    @property
    def correct_answer(self) -> str:
        return self.choices[self.correct_choice_idx]


def load_validation() -> list[Example]:
    """Load annotations; never include the gold answer in the VLM prompt."""
    candidates = sorted(AOKVQA_DIR.rglob("aokvqa_v1p0_val.json"))
    if not candidates:
        raise FileNotFoundError(
            f"Cannot find aokvqa_v1p0_val.json inside {AOKVQA_DIR}\n"
            "Extract the A-OKVQA archive into data/aokvqa first."
        )

    with candidates[0].open(encoding="utf-8") as file:
        records = json.load(file)

    examples = []
    for index, item in enumerate(records):
        image_id = int(item["image_id"])
        choices = item["choices"]
        if len(choices) != 4:
            raise ValueError(f"Question {index} has {len(choices)} choices, expected 4")
        examples.append(
            Example(
                index=index,
                question_id=str(item["question_id"]),
                image_id=image_id,
                image_path=COCO_IMAGES_DIR / f"{image_id:012d}.jpg",
                question=item["question"],
                choices=choices,
                correct_choice_idx=int(item["correct_choice_idx"]),
            )
        )
    return examples
