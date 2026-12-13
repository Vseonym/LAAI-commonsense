import json
import argparse
from pathlib import Path
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--index", type=int, default=0)
args = parser.parse_args()

# Find A-OKVQA validation annotations
dataset_path = next(
    Path("data/aokvqa").rglob("aokvqa_v1p0_val.json")
)

with open(dataset_path, encoding="utf-8") as f:
    dataset = json.load(f)

sample = dataset[args.index]

# Get corresponding COCO image
image_id = int(sample["image_id"])
image_path = Path("data/coco/val2017") / f"{image_id:012d}.jpg"

print(f"\nQuestion #{args.index}:")
print(sample["question"])

print("\nAnswer choices:")
for i, choice in enumerate(sample["choices"]):
    print(f"{chr(65 + i)}. {choice}")

correct = sample["correct_choice_idx"]
print(f"\nCorrect answer: {chr(65 + correct)} - {sample['choices'][correct]}")

print("\nHuman rationales:")
for rationale in sample.get("rationales", []):
    print(f"- {rationale}")

# Open image in default Windows image viewer
Image.open(image_path).show()
