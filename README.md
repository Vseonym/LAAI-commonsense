# ConceptNet-Augmented Visual Question Answering

This repository contains the code for a research project investigating whether external commonsense knowledge from **ConceptNet** improves the answer accuracy and explanation quality of a vision-language model (VLM).

## Approach

We compare two approaches using **Qwen3-VL-8B-Instruct**:

- **Baseline:** The model answers a question using the image and answer choices.
- **Knowledge-augmented:** The model extracts concepts from the image and question, retrieves facts from ConceptNet, ranks them with Sentence-BERT, and selects relevant facts before answering.

Neither approach requires fine-tuning.

## Evaluation

We evaluate both approaches on:

- **MME Commonsense:** 140 questions
- **A-OKVQA:** 1,145 questions

Explanation quality is evaluated using **Gemma 3 12B**, with an additional small-scale comparison against human ratings and **Ministral 3 8B**.

## Running the experiment

With the datasets, ConceptNet database, dependencies, and Ollama models already set up, run from the project folder.

**A-OKVQA:**

```powershell
python run_experiment.py --dataset aokvqa --limit 1145 --ranker vlm --output results/aokvqa_reproduced.jsonl
python evaluate_explanations.py --file results/aokvqa_reproduced.jsonl --output results/aokvqa_reproduced_judged.jsonl
```

**MME Commonsense:**

```powershell
python run_experiment.py --dataset mme --limit 140 --ranker vlm --output results/mme_reproduced.jsonl
python evaluate_explanations.py --file results/mme_reproduced.jsonl --output results/mme_reproduced_judged.jsonl
```

Both commands evaluate the generated explanations using Gemma 3. Use `--resume` to continue an interrupted run.

### Dataset requirements

- **A-OKVQA:** Requires the validation annotations (`aokvqa_v1p0_val.json`) and COCO `val2017` images. These are loaded using `data_loader.py`.
- **MME Commonsense:** Requires the extracted MME benchmark under `data/mme/`. Questions are automatically loaded using `mme_loader.py` when `--dataset mme` is specified.

Both datasets must be downloaded separately.

## Results

| Dataset | Baseline accuracy | Augmented accuracy |
|---|---:|---:|
| MME Commonsense | 82.14% | 82.86% |
| A-OKVQA | 89.00% | 88.38% |

The accuracy differences were not statistically significant, and knowledge augmentation did not consistently improve explanation quality.

## Technologies

Python, Ollama, Qwen3-VL, ConceptNet, Sentence-BERT, Gemma 3, and Ministral 3.

## Author

George Konditerovs - Vrije Universiteit Amsterdam