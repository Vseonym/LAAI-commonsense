from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
AOKVQA_DIR = DATA_DIR / "aokvqa"
COCO_IMAGES_DIR = DATA_DIR / "coco" / "val2017"
CONCEPTNET_ARCHIVE = DATA_DIR / "conceptnet" / "conceptnet-assertions-5.7.0.csv.gz"
CONCEPTNET_DB = DATA_DIR / "conceptnet" / "conceptnet_en.sqlite"
RESULTS_DIR = ROOT / "results"

# The same model is used for the baseline, concept extraction, and final answer.
MODEL_NAME = "qwen3-vl:8b-instruct"

# Leave some GPU memory for image processing on your 16 GB RX 9070 XT.
MODEL_CONTEXT = 8192
MODEL_TEMPERATURE = 0
MODEL_SEED = 42

# Start small. We only return the strongest few matches, not hundreds of edges.
MAX_CONCEPTS = 10
FACTS_PER_QUESTION = 8
FACTS_PER_TERM = 80

# Semantic ranker (Ziaeefard & Lecue, COLING 2020, Section 4.1):
# Used on CPU so the RX 9070 XT stays available for Ollama.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Selected ConceptNet relation types. Edit here to experiment with retrieval.
# These are *assertions*, not guaranteed-to-be-true formal logic rules.
RELATIONS = (
    "IsA",
    "UsedFor",
    "CapableOf",
    "NotCapableOf",
    "HasProperty",
    "AtLocation",
    "Causes",
    "HasPrerequisite",
    "MadeOf",
    "PartOf",
    "HasA",
    "ReceivesAction",
    "Desires",
    "NotDesires",
    "MotivatedByGoal",
    "HasSubevent",
)
