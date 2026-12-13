import importlib.util
import sqlite3

from config import COCO_IMAGES_DIR, CONCEPTNET_ARCHIVE, CONCEPTNET_DB
from data_loader import load_validation


def main():
    print("Checking local project setup...\n")

    for package in ("ollama", "PIL", "tqdm"):
        ok = importlib.util.find_spec(package) is not None
        print(f"{'[OK]' if ok else '[MISSING]'} Python package: {package}")

    try:
        samples = load_validation()
        print(f"[OK] A-OKVQA validation questions: {len(samples)}")
        found = sum(sample.image_path.is_file() for sample in samples)
        print(f"{'[OK]' if found == len(samples) else '[MISSING]'} "
              f"Images matching questions: {found}/{len(samples)}")
    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"[MISSING] A-OKVQA: {error}")

    images = len(list(COCO_IMAGES_DIR.glob("*.jpg"))) if COCO_IMAGES_DIR.exists() else 0
    print(f"{'[OK]' if images == 5000 else '[CHECK]'} COCO validation JPEGs: {images}/5000")
    print(f"{'[OK]' if CONCEPTNET_ARCHIVE.is_file() else '[MISSING]'} ConceptNet archive: {CONCEPTNET_ARCHIVE}")

    if CONCEPTNET_DB.is_file():
        with sqlite3.connect(CONCEPTNET_DB) as conn:
            count = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        print(f"[OK] ConceptNet indexed DB: {count:,} facts")
    else:
        print("[NOT YET] ConceptNet SQLite DB. Run: python prepare_conceptnet.py")

    print("\nOllama model / GPU can be checked separately with: ollama list ; ollama ps")


if __name__ == "__main__":
    main()
