import argparse
import gzip
import json
import sqlite3
from pathlib import Path
from urllib.parse import unquote

from config import CONCEPTNET_ARCHIVE, CONCEPTNET_DB, RELATIONS


def english_label(uri: str) -> str | None:
    """Turn '/c/en/ice_cube/n' into 'ice cube'; reject non-English nodes."""
    parts = uri.split("/")
    if len(parts) < 4 or parts[1:3] != ["c", "en"]:
        return None
    return unquote(parts[3]).replace("_", " ").strip().lower() or None


def build_database(archive: Path, destination: Path, force: bool = False) -> int:
    if not archive.is_file():
        raise FileNotFoundError(f"ConceptNet archive not found: {archive}")
    if destination.exists() and not force:
        print(f"Database already exists: {destination}")
        print("Use --force if you want to rebuild it.")
        return 0

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".building")
    if temporary.exists():
        temporary.unlink()  # Incomplete build from a previous run.

    conn = sqlite3.connect(temporary)
    inserted = scanned = 0
    batch = []
    successful = False
    try:
        # Safe here because we always build a throwaway temporary DB first.
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA cache_size=-64000")
        conn.execute(
            "CREATE TABLE facts ("
            "start TEXT NOT NULL, relation TEXT NOT NULL, "
            "end TEXT NOT NULL, weight REAL NOT NULL)"
        )

        # The official 5.7 assertions download contains TAB-separated rows:
        # assertion_uri, relation_uri, start_uri, end_uri, metadata_json
        with gzip.open(archive, "rt", encoding="utf-8", errors="replace") as file:
            for line in file:
                scanned += 1
                columns = line.rstrip("\n").split("\t", 4)
                if len(columns) != 5:
                    continue

                _, relation_uri, start_uri, end_uri, metadata = columns
                relation = relation_uri.removeprefix("/r/")
                if relation not in RELATIONS:
                    continue
                start = english_label(start_uri)
                end = english_label(end_uri)
                if not start or not end or start == end:
                    continue

                try:
                    weight = float(json.loads(metadata).get("weight", 1.0))
                except (ValueError, TypeError, json.JSONDecodeError):
                    continue
                if weight <= 0:
                    continue

                batch.append((start, relation, end, weight))
                if len(batch) >= 10_000:
                    conn.executemany("INSERT INTO facts VALUES (?, ?, ?, ?)", batch)
                    inserted += len(batch)
                    conn.commit()
                    batch.clear()

                if scanned % 1_000_000 == 0:
                    print(f"Processed {scanned:,} lines; kept {inserted:,} facts...", flush=True)

        if batch:
            conn.executemany("INSERT INTO facts VALUES (?, ?, ?, ?)", batch)
            inserted += len(batch)
        conn.commit()

        print("Building search indexes...", flush=True)
        conn.execute("CREATE INDEX idx_fact_start ON facts(start, weight DESC)")
        conn.execute("CREATE INDEX idx_fact_end ON facts(end, weight DESC)")
        conn.commit()
        print(f"Done. Read {scanned:,} assertions; stored {inserted:,} English facts.")
        successful = True
    finally:
        conn.close()
        if not successful and temporary.exists():
            temporary.unlink()

    temporary.replace(destination)
    print(f"Database saved: {destination}")
    return inserted


def main():
    parser = argparse.ArgumentParser(description="Prepare local ConceptNet SQLite database")
    parser.add_argument("--force", action="store_true", help="Rebuild an existing database")
    args = parser.parse_args()
    build_database(CONCEPTNET_ARCHIVE, CONCEPTNET_DB, args.force)


if __name__ == "__main__":
    main()
