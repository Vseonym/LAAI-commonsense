import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import FACTS_PER_TERM

RELATION_BONUS = {
    "Causes": 1.0,
    "UsedFor": 0.9,
    "CapableOf": 0.8,
    "NotCapableOf": 0.8,
    "HasProperty": 0.8,
    "MadeOf": 0.6,
    "HasPrerequisite": 0.6,
    "AtLocation": 0.5,
    "IsA": 0.3,
}

# Turn graph triples into short phrases suitable for sentence embeddings.
# Keep the original triples in the result/prompt; phrases are used for ranking.
RELATION_PHRASES = {
    "IsA": "is a",
    "UsedFor": "is used for",
    "CapableOf": "can",
    "NotCapableOf": "cannot",
    "HasProperty": "has the property",
    "AtLocation": "is located at",
    "Causes": "causes",
    "HasPrerequisite": "requires",
    "MadeOf": "is made of",
    "PartOf": "is part of",
    "HasA": "has",
    "ReceivesAction": "can receive the action",
    "Desires": "desires",
    "NotDesires": "does not desire",
    "MotivatedByGoal": "is motivated by the goal",
    "HasSubevent": "has subevent",
}


def normalize(text: str) -> str:
    """Normalize a VLM concept to a possible ConceptNet label."""
    return " ".join(str(text).lower().replace("_", " ").replace("-", " ").split())


def lookup_forms(concept: str) -> list[str]:
    """Try the exact term and a basic singular form (not full lemmatization)."""
    concept = normalize(concept)
    forms = [concept]
    words = concept.split()
    if not words:
        return []
    last = words[-1]
    other = None
    if len(last) > 4 and last.endswith("ies"):
        other = last[:-3] + "y"
    elif len(last) > 3 and last.endswith("s") and not last.endswith(("ss", "us", "is")):
        other = last[:-1]
    if other:
        forms.append(" ".join([*words[:-1], other]))
    return list(dict.fromkeys(forms))


def fact_to_sentence(fact: dict) -> str:
    """Convert (start, relation, end) into a short phrase for SBERT."""
    relation = RELATION_PHRASES.get(fact["relation"], fact["relation"])
    return f"{fact['start']} {relation} {fact['end']}"


def retrieve_candidates(db_path: Path, concepts: list[str]) -> list[dict]:
    """Exact indexed SQLite lookup at both ends; deduplicate fact triples."""
    if not db_path.is_file():
        raise FileNotFoundError(
            f"Missing ConceptNet DB: {db_path}. Run prepare_conceptnet.py first."
        )

    unique: dict[tuple[str, str, str], dict] = {}
    with sqlite3.connect(db_path) as conn:
        for original in dict.fromkeys(normalize(c) for c in concepts if normalize(c)):
            for form in lookup_forms(original):
                # 'side' is from this hard-coded tuple, never user-supplied SQL.
                for side in ("start", "end"):
                    rows = conn.execute(
                        f"SELECT start, relation, end, weight FROM facts "
                        f"WHERE {side} = ? ORDER BY weight DESC LIMIT ?",
                        (form, FACTS_PER_TERM),
                    ).fetchall()
                    for start, relation, end, weight in rows:
                        key = (start, relation, end)
                        if key not in unique:
                            unique[key] = {
                                "start": start,
                                "relation": relation,
                                "end": end,
                                "weight": float(weight),
                                "matched_concepts": [],
                            }
                        fact = unique[key]
                        fact["weight"] = max(fact["weight"], float(weight))
                        if original not in fact["matched_concepts"]:
                            fact["matched_concepts"].append(original)

    return list(unique.values())


def rank_sbert(facts: list[dict], question: str, concepts: list[str],
               embedding_model) -> list[dict]:
    """Compute cosine similarities and order by descending semantic similarity.

    SentenceTransformer.encode(normalize_embeddings=True) creates unit vectors,
    so their dot product is cosine similarity. The model is loaded once by
    run_experiment.py and passed here; do NOT reload it for each question.
    """
    if not facts:
        return []
    if embedding_model is None:
        raise ValueError("SBERT requires an embedding model; pass embedding_model.")

    # Paper §4.1: question text concatenated with visual object/concept labels.
    labels = " ".join(dict.fromkeys(normalize(c) for c in concepts if normalize(c)))
    query = f"{question.strip()} {labels}".strip()
    sentences = [fact_to_sentence(f) for f in facts]

    # First row is query; remaining rows are candidates.
    vectors = embedding_model.encode(
        [query, *sentences],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=32,
    )
    vectors = np.asarray(vectors)
    similarities = vectors[1:] @ vectors[0]

    for fact, similarity in zip(facts, similarities):
        fact["score"] = round(float(similarity), 6)

    # Weight is used only to break rare similarity ties.
    return sorted(facts, key=lambda f: (-f["score"], -f["weight"]))


def rank_heuristic(facts: list[dict], question: str, top_k: int) -> list[dict]:
    """Keep the original, manually-designed scoring and diversity selection."""
    question_tokens = set(re.findall(r"[a-z]{3,}", question.lower()))
    for fact in facts:
        fact_tokens = set(re.findall(
            r"[a-z]{3,}", f"{fact['start']} {fact['end']}"
        ))
        overlap = len(question_tokens & fact_tokens)
        fact["score"] = round(
            min(fact["weight"], 10) * 0.2
            + RELATION_BONUS.get(fact["relation"], 0)
            + min(overlap, 3) * 0.4
            + (len(fact["matched_concepts"]) - 1) * 0.7,
            3,
        )

    ranked = sorted(facts, key=lambda f: (-f["score"], -f["weight"]))
    selected = []
    selected_keys = set()
    per_concept = defaultdict(int)

    for fact in ranked:
        if len(selected) >= top_k:
            break
        if all(per_concept[c] >= 2 for c in fact["matched_concepts"]):
            continue
        selected.append(fact)
        selected_keys.add((fact["start"], fact["relation"], fact["end"]))
        for concept in fact["matched_concepts"]:
            per_concept[concept] += 1

    for fact in ranked:
        if len(selected) >= top_k:
            break
        key = (fact["start"], fact["relation"], fact["end"])
        if key not in selected_keys:
            selected.append(fact)
            selected_keys.add(key)
    return selected


def fetch_facts(db_path: Path, concepts: list[str], question: str,
                top_k: int = 8, ranker: str = "heuristic", embedding_model=None) -> list[dict]:
    """Find up to top_k facts, with a selected ranking method.

    ranker='sbert': cosine similarity, pure top-k (as in the paper's ranking step).
    ranker='heuristic': original hand-written scoring + diversity selection.
    """
    if top_k <= 0:
        return []
    if ranker not in ("heuristic", "sbert"):
        raise ValueError(f"Unknown ranker: {ranker}")

    candidates = retrieve_candidates(db_path, concepts)
    if ranker == "sbert":
        return rank_sbert(candidates, question, concepts, embedding_model)[:top_k]
    return rank_heuristic(candidates, question, top_k)


def format_facts(facts: list[dict]) -> str:
    """Facts for VLM prompting: unchanged from the original implementation."""
    if not facts:
        return "No relevant ConceptNet assertions were retrieved."
    return "\n".join(
        f"- {f['start']} --{f['relation']}--> {f['end']}" for f in facts
    )
