from pathlib import Path

from conceptnet import normalize

SHORTLIST_SIZE = 40
FACTS_PER_CONCEPT = 2


def diverse_shortlist(ranked_facts: list[dict], concepts: list[str],
                      limit: int = SHORTLIST_SIZE,
                      per_concept: int = FACTS_PER_CONCEPT) -> list[dict]:
    """Reserve up to `per_concept` high-SBERT candidates for each keyword.

    Fill remaining slots with the highest-ranked other candidates. This helps
    avoid filling all 40 shortlist slots with facts about one dominant keyword.
    """
    selected = []
    keys = set()

    def add(fact: dict):
        key = (fact["start"], fact["relation"], fact["end"])
        if key not in keys and len(selected) < limit:
            selected.append(fact)
            keys.add(key)
            return True
        return False

    for concept in dict.fromkeys(normalize(c) for c in concepts if normalize(c)):
        added = 0
        for fact in ranked_facts:
            if len(selected) >= limit or added >= per_concept:
                break
            if concept in fact.get("matched_concepts", []) and add(fact):
                added += 1

    for fact in ranked_facts:
        if len(selected) >= limit:
            break
        add(fact)

    # Preserve SBERT ordering for candidates shown to the VLM.
    return sorted(selected, key=lambda f: (-f["score"], -f["weight"]))


def rerank_with_vlm(vlm, image_path: Path, question: str,
                    choices: list[str], candidates: list[dict],
                    top_k: int) -> list[dict]:
    """Ask the VLM to select IDs; never let it generate or modify knowledge.

    The `score` field in the returned facts remains the SBERT *shortlisting*
    score. `vlm_rank` describes the VLM's ordering, NOT a cosine similarity.
    """
    if not candidates or top_k <= 0:
        return []

    budget = min(top_k, len(candidates))
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", choices))
    candidates_text = "\n".join(
        f"[{i}] {fact['start']} --{fact['relation']}--> {fact['end']}"
        for i, fact in enumerate(candidates)
    )
    prompt = (
        f"Question: {question}\n\n"
        f"Answer choices:\n{options}\n\n"
        f"Candidate ConceptNet assertions (IDs in brackets):\n{candidates_text}\n\n"
        f"Select up to {budget} assertions that would be most useful for answering "
        "this visual question correctly. Use the image and answer choices. "
        "Prioritize facts that distinguish the choices or explain relevant "
        "actions, properties or purposes. Avoid unrelated and redundant facts. "
        "Do not assume assertions are always correct. You may select none if "
        "none help. Only choose IDs from this list; never invent knowledge. "
        'Return only JSON: {"selected_ids": [0, 2, 5]}.'
    )
    schema = {
        "type": "object",
        "properties": {
            "selected_ids": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["selected_ids"],
        "additionalProperties": False,
    }
    result = vlm._image_json(
        image_path,
        prompt,
        "Choose useful ConceptNet assertions for a visual question. "
        "Do not answer the question. Return JSON containing valid fact IDs only.",
        schema,
    )
    ids = result.get("selected_ids")
    if not isinstance(ids, list):
        raise ValueError(f"Invalid VLM fact selection: {result}")

    selected = []
    seen = set()
    for candidate_id in ids:
        if type(candidate_id) is not int or not 0 <= candidate_id < len(candidates):
            continue
        if candidate_id in seen:
            continue
        seen.add(candidate_id)
        fact = dict(candidates[candidate_id])
        fact["vlm_rank"] = len(selected) + 1
        selected.append(fact)
        if len(selected) >= budget:
            break
    return selected
