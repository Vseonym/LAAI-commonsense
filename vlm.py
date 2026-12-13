import json
from pathlib import Path

from ollama import Client

from config import MAX_CONCEPTS, MODEL_CONTEXT, MODEL_SEED, MODEL_TEMPERATURE
from conceptnet import format_facts, normalize

CONCEPT_SCHEMA = {
    "type": "object",
    "properties": {
        "concepts": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["concepts"],
    "additionalProperties": False,
}

def make_answer_schema(letters: str) -> dict:
    return {
        "type": "object",
        "properties": {
            "choice": {
                "type": "string",
                "enum": list(letters),
            },
            "explanation": {"type": "string"},
        },
        "required": ["choice", "explanation"],
        "additionalProperties": False,
    }

SYSTEM_PROMPT = (
    "You answer multiple-choice questions about an image using visual evidence "
    "and everyday commonsense. "
    "Choose exactly one option. "
    "Provide exactly one short sentence explaining the chosen answer, "
    "using no more than 25 words. "
    "Do not repeat yourself, reconsider the answer, or discuss alternative answers. "
    "If external background assertions are shown, they may be incorrect "
    "or irrelevant. Only use them when helpful and never let them override "
    "what is visible in the image. "
    "Return only JSON containing 'choice' and 'explanation'."
)


class LocalVLM:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.client = Client(host="http://127.0.0.1:11434", timeout=300)

    def _image_json(self, image_path: Path, prompt: str, system: str, schema: dict) -> dict:
        """Send image + text to the same local Ollama VLM, expect JSON back."""
        if not image_path.is_file():
            raise FileNotFoundError(f"Image is missing: {image_path}")
        response = self.client.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt, "images": [str(image_path.resolve())]},
            ],
            format=schema,
            options={
                "temperature": MODEL_TEMPERATURE,
                "seed": MODEL_SEED,
                "num_ctx": MODEL_CONTEXT,
                "num_predict": 512,
                "repeat_penalty": 1.2,
                "repeat_last_n": 256,
            },
            keep_alive="5m",
        )
        raw = response.message.content or ""
        try:
            result = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"VLM returned invalid JSON.\n"
                f"Reason: {error}\n"
                f"Done reason: {response.done_reason}\n"
                f"Generated tokens: {response.eval_count}\n"
                f"Response length: {len(raw)} characters\n"
                f"Response ending: {raw[-500:]!r}"
            ) from error
        if not isinstance(result, dict):
            raise ValueError(f"Expected a JSON object; got {type(result).__name__}")
        return result

    
    def extract_concepts(self, image_path: Path, question: str) -> list[str]:
        """Extract 10 relevant single-word concepts from the image and question."""

        prompt = (
            f"Question about the attached image: {question}\n\n"
            "Analyze the image and question together. "
            f"Extract exactly {MAX_CONCEPTS} distinct single-word English concepts "
            "that would be most useful for answering the question. "

            "Consider the likely answer and identify related objects, "
            "actions, properties, materials, and commonsense concepts. "

            "Prioritize concepts directly related to the question and its "
            "possible answer rather than unrelated visible objects. "

            "Each concept must be exactly one word. "
            "Prefer singular nouns and base forms of verbs. "

            'Return only JSON: {"concepts": ["word1", "word2"]}.'
        )

        result = self._image_json(
            image_path,
            prompt,
            "Extract relevant single-word concepts for knowledge retrieval. "
            "Return JSON only.",
            CONCEPT_SCHEMA,
        )

        items = result.get("concepts")

        if not isinstance(items, list):
            raise ValueError(f"Invalid concept response: {result}")

        concepts = []

        for item in items:
            if not isinstance(item, str):
                continue

            term = normalize(item)

            # Only accept single English words
            if not term.isalpha():
                continue

            # Remove duplicates
            if term not in concepts:
                concepts.append(term)

        return concepts[:MAX_CONCEPTS]


    def answer(
        self,
        image_path: Path,
        question: str,
        choices: list[str],
        facts: list[dict] | None = None,
    ) -> dict:
        """Answer questions with a variable number of answer choices."""

        if not 2 <= len(choices) <= 26:
            raise ValueError("Expected between 2 and 26 answer choices.")

        # Generate labels dynamically
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(choices)]

        options = "\n".join(
            f"{letter}. {option}"
            for letter, option in zip(letters, choices)
        )

        background = (
            format_facts(facts)
            if facts is not None
            else "No external background information."
        )

        prompt = (
            f"Question: {question}\n\n"
            f"Choose from:\n{options}\n\n"
            f"External background information:\n{background}\n\n"
            "Answer using the image and commonsense. "
            f"Choose exactly one option from: {', '.join(letters)}. "
            "Write the final answer directly. "
            "Do not include internal reasoning, revisions, or repeated statements. "
            "Keep the explanation to one short sentence. "
            "Return only JSON with 'choice' and 'explanation'."
        )

        # Schema matches the number of available choices
        schema = make_answer_schema(letters)

        result = self._image_json(
            image_path,
            prompt,
            SYSTEM_PROMPT,
            schema,
        )

        choice = str(result.get("choice", "")).strip().upper()
        explanation = result.get("explanation", "")

        if choice not in letters or not isinstance(explanation, str):
            raise ValueError(f"Unexpected VLM answer format: {result}")

        return {
            "choice": choice,
            "answer": choices[letters.index(choice)],
            "explanation": explanation.strip(),
        }
