"""
SQuAD Loader — pulls real data from the official SQuAD 1.1 dev set
hosted on GitHub. Applies filtering pipeline before converting to schema.
"""

import hashlib
import httpx
from src.dataset.schema import (
    TestCase, Category, Difficulty, EvalTier,
    HallucinationRisk, DatasetSplit,
)

SQUAD_DEV_URL = (
    "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/"
    "master/dataset/dev-v1.1.json"
)

FRAGMENTATION_SIGNALS = [
    "mentioned above", "as stated", "the following",
    "previously", "noted earlier", "said above",
    "the passage above", "according to the above",
]


def is_self_contained(context: str) -> bool:
    context_lower = context.lower()
    return not any(sig in context_lower for sig in FRAGMENTATION_SIGNALS)


def is_answerable_from_context(answer: str, context: str) -> bool:
    return answer.lower() in context.lower()


def assign_difficulty(question: str, answer: str) -> Difficulty:
    q_lower = question.lower()
    if any(w in q_lower for w in ["why", "how", "explain", "compare"]):
        return Difficulty.HARD
    if len(answer.split()) <= 3:
        return Difficulty.EASY
    return Difficulty.MEDIUM


def stable_id(source: str, category: str, question: str) -> str:
    content = f"{source}:{category}:{question}"
    h = hashlib.md5(content.encode()).hexdigest()[:6]
    return f"{category[:3]}_{source[:3]}_{h}"


def load_squad(max_cases: int = 35) -> list[TestCase]:
    print("Fetching SQuAD 1.1 dev set from GitHub...")
    resp = httpx.get(SQUAD_DEV_URL, timeout=20.0)
    resp.raise_for_status()
    raw = resp.json()

    cases: list[TestCase] = []
    seen_questions: set[str] = set()
    skipped = {
        "fragmented": 0,
        "not_in_context": 0,
        "duplicate": 0,
        "no_answer": 0,
    }

    for article in raw["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]

            for qa in paragraph["qas"]:
                if len(cases) >= max_cases:
                    _print_summary(len(cases), skipped)
                    return cases

                question = qa["question"]
                answers = qa.get("answers", [])

                if not answers:
                    skipped["no_answer"] += 1
                    continue

                answer = answers[0]["text"]

                if not is_self_contained(context):
                    skipped["fragmented"] += 1
                    continue

                if not is_answerable_from_context(answer, context):
                    skipped["not_in_context"] += 1
                    continue

                q_key = question.lower().strip()
                if q_key in seen_questions:
                    skipped["duplicate"] += 1
                    continue
                seen_questions.add(q_key)

                # Rewrite extractive answer into keyword set
                keywords = list(set(
                    w.strip(".,") for w in answer.split()
                    if len(w.strip(".,")) > 2
                ))[:5]
                if not keywords:
                    keywords = [answer]

                acceptable_variants = [answer]
                for alt in answers[1:]:
                    alt_text = alt["text"]
                    if alt_text not in acceptable_variants:
                        acceptable_variants.append(alt_text)

                difficulty = assign_difficulty(question, answer)
                tc_id = stable_id("squad", "rag_grounding", question)

                cases.append(TestCase(
                    id=tc_id,
                    category=Category.RAG_GROUNDING,
                    difficulty=difficulty,
                    source="squad_v1.1_dev",
                    version="1.0.0",
                    created_at="2025-01-01",
                    split=DatasetSplit.EVAL,
                    question=question,
                    expected_answer=answer,
                    expected_keywords=keywords,
                    acceptable_variants=acceptable_variants,
                    context=context,
                    eval_tier=EvalTier.TIER1_HEURISTIC,
                    hallucination_risk=HallucinationRisk.MEDIUM,
                    min_faithfulness_score=0.60,
                    tags=["squad", "rag", "real_benchmark"],
                ))

    _print_summary(len(cases), skipped)
    return cases


def _print_summary(loaded: int, skipped: dict):
    print(f"  SQuAD: {loaded} loaded | skipped: {skipped}")
    