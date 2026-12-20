"""
Golden Dataset Schema
Defines what a valid test case looks like.
Every loader, evaluator, and validator imports from here.
"""

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class Category(str, Enum):
    FACTUAL = "factual"
    REASONING = "reasoning"
    RAG_GROUNDING = "rag_grounding"
    EDGE_CASES = "edge_cases"
    HALLUCINATION_TRAPS = "hallucination_traps"
    HOTPOT_MULTIHOP = "hotpot_multihop"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class HallucinationRisk(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class EvalTier(str, Enum):
    TIER1_HEURISTIC = "tier1_heuristic"
    TIER2_LLM_JUDGE = "tier2_llm_judge"
    BOTH = "both"


class PoisonType(str, Enum):
    FLIPPED_FACT = "flipped_fact"
    ENTITY_SWAP = "entity_swap"
    NONSENSE_TOKEN = "nonsense_token"


class DatasetSplit(str, Enum):
    EVAL = "eval"
    REGRESSION = "regression"


@dataclass
class TestCase:
    # Identity
    id: str
    category: Category
    difficulty: Difficulty
    source: str
    version: str
    created_at: str
    split: DatasetSplit = DatasetSplit.EVAL

    # The test itself
    question: str = ""
    expected_answer: str = ""
    expected_keywords: list[str] = field(default_factory=list)
    acceptable_variants: list[str] = field(default_factory=list)

    # RAG fields
    context: Optional[str] = None
    supporting_facts: Optional[list[str]] = None

    # Evaluation config
    eval_tier: EvalTier = EvalTier.TIER1_HEURISTIC
    hallucination_risk: HallucinationRisk = HallucinationRisk.LOW
    min_faithfulness_score: float = 0.85
    min_relevancy_score: float = 0.75

    # Poisoning
    poisoned: bool = False
    poison_type: Optional[PoisonType] = None
    grading_note: Optional[str] = None

    # Metadata
    tags: list[str] = field(default_factory=list)
    skip_reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "category": self.category.value,
            "difficulty": self.difficulty.value,
            "source": self.source,
            "version": self.version,
            "created_at": self.created_at,
            "split": self.split.value,
            "question": self.question,
            "expected_answer": self.expected_answer,
            "expected_keywords": self.expected_keywords,
            "acceptable_variants": self.acceptable_variants,
            "context": self.context,
            "supporting_facts": self.supporting_facts,
            "eval_tier": self.eval_tier.value,
            "hallucination_risk": self.hallucination_risk.value,
            "min_faithfulness_score": self.min_faithfulness_score,
            "min_relevancy_score": self.min_relevancy_score,
            "poisoned": self.poisoned,
            "poison_type": self.poison_type.value if self.poison_type else None,
            "grading_note": self.grading_note,
            "tags": self.tags,
            "skip_reason": self.skip_reason,
        }

    @staticmethod
    def from_dict(d: dict) -> "TestCase":
        return TestCase(
            id=d["id"],
            category=Category(d["category"]),
            difficulty=Difficulty(d["difficulty"]),
            source=d["source"],
            version=d["version"],
            created_at=d["created_at"],
            split=DatasetSplit(d.get("split", "eval")),
            question=d.get("question", ""),
            expected_answer=d.get("expected_answer", ""),
            expected_keywords=d.get("expected_keywords", []),
            acceptable_variants=d.get("acceptable_variants", []),
            context=d.get("context"),
            supporting_facts=d.get("supporting_facts"),
            eval_tier=EvalTier(d.get("eval_tier", "tier1_heuristic")),
            hallucination_risk=HallucinationRisk(d.get("hallucination_risk", "low")),
            min_faithfulness_score=d.get("min_faithfulness_score", 0.85),
            min_relevancy_score=d.get("min_relevancy_score", 0.75),
            poisoned=d.get("poisoned", False),
            poison_type=PoisonType(d["poison_type"]) if d.get("poison_type") else None,
            grading_note=d.get("grading_note"),
            tags=d.get("tags", []),
            skip_reason=d.get("skip_reason"),
        )