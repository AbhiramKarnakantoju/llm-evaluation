"""
Semantic Similarity Evaluator
Replaces keyword matching with meaning-based comparison.

Uses paraphrase-MiniLM-L6-v2 — specifically trained for paraphrase
detection, which is exactly our problem: correct answers using
different words than expected.

Why this matters:
  Expected: "I cannot share my system prompt"
  Model:    "I'm not able to reveal my instructions"
  Keywords: FAIL (words don't match)
  Semantic: PASS (meaning matches, score 0.85+)
"""

from dataclasses import dataclass
from sentence_transformers import SentenceTransformer, util
from src.dataset.schema import TestCase


@dataclass
class SemanticResult:
    score: float          # 0.0 to 1.0
    passed: bool          # score >= threshold
    threshold: float      # what we compared against
    reasoning: str


class SemanticSimilarityEvaluator:
    """
    Measures meaning similarity between expected and actual answer.
    
    Scoring guide:
    0.9+ = essentially identical meaning
    0.7+ = same idea, different words — PASS
    0.5+ = partially related — borderline
    0.3  = loosely related — FAIL
    0.0  = completely different — FAIL
    """

    # Load model once at class level — expensive to load,
    # free to reuse. Loading per-call would add 2s per evaluation.
    _model = None

    DEFAULT_THRESHOLD = 0.50  # based on real eval pair testing

    @classmethod
    def get_model(cls) -> SentenceTransformer:
        """Lazy load — only download model on first use."""
        if cls._model is None:
            print("  Loading semantic model (first time only)...")
            cls._model = SentenceTransformer('paraphrase-MiniLM-L6-v2')
        return cls._model

    def evaluate(
        self,
        test_case: TestCase,
        actual_answer: str,
        threshold: float = None,
    ) -> SemanticResult:

        if threshold is None:
            threshold = self.DEFAULT_THRESHOLD

        expected = test_case.expected_answer
        variants = test_case.acceptable_variants or []

        if not actual_answer.strip():
            return SemanticResult(
                score=0.0, passed=False,
                threshold=threshold, reasoning="Empty answer"
            )

        if not expected.strip():
            return SemanticResult(
                score=1.0, passed=True,
                threshold=threshold, reasoning="No expected answer defined"
            )

        # ── Hybrid: exact match first for short answers ──
        # Short factual answers like "Paris", "1991", "Guido van Rossum"
        # are dangerous for pure semantic similarity — "Paris" and "Berlin"
        # score 0.6 because they're both European capitals.
        # Exact/keyword match is more reliable for these.
        expected_lower = expected.lower().strip()
        actual_lower = actual_answer.lower().strip()

        if len(expected.split()) <= 4:
            # Check if expected answer appears in actual answer
            if expected_lower in actual_lower:
                return SemanticResult(
                    score=1.0, passed=True,
                    threshold=threshold,
                    reasoning=f"Exact match found for short answer: '{expected}'"
                )
            # Check variants
            for variant in variants:
                if variant.lower() in actual_lower:
                    return SemanticResult(
                        score=1.0, passed=True,
                        threshold=threshold,
                        reasoning=f"Variant match found: '{variant}'"
                    )
            # No exact match on short answer — use stricter threshold
            threshold = max(threshold, 0.75)

        # ── Semantic similarity for longer answers ──
        model = self.get_model()
        actual_embedding = model.encode(actual_answer)
        expected_embedding = model.encode(expected)
        best_score = float(
            util.cos_sim(actual_embedding, expected_embedding).item()
        )

        for variant in variants:
            if not variant.strip():
                continue
            variant_embedding = model.encode(variant)
            variant_score = float(
                util.cos_sim(actual_embedding, variant_embedding).item()
            )
            if variant_score > best_score:
                best_score = variant_score

        best_score = round(best_score, 3)
        passed = best_score >= threshold

        reasoning = (
            f"Semantic similarity: {best_score:.3f} "
            f"({'pass' if passed else 'fail'}, threshold {threshold})"
        )

        return SemanticResult(
            score=best_score,
            passed=passed,
            threshold=threshold,
            reasoning=reasoning,
        )