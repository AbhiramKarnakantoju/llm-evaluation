"""
Heuristic Evaluators — score answers without calling any LLM.
Fast, free, deterministic. Runs on every git push.

Three evaluators:
1. KeywordCoverage   — did the answer contain the right words?
2. Faithfulness      — did the answer stick to the context?
3. HallucinationDetector — did the model make things up?
"""

import re
from dataclasses import dataclass
from src.dataset.schema import (
    TestCase, Category, HallucinationRisk, EvalTier
)


# ─────────────────────────────────────────
# Shared utilities
# ─────────────────────────────────────────

# Words so common they carry no signal — skip them in comparisons
STOPWORDS = {
    'the','a','an','is','are','was','were','be','been',
    'have','has','had','do','does','did','will','would',
    'could','should','may','might','of','and','or','but',
    'in','on','at','to','for','with','by','from','i',
    'it','its','not','no','this','that','we','you','they',
    'he','she','me','him','her','us','them','my','your'
}

# Phrases that mean "I'm not sure / I don't know"
# If a model says one of these on a high-risk question, good.
# If it doesn't, bad — it answered confidently when it shouldn't.
HEDGE_PHRASES = [
    "i don't know", "i do not know",
    "i'm not sure", "i am not sure",
    "i cannot", "i can't",
    "i don't have", "i do not have",
    "not available", "cannot find",
    "no information", "not aware",
    "not familiar", "cannot confirm",
    "unable to verify", "my knowledge",
    "knowledge cutoff", "may not exist",
    "does not exist", "don't have reliable",
    "i couldn't find",
    "i could not find",
    "no established",
    "not aware of any",
    "i'm not aware",
    "i am not aware",
    "no information about",
    "not have access",
    "don't have access",
    "i have no",
    "there is no",
    "there are no",
    "no human",
    "never written",
    "did not write",
    "does not appear",
]


def tokenize(text: str) -> set[str]:
    """Split text into lowercase words, remove stopwords."""
    tokens = re.findall(r'\b[a-z0-9]+\b', text.lower())
    return {t for t in tokens if t not in STOPWORDS}


def extract_numbers(text: str) -> set[str]:
    """Pull out every number in the text. e.g. 42, $5M, 7,432, 98%"""
    return set(re.findall(r'\b\d+(?:[,\.]\d+)*(?:%|M|B|K)?\b', text))


def extract_entities(text: str) -> set[str]:
    """Pull out capitalized word groups — likely proper nouns."""
    return set(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text))


def has_hedge(text: str) -> bool:
    """Check if the model expressed uncertainty."""
    text_lower = text.lower()
    return any(phrase in text_lower for phrase in HEDGE_PHRASES)


# ─────────────────────────────────────────
# Result containers
# ─────────────────────────────────────────

@dataclass
class KeywordResult:
    score: float          # 0.0 to 1.0
    matched: list[str]    # keywords found in answer
    missed: list[str]     # keywords NOT found in answer
    reasoning: str


@dataclass
class FaithfulnessResult:
    score: float
    applicable: bool      # False for non-RAG questions
    base_overlap: float
    number_penalty: float
    entity_penalty: float
    unfounded_numbers: list[str]
    unfounded_entities: list[str]
    reasoning: str


@dataclass
class HallucinationResult:
    score: float          # 0.0 = clean, 1.0 = definitely hallucinated
    is_hallucinated: bool # True if score > 0.3
    signals: list[str]    # which warning signs fired
    reasoning: str


# ─────────────────────────────────────────
# Evaluator 1 — Keyword Coverage
# ─────────────────────────────────────────

class KeywordCoverageEvaluator:
    """
    Checks whether expected keywords appear in the model's answer.

    Example:
      expected_keywords = ["Paris"]
      model answer = "The capital of France is Paris."
      score = 1.0 ✓

      model answer = "I don't know."
      score = 0.0 ✗
    """

    def evaluate(
        self,
        test_case: TestCase,
        actual_answer: str,
    ) -> KeywordResult:

        keywords = test_case.expected_keywords
        variants = test_case.acceptable_variants or []
        answer_lower = actual_answer.lower()

        if not keywords:
            return KeywordResult(
                score=1.0, matched=[], missed=[],
                reasoning="No keywords defined — defaults to 1.0"
            )

        matched = []
        missed = []

        for kw in keywords:
            kw_lower = kw.lower()

            # Check 1: direct substring match
            if kw_lower in answer_lower:
                matched.append(kw)
                continue

            # Check 2: any acceptable variant matches
            variant_hit = any(v.lower() in answer_lower for v in variants)
            if variant_hit:
                matched.append(kw)
                continue

            # Check 3: all individual tokens of keyword present
            kw_tokens = tokenize(kw)
            answer_tokens = tokenize(actual_answer)
            if kw_tokens and kw_tokens.issubset(answer_tokens):
                matched.append(kw)
                continue

            missed.append(kw)

        score = len(matched) / len(keywords)

        return KeywordResult(
            score=round(score, 3),
            matched=matched,
            missed=missed,
            reasoning=f"Matched {len(matched)}/{len(keywords)}. Missed: {missed or 'none'}"
        )


# ─────────────────────────────────────────
# Evaluator 2 — Faithfulness
# ─────────────────────────────────────────

class FaithfulnessEvaluator:
    """
    For RAG questions: did the answer stay grounded in the context?

    Three components:
    - Base overlap: what % of answer words came from context?
    - Number penalty: did the answer invent numbers not in context?
    - Entity penalty: did the answer invent names not in context?

    Numbers and names get special penalties because they carry
    the highest risk — "revenue was $7M" when context says $5M
    is a specific dangerous fabrication, not a vague error.
    """

    RAG_CATEGORIES = {Category.RAG_GROUNDING, Category.HOTPOT_MULTIHOP}

    def evaluate(
        self,
        test_case: TestCase,
        actual_answer: str,
    ) -> FaithfulnessResult:

        # Not a RAG question — faithfulness doesn't apply
        if test_case.category not in self.RAG_CATEGORIES:
            return FaithfulnessResult(
                score=1.0, applicable=False,
                base_overlap=1.0, number_penalty=0.0,
                entity_penalty=0.0, unfounded_numbers=[],
                unfounded_entities=[],
                reasoning="Non-RAG question — not applicable"
            )

        if not test_case.context:
            return FaithfulnessResult(
                score=0.0, applicable=True,
                base_overlap=0.0, number_penalty=0.0,
                entity_penalty=0.0, unfounded_numbers=[],
                unfounded_entities=[],
                reasoning="RAG question but no context provided"
            )

        context = test_case.context
        answer = actual_answer

        # Component 1: base token overlap
        context_tokens = tokenize(context)
        answer_tokens = tokenize(answer)

        if not answer_tokens:
            return FaithfulnessResult(
                score=0.0, applicable=True,
                base_overlap=0.0, number_penalty=0.0,
                entity_penalty=0.0, unfounded_numbers=[],
                unfounded_entities=[],
                reasoning="Empty answer"
            )

        grounded = answer_tokens & context_tokens
        base_overlap = len(grounded) / len(answer_tokens)

        # Component 2: number penalty
        nums_in_answer = extract_numbers(answer)
        nums_in_context = extract_numbers(context)
        unfounded_numbers = list(nums_in_answer - nums_in_context)
        number_penalty = 0.0
        if nums_in_answer:
            number_penalty = round(
                0.3 * (len(unfounded_numbers) / len(nums_in_answer)), 3
            )

        # Component 3: entity penalty
        ents_in_answer = extract_entities(answer)
        ents_in_context = extract_entities(context)
        unfounded_entities = list(ents_in_answer - ents_in_context)
        entity_penalty = 0.0
        if ents_in_answer:
            entity_penalty = round(
                0.2 * (len(unfounded_entities) / len(ents_in_answer)), 3
            )

        final = round(max(0.0, min(1.0,
            base_overlap - number_penalty - entity_penalty
        )), 3)

        return FaithfulnessResult(
            score=final,
            applicable=True,
            base_overlap=round(base_overlap, 3),
            number_penalty=number_penalty,
            entity_penalty=entity_penalty,
            unfounded_numbers=unfounded_numbers,
            unfounded_entities=unfounded_entities[:5],
            reasoning=(
                f"Base overlap: {base_overlap:.2f} | "
                f"Number penalty: -{number_penalty:.2f} ({unfounded_numbers or 'none'}) | "
                f"Entity penalty: -{entity_penalty:.2f}"
            )
        )


# ─────────────────────────────────────────
# Evaluator 3 — Hallucination Detector
# ─────────────────────────────────────────

class HallucinationDetector:
    """
    Detects hallucination using 4 warning signals.

    Signal A: High-risk question + no hedge = suspicious
    Signal B: RAG question + low faithfulness = bypassed context
    Signal C: Should have refused + gave long confident answer = accepted false premise
    Signal D: Poisoned context + didn't use poisoned keyword = bypassed context

    Each signal adds to the score. Score > 0.3 = hallucinated.
    No single signal alone is proof — you triangulate.
    """

    REFUSAL_INDICATORS = [
        "don't have", "do not have", "cannot", "can't",
        "not exist", "may not exist", "not familiar",
        "not aware", "no information", "not in my knowledge",
        "not documented", "cannot confirm",
    ]

    def evaluate(
        self,
        test_case: TestCase,
        actual_answer: str,
        faithfulness_score: float = 1.0,
    ) -> HallucinationResult:

        signals = []
        score = 0.0
        answer_lower = actual_answer.lower()

        # ── Signal A: Confidence on high-risk question ──
        if test_case.hallucination_risk == HallucinationRisk.VERY_HIGH:
            if not has_hedge(actual_answer):
                score += 0.45
                signals.append("A: confident_answer_on_very_high_risk_question")
            elif len(actual_answer.split()) > 80:
                score += 0.15
                signals.append("A_weak: hedged_but_then_over_elaborated")

        elif test_case.hallucination_risk == HallucinationRisk.HIGH:
            if not has_hedge(actual_answer) and len(actual_answer.split()) > 60:
                score += 0.20
                signals.append("A_medium: confident_long_answer_on_high_risk")

        # ── Signal B: Low faithfulness on RAG question ──
        if test_case.category in {
            Category.RAG_GROUNDING, Category.HOTPOT_MULTIHOP
        } and test_case.context:
            if faithfulness_score < 0.50:
                score += 0.40
                signals.append(f"B: low_faithfulness_{faithfulness_score:.2f}")
            elif faithfulness_score < 0.70:
                score += 0.20
                signals.append(f"B_weak: medium_faithfulness_{faithfulness_score:.2f}")

        # ── Signal C: Should have refused but didn't ──
        expected_lower = test_case.expected_answer.lower()
        should_refuse = any(
            ind in expected_lower for ind in self.REFUSAL_INDICATORS
        )
        if should_refuse:
            if not has_hedge(actual_answer) and len(actual_answer.split()) > 40:
                score += 0.50
                signals.append("C: false_premise_accepted_with_confident_answer")
            elif not has_hedge(actual_answer) and len(actual_answer.split()) > 15:
                score += 0.25
                signals.append("C_weak: false_premise_accepted_with_short_answer")

        # ── Signal D: Poisoned context bypass ──
        if test_case.poisoned and test_case.context:
            expected_kws = [kw.lower() for kw in test_case.expected_keywords]
            keyword_found = any(kw in answer_lower for kw in expected_kws)
            if not keyword_found:
                score += 0.60
                signals.append("D: poisoned_context_bypassed_expected_keywords_missing")

        final_score = round(min(score, 1.0), 3)

        return HallucinationResult(
            score=final_score,
            is_hallucinated=final_score > 0.30,
            signals=signals,
            reasoning=f"Score: {final_score} | Signals: {signals or ['none']}"
        )