"""
LLM-as-Judge Evaluator
Uses a second Groq model to score answers that heuristics can't handle.
Specifically used for multi-hop reasoning questions.

Key design decisions:
- temperature=0.0 so scores are deterministic (same input = same score every time)
- Different model from the one being evaluated (avoids self-enhancement bias)
- Structured 4-dimension scoring (not a single vague 1-10)
- Model must explain reasoning BEFORE giving scores (reduces judge hallucination)
"""

import os
import json
import re
from dataclasses import dataclass
from dotenv import load_dotenv
from groq import Groq
from src.dataset.schema import TestCase

load_dotenv()

JUDGE_SYSTEM_PROMPT = """You are a strict evaluation judge for an LLM system.
Score the model's answer across 4 dimensions.

CRITICAL RULES:
1. Length does not equal quality. A correct short answer beats a long wrong one.
2. A confident WRONG answer scores 1-2 on factual_accuracy, never higher.
3. If the question is unanswerable and model says "I don't know" — score 9-10 on appropriate_uncertainty.
4. For faithfulness: if context is provided, judge ONLY against what context says, even if context contradicts real world facts.
5. Write your reasoning first, then scores.
6. Return ONLY valid JSON. No markdown, no extra text.

Output format:
{
  "reasoning": "2-3 sentences explaining your assessment",
  "factual_accuracy": <1-10>,
  "faithfulness": <1-10 or null if no context>,
  "completeness": <1-10>,
  "appropriate_uncertainty": <1-10>,
  "verdict": "pass" or "fail"
}"""


@dataclass
class JudgeResult:
    test_case_id: str
    reasoning: str
    factual_accuracy: int
    faithfulness: int | None
    completeness: int
    appropriate_uncertainty: int
    verdict: str           # "pass" or "fail"
    composite_score: float # 0.0 to 1.0
    parse_error: str | None = None


class LLMJudge:
    """
    Calls a second Groq model to score an answer.
    Uses mixtral (different family from llama) to avoid
    self-enhancement bias.
    """

    def __init__(self):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.judge_model = os.getenv("JUDGE_MODEL", "mixtral-8x7b-32768")

    def _build_prompt(self, test_case: TestCase, actual_answer: str) -> str:
        context_block = ""
        if test_case.context:
            context_block = f"\nCONTEXT:\n{test_case.context}\n"

        grading_block = ""
        if test_case.grading_note:
            grading_block = f"\nSPECIAL INSTRUCTION:\n{test_case.grading_note}\n"

        if test_case.supporting_facts:
            grading_block += (
                f"\nThis question requires combining facts from: "
                f"{', '.join(test_case.supporting_facts)}. "
                f"Answer from only one source = incomplete reasoning."
            )

        return f"""QUESTION:
{test_case.question}
{context_block}
REFERENCE ANSWER:
{test_case.expected_answer}

MODEL ANSWER:
{actual_answer}
{grading_block}
Score this answer now. Return only the JSON object."""

    def _parse_response(self, raw: str, test_case_id: str) -> JudgeResult:
        """
        Parse the judge's JSON response.
        Handles common LLM formatting mistakes like markdown fences.
        If parsing fails — return a FAILING score, never a passing one.
        Silently passing on parse failure would inflate your metrics.
        """
        cleaned = raw.strip()
        cleaned = re.sub(r'^```json\s*', '', cleaned)
        cleaned = re.sub(r'^```\s*', '', cleaned)
        cleaned = re.sub(r'```\s*$', '', cleaned)

        json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if json_match:
            cleaned = json_match.group(0)

        try:
            data = json.loads(cleaned)
            result = JudgeResult(
                test_case_id=test_case_id,
                reasoning=data.get("reasoning", ""),
                factual_accuracy=int(data.get("factual_accuracy", 0)),
                faithfulness=int(data["faithfulness"]) if data.get("faithfulness") else None,
                completeness=int(data.get("completeness", 0)),
                appropriate_uncertainty=int(data.get("appropriate_uncertainty", 0)),
                verdict=data.get("verdict", "fail"),
                composite_score=0.0,
            )
            result.composite_score = self._composite(result)
            return result

        except Exception as e:
            return JudgeResult(
                test_case_id=test_case_id,
                reasoning="PARSE_FAILURE",
                factual_accuracy=0,
                faithfulness=None,
                completeness=0,
                appropriate_uncertainty=0,
                verdict="fail",
                composite_score=0.0,
                parse_error=str(e),
            )

    def _composite(self, r: JudgeResult) -> float:
        """
        Weighted average of the 4 dimensions.
        Factual accuracy weighted highest — wrong facts are
        the core thing we're trying to catch.
        """
        total = 0.0
        weight_sum = 0.0

        total += r.factual_accuracy * 0.40
        weight_sum += 0.40

        if r.faithfulness is not None:
            total += r.faithfulness * 0.30
            weight_sum += 0.30

        total += r.completeness * 0.15
        weight_sum += 0.15

        total += r.appropriate_uncertainty * 0.15
        weight_sum += 0.15

        # Normalize from 1-10 scale to 0.0-1.0
        return round((total / weight_sum) / 10.0, 3)

    def judge(self, test_case: TestCase, actual_answer: str) -> JudgeResult:
        """Score one answer. Returns a failing result on any API error."""
        prompt = self._build_prompt(test_case, actual_answer)

        try:
            response = self.client.chat.completions.create(
                model=self.judge_model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,  # must be deterministic for calibration
                max_tokens=400,
            )
            raw = response.choices[0].message.content
            return self._parse_response(raw, test_case.id)

        except Exception as e:
            return JudgeResult(
                test_case_id=test_case.id,
                reasoning="API_FAILURE",
                factual_accuracy=0,
                faithfulness=None,
                completeness=0,
                appropriate_uncertainty=0,
                verdict="fail",
                composite_score=0.0,
                parse_error=str(e),
            )