"""
Pipeline Runner
Ties everything together:
1. Loads test cases from golden_dataset/qa_pairs.json
2. Calls Groq with each question
3. Scores with semantic + heuristic evaluators
4. Scores with LLM judge (tier2 cases only)
5. Aggregates into a report
6. Decides CI gate pass/fail
"""

import json
import os
import time
from datetime import datetime, timezone
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

from src.dataset.schema import TestCase, Category, EvalTier, DatasetSplit
from src.evaluators.heuristic import (
    FaithfulnessEvaluator,
    HallucinationDetector,
)
from src.evaluators.semantic import SemanticSimilarityEvaluator
from src.evaluators.llm_judge import LLMJudge

load_dotenv()


# ─────────────────────────────────────────
# Thresholds — what blocks a merge
# ─────────────────────────────────────────

@dataclass
class EvalConfig:
    max_hallucination_rate: float = 0.05
    min_pass_rate: float = 0.90
    min_avg_faithfulness: float = 0.75
    max_p95_latency_ms: float = 8000.0
    max_cost_per_query_usd: float = 0.01


# ─────────────────────────────────────────
# Per-test result
# ─────────────────────────────────────────

@dataclass
class TestResult:
    test_case_id: str
    category: str
    question: str
    expected_answer: str
    actual_answer: str

    # Scores
    semantic_score: float = 0.0       # replaces keyword_coverage
    faithfulness_score: float = 1.0
    hallucination_score: float = 0.0
    is_hallucinated: bool = False
    hallucination_signals: list = field(default_factory=list)

    # Judge scores (None if not run)
    judge_verdict: str | None = None
    judge_composite: float | None = None
    judge_reasoning: str | None = None

    # Performance
    latency_ms: float = 0.0
    cost_usd: float = 0.0

    # Final verdict
    passed: bool = False
    failure_reasons: list = field(default_factory=list)


# ─────────────────────────────────────────
# Aggregate report
# ─────────────────────────────────────────

@dataclass
class EvalReport:
    run_id: str
    timestamp: str
    model: str
    commit_sha: str
    branch: str

    total_tests: int = 0
    passed_tests: int = 0
    failed_tests: int = 0
    pass_rate: float = 0.0

    hallucination_rate: float = 0.0
    hallucinated_cases: list = field(default_factory=list)

    avg_faithfulness: float = 0.0
    avg_semantic_score: float = 0.0

    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0

    total_cost_usd: float = 0.0
    avg_cost_per_query_usd: float = 0.0

    gate_passed: bool = False
    gate_failure_reasons: list = field(default_factory=list)

    category_breakdown: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "model": self.model,
            "commit_sha": self.commit_sha,
            "branch": self.branch,
            "total_tests": self.total_tests,
            "passed_tests": self.passed_tests,
            "failed_tests": self.failed_tests,
            "pass_rate": self.pass_rate,
            "hallucination_rate": self.hallucination_rate,
            "hallucinated_cases": self.hallucinated_cases,
            "avg_faithfulness": self.avg_faithfulness,
            "avg_semantic_score": self.avg_semantic_score,
            "p50_latency_ms": self.p50_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "avg_latency_ms": self.avg_latency_ms,
            "total_cost_usd": self.total_cost_usd,
            "avg_cost_per_query_usd": self.avg_cost_per_query_usd,
            "gate_passed": self.gate_passed,
            "gate_failure_reasons": self.gate_failure_reasons,
            "category_breakdown": self.category_breakdown,
        }


# ─────────────────────────────────────────
# Cost calculator
# ─────────────────────────────────────────

MODEL_PRICING = {
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "llama-3.1-8b-instant":    {"input": 0.05, "output": 0.08},
    "default":                  {"input": 0.10, "output": 0.10},
}

def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODEL_PRICING.get(model, MODEL_PRICING["default"])
    cost = (
        (input_tokens  / 1_000_000) * pricing["input"] +
        (output_tokens / 1_000_000) * pricing["output"]
    )
    return round(cost, 8)


# ─────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────

class EvaluationPipeline:

    def __init__(self, config: EvalConfig = None):
        self.config = config or EvalConfig()
        self.model = os.getenv("EVAL_MODEL", "llama-3.3-70b-versatile")
        self.groq = Groq(api_key=os.getenv("GROQ_API_KEY"))

        # Semantic replaces keyword matching
        self.semantic_eval = SemanticSimilarityEvaluator()
        self.faith_eval    = FaithfulnessEvaluator()
        self.hall_eval     = HallucinationDetector()
        self.judge         = LLMJudge()

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_id = f"eval_{ts}"

    def _call_model(self, question: str, context: str | None) -> dict:
        if context:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Answer questions based strictly on the provided context. "
                        "If the answer is not in the context, say so."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ]
        else:
            messages = [{"role": "user", "content": question}]

        start = time.monotonic()
        response = self.groq.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=512,
            temperature=0.1,
        )
        latency_ms = (time.monotonic() - start) * 1000

        return {
            "answer": response.choices[0].message.content,
            "latency_ms": latency_ms,
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
        }

    def _run_single(self, tc: TestCase) -> TestResult:
        print(f"  [{tc.category.value}] {tc.id}")

        # 1. Call the model
        try:
            llm = self._call_model(tc.question, tc.context)
        except Exception as e:
            return TestResult(
                test_case_id=tc.id,
                category=tc.category.value,
                question=tc.question,
                expected_answer=tc.expected_answer,
                actual_answer=f"ERROR: {e}",
                passed=False,
                failure_reasons=[f"model_call_failed: {e}"],
            )

        actual_answer = llm["answer"]
        latency_ms    = llm["latency_ms"]
        cost          = calculate_cost(
            self.model, llm["input_tokens"], llm["output_tokens"]
        )

        # 2. Score with semantic similarity (replaces keyword matching)
        semantic_result = self.semantic_eval.evaluate(tc, actual_answer)

        # 3. Score faithfulness (RAG cases only)
        faith_result = self.faith_eval.evaluate(tc, actual_answer)

        # 4. Hallucination detection
        hall_result = self.hall_eval.evaluate(
            tc, actual_answer, faith_result.score
        )

        # 5. LLM judge (tier2 and both cases only)
        judge_verdict   = None
        judge_composite = None
        judge_reasoning = None

        if tc.eval_tier in (EvalTier.TIER2_LLM_JUDGE, EvalTier.BOTH):
            jr = self.judge.judge(tc, actual_answer)
            judge_verdict   = jr.verdict
            judge_composite = jr.composite_score
            judge_reasoning = jr.reasoning

        # 6. Pass/fail decision
        failures = []

        if not semantic_result.passed:
            failures.append(
                f"semantic_similarity_too_low_{semantic_result.score:.2f}"
            )

        if faith_result.applicable and faith_result.score < tc.min_faithfulness_score:
            failures.append(
                f"faithfulness_too_low_{faith_result.score:.2f}"
            )

        if hall_result.is_hallucinated:
            failures.append(
                f"hallucination_detected_{hall_result.score:.2f}"
            )

        if judge_verdict == "fail":
            failures.append("judge_verdict_fail")

        if latency_ms > self.config.max_p95_latency_ms:
            failures.append(f"latency_too_high_{latency_ms:.0f}ms")

        return TestResult(
            test_case_id=tc.id,
            category=tc.category.value,
            question=tc.question,
            expected_answer=tc.expected_answer,
            actual_answer=actual_answer,
            semantic_score=semantic_result.score,
            faithfulness_score=faith_result.score,
            hallucination_score=hall_result.score,
            is_hallucinated=hall_result.is_hallucinated,
            hallucination_signals=hall_result.signals,
            judge_verdict=judge_verdict,
            judge_composite=judge_composite,
            judge_reasoning=judge_reasoning,
            latency_ms=latency_ms,
            cost_usd=cost,
            passed=len(failures) == 0,
            failure_reasons=failures,
        )

    def run(
        self,
        test_cases: list[TestCase],
        commit_sha: str = "local",
        branch: str = "main",
    ) -> EvalReport:
        print(f"\nRun ID: {self.run_id}")
        print(f"Model:  {self.model}")
        print(f"Tests:  {len(test_cases)}\n")

        results: list[TestResult] = []
        for tc in test_cases:
            result = self._run_single(tc)
            results.append(result)

        return self._aggregate(results, commit_sha, branch)

    def _aggregate(
        self,
        results: list[TestResult],
        commit_sha: str,
        branch: str,
    ) -> EvalReport:
        n = len(results)
        if n == 0:
            return EvalReport(
                run_id=self.run_id,
                timestamp=datetime.now(timezone.utc).isoformat(),
                model=self.model,
                commit_sha=commit_sha,
                branch=branch,
                gate_passed=False,
                gate_failure_reasons=["no_results"],
            )

        passed       = [r for r in results if r.passed]
        hallucinated = [r for r in results if r.is_hallucinated]
        latencies    = sorted(r.latency_ms for r in results)

        pass_rate          = len(passed) / n
        hallucination_rate = len(hallucinated) / n
        avg_faithfulness   = sum(r.faithfulness_score for r in results) / n
        avg_semantic       = sum(r.semantic_score for r in results) / n
        avg_latency        = sum(latencies) / n
        p50_latency        = latencies[int(n * 0.50)]
        p95_latency        = latencies[min(int(n * 0.95), n - 1)]
        total_cost         = sum(r.cost_usd for r in results)
        avg_cost           = total_cost / n

        # Category breakdown
        from collections import defaultdict
        cats = defaultdict(lambda: {"total": 0, "passed": 0, "hallucinated": 0})
        for r in results:
            cats[r.category]["total"] += 1
            if r.passed:
                cats[r.category]["passed"] += 1
            if r.is_hallucinated:
                cats[r.category]["hallucinated"] += 1

        category_breakdown = {
            cat: {
                "total": d["total"],
                "pass_rate": round(d["passed"] / d["total"], 3),
                "hallucination_rate": round(d["hallucinated"] / d["total"], 3),
            }
            for cat, d in cats.items()
        }

        # Gate decision
        gate_failures = []
        if hallucination_rate > self.config.max_hallucination_rate:
            gate_failures.append(
                f"hallucination_rate {hallucination_rate:.1%} > "
                f"threshold {self.config.max_hallucination_rate:.1%}"
            )
        if pass_rate < self.config.min_pass_rate:
            gate_failures.append(
                f"pass_rate {pass_rate:.1%} < "
                f"threshold {self.config.min_pass_rate:.1%}"
            )
        if avg_faithfulness < self.config.min_avg_faithfulness:
            gate_failures.append(
                f"avg_faithfulness {avg_faithfulness:.2f} < "
                f"threshold {self.config.min_avg_faithfulness:.2f}"
            )
        if p95_latency > self.config.max_p95_latency_ms:
            gate_failures.append(
                f"p95_latency {p95_latency:.0f}ms > "
                f"threshold {self.config.max_p95_latency_ms:.0f}ms"
            )
        if avg_cost > self.config.max_cost_per_query_usd:
            gate_failures.append(
                f"avg_cost ${avg_cost:.6f} > "
                f"threshold ${self.config.max_cost_per_query_usd:.6f}"
            )

        report = EvalReport(
            run_id=self.run_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            model=self.model,
            commit_sha=commit_sha,
            branch=branch,
            total_tests=n,
            passed_tests=len(passed),
            failed_tests=n - len(passed),
            pass_rate=round(pass_rate, 3),
            hallucination_rate=round(hallucination_rate, 3),
            hallucinated_cases=[r.test_case_id for r in hallucinated],
            avg_faithfulness=round(avg_faithfulness, 3),
            avg_semantic_score=round(avg_semantic, 3),
            p50_latency_ms=round(p50_latency, 1),
            p95_latency_ms=round(p95_latency, 1),
            avg_latency_ms=round(avg_latency, 1),
            total_cost_usd=round(total_cost, 6),
            avg_cost_per_query_usd=round(avg_cost, 6),
            gate_passed=len(gate_failures) == 0,
            gate_failure_reasons=gate_failures,
            category_breakdown=category_breakdown,
        )

        # Print summary
        print(f"\n{'='*50}")
        print(f"  Results")
        print(f"{'='*50}")
        print(f"  Pass rate:          {pass_rate:.1%}  ({len(passed)}/{n})")
        print(f"  Hallucination rate: {hallucination_rate:.1%}")
        print(f"  Avg faithfulness:   {avg_faithfulness:.2f}")
        print(f"  Avg semantic score: {avg_semantic:.2f}")
        print(f"  P50 latency:        {p50_latency:.0f}ms")
        print(f"  P95 latency:        {p95_latency:.0f}ms")
        print(f"  Total cost:         ${total_cost:.6f}")
        print(f"  Avg cost/query:     ${avg_cost:.6f}")
        print(f"\n  Gate: {'✅ PASSED' if report.gate_passed else '❌ BLOCKED'}")
        if gate_failures:
            for f in gate_failures:
                print(f"    → {f}")
        print(f"{'='*50}\n")

        return report


def save_report(report: EvalReport, output_dir: str = "reports") -> str:
    Path(output_dir).mkdir(exist_ok=True)
    path = f"{output_dir}/{report.run_id}.json"
    with open(path, "w") as f:
        json.dump(report.to_dict(), f, indent=2)
    print(f"Report saved: {path}")
    return path


def load_test_cases(
    dataset_path: str = "golden_dataset/qa_pairs.json",
    split: str = "eval",
    tier: str = "tier1",
) -> list[TestCase]:
    with open(dataset_path) as f:
        data = json.load(f)

    cases = [TestCase.from_dict(tc) for tc in data["test_cases"]]
    cases = [c for c in cases if c.split.value == split]

    if tier == "tier1":
        cases = [
            c for c in cases
            if c.eval_tier in (EvalTier.TIER1_HEURISTIC, EvalTier.BOTH)
        ]
    elif tier == "tier2":
        cases = [
            c for c in cases
            if c.eval_tier in (EvalTier.TIER2_LLM_JUDGE, EvalTier.BOTH)
        ]

    return cases