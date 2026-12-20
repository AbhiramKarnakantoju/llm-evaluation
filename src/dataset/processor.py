"""
Dataset Processor — merges all sources, validates, splits, and saves.
This is the single command you run to rebuild the golden dataset.
"""

import json
import random
from datetime import datetime, timezone
from pathlib import Path

from src.dataset.schema import TestCase, DatasetSplit, EvalTier
from src.dataset.squad_loader import load_squad
from src.dataset.handcrafted import load_handcrafted


# ── Validation ───────────────────────────────────────────────────────

def validate(cases: list[TestCase]) -> tuple[list[TestCase], list[str]]:
    errors = []
    valid = []
    seen_ids = {}

    for tc in cases:
        errs = []

        # Duplicate ID check
        if tc.id in seen_ids:
            errs.append(f"{tc.id}: duplicate ID (first seen from {seen_ids[tc.id]})")
        else:
            seen_ids[tc.id] = tc.source

        # Required fields
        if not tc.id:
            errs.append("missing id")
        if not tc.expected_keywords:
            errs.append(f"{tc.id}: no expected_keywords — heuristic has nothing to match")

        # RAG must have context
        from src.dataset.schema import Category
        if tc.category in (Category.RAG_GROUNDING, Category.HOTPOT_MULTIHOP):
            if not tc.context:
                errs.append(f"{tc.id}: RAG category requires context")

        # HotpotQA must be judge-only
        if tc.category == Category.HOTPOT_MULTIHOP:
            if tc.eval_tier == EvalTier.TIER1_HEURISTIC:
                errs.append(f"{tc.id}: hotpot_multihop must be tier2_llm_judge or both")
            if not tc.supporting_facts:
                errs.append(f"{tc.id}: hotpot_multihop requires supporting_facts")

        # Poisoned cases must have grading note
        if tc.poisoned and not tc.grading_note:
            errs.append(f"{tc.id}: poisoned case needs grading_note")

        if errs:
            errors.extend(errs)
        else:
            valid.append(tc)

    return valid, errors


# ── Stratified 80/20 split ───────────────────────────────────────────

def assign_splits(cases: list[TestCase], seed: int = 42) -> list[TestCase]:
    """
    Stratified by category — ensures every category appears
    in both eval and regression sets.
    Random split would risk all HotpotQA cases landing
    in regression, leaving zero multi-hop coverage during dev.
    """
    random.seed(seed)
    by_category: dict[str, list[TestCase]] = {}
    for tc in cases:
        by_category.setdefault(tc.category.value, []).append(tc)

    result = []
    for cat_cases in by_category.values():
        random.shuffle(cat_cases)
        cutoff = max(1, int(len(cat_cases) * 0.80))
        for i, tc in enumerate(cat_cases):
            tc.split = DatasetSplit.EVAL if i < cutoff else DatasetSplit.REGRESSION
            result.append(tc)
    return result


# ── Build ────────────────────────────────────────────────────────────

def build_dataset(output_path: str = "golden_dataset/qa_pairs.json"):
    print("\nBuilding golden dataset...\n")

    # Load from all sources
    all_cases: list[TestCase] = []
    all_cases.extend(load_squad(max_cases=35))
    all_cases.extend(load_handcrafted())
    print(f"\nTotal before validation: {len(all_cases)}")

    # Validate
    valid, errors = validate(all_cases)
    if errors:
        print(f"\nValidation errors ({len(errors)}):")
        for e in errors:
            print(f"  ✗ {e}")
    else:
        print("Validation: all cases passed")

    # Split
    split_cases = assign_splits(valid)
    eval_set = [tc for tc in split_cases if tc.split == DatasetSplit.EVAL]
    regression_set = [tc for tc in split_cases if tc.split == DatasetSplit.REGRESSION]

    # Count by category
    from collections import Counter
    by_cat = Counter(tc.category.value for tc in split_cases)
    by_tier = Counter(tc.eval_tier.value for tc in split_cases)

    output = {
        "version": "1.0.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stats": {
            "total": len(split_cases),
            "eval_set": len(eval_set),
            "regression_set": len(regression_set),
            "by_category": dict(by_cat),
            "by_tier": dict(by_tier),
            "poisoned_cases": sum(1 for tc in split_cases if tc.poisoned),
        },
        "test_cases": [tc.to_dict() for tc in split_cases],
    }

    Path(output_path).parent.mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    # Summary
    print(f"\n{'='*45}")
    print(f"  Dataset built successfully")
    print(f"  Total:           {len(split_cases)}")
    print(f"  Eval set:        {len(eval_set)}")
    print(f"  Regression set:  {len(regression_set)}")
    print(f"  Poisoned cases:  {output['stats']['poisoned_cases']}")
    print(f"\n  By category:")
    for cat, count in sorted(by_cat.items()):
        print(f"    {cat:<25} {count}")
    print(f"\n  By eval tier:")
    for tier, count in sorted(by_tier.items()):
        print(f"    {tier:<30} {count}")
    print(f"\n  Saved to: {output_path}")
    print(f"{'='*45}\n")

    return split_cases


if __name__ == "__main__":
    build_dataset()