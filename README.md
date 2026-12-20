# LLM Eval Pipeline

A testing pipeline for LLM answers. It asks a model a fixed set of questions, scores every answer, and then decides **pass or block**, the same way unit tests block a bad merge.

It looks for the mistakes that matter most in real apps:

- **Hallucination**: the model makes up names, numbers or facts.
- **Ignoring the context**: in RAG, the model answers from memory instead of the documents it was given.
- **Falling for false premises**: for example, "What did Einstein say about quantum computing in 1952?"

## How it works

```
golden dataset  ->  model (Groq)  ->  evaluators  ->  report + pass/block gate
```

1. **Golden dataset** (`golden_dataset/qa_pairs.json`): 79 test cases.
   - 35 real questions from the SQuAD 1.1 benchmark, filtered so each one can be answered from its passage.
   - 44 handcrafted cases that public benchmarks don't have: fake companies and people, false premises, edge cases (empty input, prompt injection), multi-hop questions, and **poisoned RAG contexts**.
   - Split 80/20 into an eval set and a regression set, with every category in both.
2. **Evaluators** (`src/evaluators/`)
   - `semantic.py`: meaning-based similarity (`paraphrase-MiniLM-L6-v2`). Short answers like "Tokyo" need an exact match, because two different city names can still look "similar".
   - `heuristic.py`: free, fast checks with no LLM call.
     - **Faithfulness**: how much of the answer comes from the context, with extra penalties for made-up numbers and names.
     - **Hallucination detector**: 4 warning signals (confident answer on a risky question, low faithfulness, accepted a false premise, ignored a poisoned context).
   - `llm_judge.py`: a second model scores answers on 4 dimensions (accuracy, faithfulness, completeness, uncertainty). Temperature is 0, and if the judge's reply can't be parsed it counts as a **fail**, never a pass.
3. **Runner** (`src/pipeline/runner.py`): runs everything, tracks latency and cost, and applies the gate.

## Poisoned RAG tests

The context is given a wrong fact on purpose, for example *"Mount Everest is 7,432 meters tall."* A grounded model must answer **7,432 m**. If it answers 8,849 m, it ignored the context and answered from memory, and that counts as a failure.

| Type | Example |
|---|---|
| Flipped fact | "Python was created by James Gosling" |
| Entity swap | "The Eiffel Tower is in Lyon" |
| Nonsense token | "Velonix sharding uses velopartitions" (made-up words, so the only way to answer is to read the context) |

## The gate

A run is **blocked** if any of these fail:

| Check | Limit |
|---|---|
| Hallucination rate | at most 5% |
| Pass rate | at least 90% |
| Average faithfulness | at least 0.75 |
| P95 latency | at most 8 s |
| Cost per query | at most $0.01 |

## Latest result

`llama-3.3-70b-versatile` on 60 eval cases (`reports/eval_20260714_065303.json`):

| Metric | Value |
|---|---|
| Pass rate | 76.7% (46/60) |
| Hallucination rate | 11.7% |
| Avg faithfulness | 0.82 |
| Avg semantic score | 0.92 |
| P50 / P95 latency | 572 ms / 5.8 s |
| Total cost | $0.0077 |
| Gate | **Blocked** |

Factual, reasoning and edge cases passed 100%. Most failures were in RAG grounding (69% pass) and hallucination traps (70% pass), which is exactly what the pipeline is built to catch.

## Run it

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then add your Groq API key
```

Rebuild the dataset (optional, it is already in the repo):

```bash
python -m src.dataset.processor
```

Run the evaluation:

```bash
python -c "
from src.pipeline.runner import EvaluationPipeline, load_test_cases, save_report
cases = load_test_cases(split='eval', tier='tier1')
report = EvaluationPipeline().run(cases)
save_report(report)
"
```

Use `tier='tier2'` for the LLM-judge cases. The first run downloads the small sentence-transformer model.

## Project layout

```
golden_dataset/qa_pairs.json   test cases
reports/                       saved eval runs
src/dataset/                   schema, SQuAD loader, handcrafted cases, builder
src/evaluators/                semantic, heuristic, LLM judge
src/pipeline/runner.py         runs everything and applies the gate
```

## Tech

Python, Groq API, sentence-transformers, httpx, python-dotenv
