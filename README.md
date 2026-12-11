# Counterfactual Fragment Attribution (CFA) — experiments

Code and cached results for measuring the **causal contribution** of each
retrieved fragment in retrieval-augmented generation (RAG), by black-box
leave-one-out ablation: remove a fragment, regenerate, and see whether the
answer changes.

## Contents

```
exp/        # experiment code (data, generators, attribution/CFA, methods, selector, analysis, stats)
results/    # cached generations (raw_*.jsonl), per-cell summaries, methods / selector /
            # set-level / open-corpus outputs, trained selector
repro/      # analysis package for the paper: frozen inputs (SHA-256 manifests), scripts, outputs
spark/      # scripts for the Qwen3-4B runs on a DGX Spark (Docker, Hugging Face)
extended/   # extended experiments: code, stored answers, results, cost log
requirements.txt
run_repro.sh
```

The `repro/` package reproduces every number in the paper from frozen inputs;
see `repro/README.md` for the commands. Scripts that call reader APIs read keys
from a local `.env` file that is not part of the repository.

## Setup
```bash
pip install -r requirements.txt
```

## Reproduce the reported numbers (offline, from cached generations)
```bash
bash run_repro.sh        # rescore -> analyze -> stats_ci -> ablation
```
Re-derives all aggregate numbers (tables, macros, figures) from `results/`.

## Regenerate from scratch
Needs an OpenAI key in `.env` and/or a local [Ollama](https://ollama.com) server:
```bash
# distractor-pool cells
python -m exp.run_experiment --dataset hotpotqa --generator openai:gpt-4.1-mini --n 200 --no-judge
# open-corpus retrieve-then-read
python -m exp.opencorpus     --dataset hotpotqa --generator openai:gpt-4.1-mini --pool-n 1000 --eval-n 150 --k 10
# method comparison (CFA pruning, amortized, ContextCite, ...)
python -m exp.run_methods    --dataset hotpotqa --generator ollama:gemma3:4b --n 50
```

## Metric note
Correctness is **cover-EM** (the gold answer string appears in the prediction),
computed locally by `exp/metrics.py`. In the extended experiments the
harmful-passage audit is also scored under strict EM, by three LLM judges
(`extended/e1_judges/`) and by two blinded human raters
(`extended/human_rating/`). Confidence intervals use a bootstrap
(`exp/stats_ci.py`), including a cell-clustered variant.

## Extended experiments (`extended/`)
```
e1_judges/     # three LLM judges on the 97 audited reader-question pairs
e1b_matched/   # control matched on gold status, third run
e2_retrieval/  # BM25 + bge-reranker pools from the DPR Wikipedia collection
e3_reasoning/  # reasoning readers, ContextCite on two open readers
e4_compress/   # Provence and LLMLingua-2 at matched tokens
s_extra/       # repeated GPT-4.1 probes, LLM utility judgment
stored/        # analyses of stored answers, blinded rating sheet and key
human_rating/  # two blinded human ratings of the same 194 answers
tables/        # builds the tables from the stored results
```
`COST_LEDGER.jsonl` logs the token usage of every API call. Scripts that call
APIs read keys from a local `.env` file (path in `CFA_ENV_FILE`), which is not
part of the repository.

## License
Code released under the [MIT License](LICENSE). Datasets (HotpotQA,
2WikiMultiHopQA, MuSiQue) are loaded via 🤗 `datasets` under their respective licenses.
