# API cost log, CFA extended experiments

Generated 2026-12-11 19:50 from `COST_LEDGER.jsonl` (one row per API call, token usage as returned by the provider).
Cost = tokens x price per million from the project records; prices of `gemini-3.5-flash` and `deepseek-v4-pro` are assumptions, so the total is an estimate. Budget cap $35.

| Experiment | Model | Calls | Input tok | Cached input | Output tok (incl. reasoning) | Price in / cached / out ($/M) | Est. cost ($) |
|---|---|---:|---:|---:|---:|---|---:|
| E1 | deepseek-v4-pro | 1450 | 338,714 | 0 | 490,812 | 0.6 / 0.6 / 2.4 | 1.38 |
| E1 | gemini-3.5-flash | 1696 | 262,841 | 0 | 234,327 | 0.5 / 0.5 / 3.0 | 0.83 |
| E1 | gpt-4.1-2025-04-14 | 647 | 102,193 | 0 | 4,464 | 2.0 / 0.5 / 8.0 | 0.24 |
| E1b | gpt-4.1-2025-04-14 | 150 | 295,020 | 45,568 | 683 | 2.0 / 0.5 / 8.0 | 0.53 |
| E1b | gpt-4o-mini-2024-07-18 | 197 | 273,639 | 58,240 | 841 | 0.15 / 0.075 / 0.6 | 0.04 |
| E2 | gemini-3.5-flash-lite | 8495 | 9,957,192 | 0 | 40,974 | 0.1 / 0.1 / 0.4 | 1.01 |
| E2 | gpt-4.1-mini-2025-04-14 | 8442 | 9,593,789 | 287,104 | 30,537 | 0.4 / 0.1 / 1.6 | 3.80 |
| E2 | gpt-4o-mini-2024-07-18 | 8349 | 9,540,454 | 1,454,464 | 29,422 | 0.15 / 0.075 / 0.6 | 1.34 |
| E3a | gpt-5-mini-2025-08-07 | 2350 | 3,902,102 | 556,800 | 883,868 | 0.25 / 0.025 / 2.0 | 2.62 |
| E3a2 | gemini-2.5-flash | 2403 | 4,199,807 | 0 | 474,759 | 0.3 / 0.3 / 2.5 | 2.45 |
| E4 | gemini-3.5-flash-lite | 5850 | 1,763,763 | 0 | 46,431 | 0.1 / 0.1 / 0.4 | 0.19 |
| E4 | gpt-4.1-mini-2025-04-14 | 5850 | 1,709,334 | 1,024 | 19,926 | 0.4 / 0.1 / 1.6 | 0.72 |
| S1 | gpt-4.1-2025-04-14 | 681 | 1,461,891 | 303,488 | 3,157 | 2.0 / 0.5 / 8.0 | 2.49 |
| S2 | gemini-3.5-flash-lite | 450 | 747,608 | 0 | 6,742 | 0.1 / 0.1 / 0.4 | 0.08 |
| S2 | gpt-4.1-mini-2025-04-14 | 450 | 716,638 | 0 | 4,922 | 0.4 / 0.1 / 1.6 | 0.29 |

| Experiment | Est. cost ($) |
|---|---:|
| E1 | 2.46 |
| E1b | 0.56 |
| E2 | 6.15 |
| E3a | 2.62 |
| E3a2 | 2.45 |
| E4 | 0.91 |
| S1 | 2.49 |
| S2 | 0.37 |
| **Total** | **18.01** |

Local runs (no API cost): BM25 index and search (Spark CPU), bge reranking, Provence and LLMLingua-2 (Mac), ContextCite readers and the Qwen3-8B thinking reader (Spark GPU).
