# Vladislav Kutranov — individual homework (Sessions 1–3) and AVITO final run

Team **Sparse Signals**. These folders are **earlier individual homework**, not the final submission.
The team's final method is in [`/final`](../../final/); see [`/FINAL_DEFENCE.md`](../../FINAL_DEFENCE.md).

| Folder | Session | What it contains | Source |
|---|---|---|---|
| [`hw1/`](hw1/) | Session 1 (HW7) | Data exploration, research questions, related work, popularity baseline, report draft | `week7/session1_work`, commit `4ffe67b` |
| [`hw2/`](hw2/) | Session 2 (HW8) | "Duet" hybrid: zero-shot LLM encoder of client history + LLM reranker over a fixed pool, 2×2 ablation; report PDF | `week8/`, commits `8cb7e3f` … `58185b7` |
| [`hw3/`](hw3/) | Session 3 (HW9) | News ranker: zero-shot Qwen fills new-asset slots with or without pre-cutoff news; report PDF | `week9/`, commits `6c6b682`, `c4f73f3` |
| [`final_avito/`](final_avito/) | Final (AVITO) | Submitted method `gbm_qwen_asset_encoder` run once on the 1,000 official AVITO users: nDCG@10 0.07153 vs course LLM Encoder 0.06526; code, frozen model, AVITO metrics, short paper PDF | `final_method/`, commits `3b3ae9b`, `ec1b75d` |

Source repository: https://github.com/elebrane/ML-RS-Project-vladislav-kutranov (branches `main`, `week8-duet`,
`week9-news-rag`). Folder names inside the original READMEs (`week7`, `week8`, `week9`) correspond to
`hw1`, `hw2`, `hw3` here.

Headline development results of HW3 (cutoff 1 May 2021, 30 days): zero-shot ranker − popularity order
−0.0061 [−0.0087; −0.0037] on 1,498 users; ranker with news − without +0.0036 [−0.0001; +0.0096] on 174 users.

Not committed: FAR-Trans data, generation caches, per-client outputs, AI-session logs.
