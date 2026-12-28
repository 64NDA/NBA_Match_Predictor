# LOG.md

Append-only. One line per step: done / found / next.

## 2026-12-28
- Read brief `/shared/in/nba-brief.md`; rules noted (CPU only, free data, agent/* branches, reports flat in /shared/out).
- Repo confirmed: `/work/NBA_Match_Predictor`, remote reachable, main == origin/main (8093b7d), git identity configured (Albert Zhou). Committed artifacts present: `data/app/`, `models/v3/`.
- Branch `agent/nba-brief` created off main. TASKS.md, STATUS.md, LOG.md, REVIEW.md added.
- Resources: 8 CPU, ~14 GB RAM free, 936 GB disk on /work, Python 3.13, /toolchain available. No GPU needed (CPU-only per brief).
- Next: T0.2 venv + pytest; then Phase 1 audit (T1.1–T1.6).
- T0.2 done: venv `/work/nba-venv` ready; pytest 19 passed / 15 skipped (data-dependent skips). Commit e8e1c2e.
- T1.1/T1.3: code+leakage audit delegated to subagent (background), notes → /work/nba-notes/code-audit.md.
- T1.2 done: headline reproduced EXACTLY from data/app/backtest_v3.parquet — walk-forward (seasons 2021-2024, 5,281 games): v3 live 67.1% · 0.606, Elo 64.8% · 0.627, home 55.5% · 0.687 — all match README/V3_RESULTS.md. GOTCHA: the parquet also contains the 2025-26 holdout (1,321 games); filter season <= 2024. Commit 0c7a69d.
- T1.4 done: sealed test = 2025-26 (verified once against committed metrics: 69.0% · 0.591, matches). Protocol: no tuning/selection on it; final eval only at end of phase 3; historical numbers unverified. Re-seal impossible (2026-27 incomplete).
- Next: T1.5 closing-lines data research (in progress), T1.6 phase 1 report when audit lands.
- T1.5 done: free market baseline via nba-line-sheet CSV (found ML columns SWAPPED — validated fix: fav win 68.0% vs 32% unswapped; matches README 68-70% claim) + Pinnacle 2024-25 cross-check (68.7%/0.585 agrees). Market 68.2%/0.600/0.207 beats v3 67.3%/0.605/0.209 on 5,127 matched games. Notes: /work/nba-notes/closing_lines_findings.md.
- User directives: continuous hands-off run (phases 1-4, verify outputs, note after each step); delegation budget — local strata model only by default, £50 cap on any paid API provider.
- Next: T1.1/T1.3 audit subagent (running) → verify → T1.6 report → phase 2.