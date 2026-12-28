# REVIEW.md — open questions

For the user, or a stronger model to check later. Anything here labels affected results **unverified**.

## Q1 — Sealed test already peeked at (leak/protocol)
The brief requires the latest complete season (2025-26) as a sealed test, not evaluated until end of phase 3.
But `README.md` and `analysis/V3_RESULTS.md` show the 2025-26 "holdout" was already evaluated twice:
first look 67.3% · 0.594, then 69.0% · 0.591 after post-holdout bug fixes.
Options: (a) accept the contaminated holdout with an explicit caveat, (b) re-seal and wait for a later season.
Files: README.md, analysis/V3_RESULTS.md, data/app/holdout_metrics_v3.json.
Until resolved: all historical 2025-26 numbers are **unverified**.

## Q2 — Backfill access (data) — RESOLVED 2026-12-28 (tested)
Full reproduction needs raw data. TESTED from this environment: **stats.nba.com times out** (connection
hangs, no HTTP response) — matches the datacenter-IP concern. GitHub (raw/API/release assets) and PyPI are
reachable. **Working free alternative found + tested:** SportsDataverse GitHub releases (ESPN-based):
team box scores 1994→, player box scores, PBP 2002→ (~6 GB), rosters, game rosters, officials, standings,
and published player-impact ratings (RAPM/adj-RAPM/SPM/BPM/WAR + DARKO-style projections, 1997→) —
downloaded `nba_player_impact_2024.parquet` successfully. balldontlie API now requires a key (401) →
excluded (no sign-ups rule). Consequence: model-fit-changing experiments are rebuild-gated (schema
adaptation, effort significant; injury PDFs have no free mirror). Post-hoc experiments (calibration,
blends, diagnostics) run on committed artifacts — see /shared/out/nba-2-methods.md §5.

## Q3 — Closing lines (baselines) — RESOLVED 2026-12-28
Free sources found without sign-ups: `aaryanshah607/nba-line-sheet` (23,609 games 2007-2026; ML columns
swapped in source — fix validated) + `minmaxxxer/pinnacle-historical-odds` (2024-25 cross-check agrees).
Market baseline: 68.2%/0.600/0.207 on 5,127 matched games. Details: /work/nba-notes/closing_lines_findings.md.

## Q4 — Headline numbers pending reproduction — RESOLVED 2026-12-28
T1.2 reproduced the headline EXACTLY from data/app/backtest_v3.parquet: walk-forward 2021-22→2024-25
live = 67.1% · 0.606 · 0.209 (5,281 games); Elo 64.8% · 0.627; home 55.5% · 0.687. Verified.