# TASKS.md — NBA Match Predictor brief

Status legend: `[ ]` pending · `[~]` in progress · `[x]` done · `[!]` blocked (needs user)
Resumable from: TASKS.md (this file) + STATUS.md (current state) + LOG.md (history) + REVIEW.md (open questions) + notes in `/work/nba-notes/`.
Rules: CPU only · free public data only · commit on `agent/*` branches only · never touch `.github/` · reports go to `/shared/out/` as flat `.md` files, written once when the phase ends · short progress note in the thread after each step.

## Phase 0 — workspace
- [x] T0.1 Confirm repo access; branch `agent/nba-brief` off main (8093b7d); create TASKS/STATUS/LOG/REVIEW.
- [x] T0.2 Venv `/work/nba-venv` (via `/toolchain/bin/mkenv`), install deps, run `pytest`: **19 passed, 15 skipped** (34 total; skips are data-dependent), 1.4 s.

## Phase 1 — audit
- [~] T1.1 Read the pipeline (`src/nbapred/`: data → features → models → serving); notes in `/work/nba-notes/code-audit.md`. (Re-delegated 2026-12-28; previous subagent output lost with session.)
- [x] T1.2 Reproduce headline: walk-forward 2021-22→2024-25 live = **67.1% · 0.606** reproduced exactly from `data/app/backtest_v3.parquet` (5,281 games, seasons 2021-2024). Elo 64.8% · 0.627 and home 55.5% · 0.687 also match. Note: the parquet also contains the 2025-26 holdout (1,321 games) — filter by `season <= 2024`. Scripts: `/work/nba-notes/repro_split.py`.
- [~] T1.3 Leakage audit: injury-report timing (T−60), season averages, random splits, roster-move dates; verify the no-look-ahead tests actually cover every feature. (Re-delegated 2026-12-28 with T1.1.)
- [x] T1.4 Sealed-test protocol: 2025-26 (latest complete season) is the sealed test. Repo already evaluated it twice + numbers verified against committed parquet once (matches: 69.0% · 0.591). Protocol: NO model selection or tuning on it; final evaluation only at end of phase 3; all historical 2025-26 numbers labeled unverified. Re-sealing impossible (2026-27 not complete). REVIEW.md Q1 updated.
- [x] T1.5 Baselines: home-always-wins 55.5%/0.687, Elo 64.8%/0.627 (T1.2), **market/closing-lines ~68.2%/0.600** (nba-line-sheet CSV, ML columns swapped — fix validated; Pinnacle 2024-25 cross-check agrees: 68.7%/0.585). Market beats v3 by ~1-2 pp. Notes: `/work/nba-notes/closing_lines_findings.md`, script `closing_lines_baseline.py`. Caveats: odds timing unverified, 154 playoff games unmatched.
- [ ] T1.6 Phase 1 report: accuracy, log loss, Brier, calibration + proposed experiment list → `/shared/out/nba-1-audit.md`.

## Phase 2 — methods survey
- [ ] T2.1 Survey published/open-source approaches: Elo, Glicko, logistic regression, gradient boosting, random forest, small neural nets, ensembles; margin and score-distribution targets.
- [ ] T2.2 Feature survey: rest, back-to-backs, travel, lineup on/off strength, player-weighted injuries, pace and matchup style.
- [ ] T2.3 Rank by expected value vs effort → `/shared/out/nba-2-methods.md`.

## Phase 3 — experiments (≤30, one change each)
- [ ] T3.0 Lock protocol: one change per experiment; LOG.md entry with all four metrics; keep only if it beats current best across walk-forward folds by more than fold-to-fold noise; sealed test run once, at the end; accuracy >~72% or big jumps treated as probable leakage.
- [ ] T3.x Experiments get their own task entries as they are conceived.
- [ ] T3.9 Run the sealed test once → `/shared/out/nba-3-experiments.md`.
- [ ] T3.10 Design (do not schedule) the daily job: fetch games, predict before tip-off, score yesterday, report drift.

## Phase 4 — live in-game prediction
- [ ] T4.1 Survey free historical play-by-play and live feeds: options, limits, terms, delay.
- [ ] T4.2 Win-probability model from score, time left, possession, pre-game rating; calibration by game phase.
- [ ] T4.3 Mid-game patterns: runs, foul trouble, lineup changes, shooting vs expectation; allow for chance findings from testing many patterns.
- [ ] T4.4 Replay demo: past games as if live, win probability + patterns that held up; measure compute speed.
- [ ] T4.5 Build-or-don't-build recommendation with architecture, risks, next steps → `/shared/out/nba-4-live.md`.