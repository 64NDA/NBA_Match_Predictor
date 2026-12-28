# TASKS.md — NBA Match Predictor brief

Status legend: `[ ]` pending · `[~]` in progress · `[x]` done · `[!]` blocked (needs user)
Resumable from: TASKS.md (this file) + STATUS.md (current state) + LOG.md (history) + REVIEW.md (open questions) + notes in `/work/nba-notes/`.
Rules: CPU only · free public data only · commit on `agent/*` branches only · never touch `.github/` · reports go to `/shared/out/` as flat `.md` files, written once when the phase ends · short progress note in the thread after each step.

## Phase 0 — workspace
- [x] T0.1 Confirm repo access; branch `agent/nba-brief` off main (8093b7d); create TASKS/STATUS/LOG/REVIEW.
- [x] T0.2 Venv `/work/nba-venv` (via `/toolchain/bin/mkenv`), install deps, run `pytest`: **19 passed, 15 skipped** (34 total; skips are data-dependent), 1.4 s.

## Phase 1 — audit
- [x] T1.1 Read the pipeline (`src/nbapred/`: data → features → models → serving); notes in `/work/nba-notes/code-audit.md`. DONE 2026-12-28 by main agent (subagent infra failed after 2h/99 calls — "context compression" error; no output produced): full static read of ~2.6k LOC v3-critical code; pipeline map + per-module findings in code-audit.md.
- [x] T1.2 Reproduce headline: walk-forward 2021-22→2024-25 live = **67.1% · 0.606** reproduced exactly from `data/app/backtest_v3.parquet` (5,281 games, seasons 2021-2024). Elo 64.8% · 0.627 and home 55.5% · 0.687 also match. Note: the parquet also contains the 2025-26 holdout (1,321 games) — filter by `season <= 2024`. Scripts: `/work/nba-notes/repro_split.py`.
- [x] T1.3 Leakage audit: DONE 2026-12-28. **No material leakage.** All rolling features shift(1)/read-before-update; rating fits strictly-past + per-game mapping; T−60 injury rule; frozen priors (box 2015-19, P(plays) 2016-20, playoff curve ≤2020); walk-forward trains [2016,s) only; holdout structurally excluded. 6 minor findings incl. `via_box_only` p=1 override and 3 instances of test-window selection (availability model type, Elo home_adv, model config) → walk-forward numbers carry mild selection inflation. Truncation-leakage test exists (once caught a real leak) but not re-executed (no processed artifacts committed). Details: `/work/nba-notes/code-audit.md`.
- [x] T1.4 Sealed-test protocol: 2025-26 (latest complete season) is the sealed test. Repo already evaluated it twice + numbers verified against committed parquet once (matches: 69.0% · 0.591). Protocol: NO model selection or tuning on it; final evaluation only at end of phase 3; all historical 2025-26 numbers labeled unverified. Re-sealing impossible (2026-27 not complete). REVIEW.md Q1 updated.
- [x] T1.5 Baselines: home-always-wins 55.5%/0.687, Elo 64.8%/0.627 (T1.2), **market/closing-lines ~68.2%/0.600** (nba-line-sheet CSV, ML columns swapped — fix validated; Pinnacle 2024-25 cross-check agrees: 68.7%/0.585). Market beats v3 by ~1-2 pp. Notes: `/work/nba-notes/closing_lines_findings.md`, script `closing_lines_baseline.py`. Caveats: odds timing unverified, 154 playoff games unmatched.
- [x] T1.6 Phase 1 report written 2026-12-28 → `/shared/out/nba-1-audit.md`: pipeline map, leakage verdict, baseline table (incl. market + calibration), sealed-protocol note, 8 ranked experiment proposals (E1 calibration, E2 market-as-feature, …). PHASE 1 COMPLETE.

## Phase 2 — methods survey
- [x] T2.1 Survey published/open-source approaches: Elo, Glicko, logistic regression, gradient boosting, random forest, small neural nets, ensembles; margin and score-distribution targets. DONE 2026-12-28 → /shared/out/nba-2-methods.md §3 (papers/blogs read, labelled; all sit in the 65-68% band; nonlinear ML no clearly better than ridge at this sample size; market-as-feature is the biggest measured gap).
- [x] T2.2 Feature survey: rest, back-to-backs, travel, lineup on/off strength, player-weighted injuries, pace and matchup style. DONE 2026-12-28 → §4: repo already covers most; missing = closing line, external ratings (SportsDataverse, tested downloadable), officials; injury PDFs have no free mirror.
- [x] T2.3 Rank by expected value vs effort → /shared/out/nba-2-methods.md §5: Tier 1 post-hoc (E1 calibration, E6 derivation check, E8a blend, subset diagnostic — runnable NOW on committed artifacts) vs Tier 2 rebuild-gated (E2 market-as-feature, E9 external ratings, E3/E4/E5/E7/E10). KEY GATE (tested): stats.nba.com times out here → model-fit experiments need a SportsDataverse-based rebuild (effort significant) or Phase 3 concludes "no improvement; market is the benchmark".

## Phase 3 — experiments (≤30, one change each)
- [x] T3.0 Protocol locked 2026-12-28 before any run: one change each; four metrics + paired 2-SE per entry; keep only if beats current best across folds by > fold noise; calibration/blend weights fitted on earlier-season OOF only; sealed test once at end; >~72% or jumps = leakage suspicion. Full text: /shared/out/nba-3-experiments.md §1.
- [x] T3.1 E1 calibration (isotonic+Platt, per-fold) — REJECTED: isotonic worse in all 3 folds (+0.010/+0.006/+0.004 ll, 0.7-1.3 SE), Platt neutral. Tail miscalibration stable; recalibration adds variance only.
- [x] T3.2 E6 p_home derivation check — CONFIRMED SOUND: p_home = Φ(pred_margin/σ), σ≈11.7, mean |diff| 0.005, refit changes ll ≤0.0015. No weakness in margin→prob step.
- [x] T3.3 E8a v3⊕market blend (per-fold weights on earlier seasons) — KEPT as variant: pooled −0.0075 ll vs v3 (2.3 SE, n=3,890) but indistinguishable from market alone (−0.0017). Imports market info, not modeling skill. Primary model stays v3; blend w=0.59 documented. Sealed subset confirms ordering (blend 0.6218 ≤ market 0.6239 < v3 0.6310 ll, n=553, within noise).
- [x] T3.4 Subset diagnostic (rest/B2B/playoff/fav-size/confidence) — gap DIFFUSE: market edge uniform +0.003..+0.009 ll, playoff ≈ equal, B2B fine. No exploitable pocket → no targeted model change justified.
- [x] T3.5 Rebuild decision — NO REBUILD: headroom vs market = 1 SE; stats.nba.com blocked (tested); SportsDataverse adaptation costly + injury layer degrades; repo already tested nonlinear ML without gain. Honest "no improvement" per brief, now evidenced.
- [x] T3.9 Sealed test 2025-26 run ONCE (2026-12-28): n=553 matched (42% coverage, non-random subset) — blend w=0.59 best ll 0.6218 (v3 0.6310, market 0.6239); ordering matches walk-forward, all diffs within noise. Full-holdout v3 0.6896/0.5910/0.2032 from committed json (UNVERIFIED, repo peeked twice) reported for continuity only. PHASE 3 CLOSED — no further holdout evaluation.
- [x] T3.10 Daily job designed (not scheduled): SportsDataverse fetch → serving_v3 predict (T−60 injuries if reachable, else roster inference w/ confidence flag) → next-morning scoring → weekly drift report vs market; alert thresholds: rolling ll > market + 2 SE, acc < 60%/50 games, daily Brier > 0.30. No retraining without paired test + user go-ahead. Full text: /shared/out/nba-3-experiments.md §5.
- Full report: /shared/out/nba-3-experiments.md

## Phase 4 — live in-game prediction
- [ ] T4.1 Survey free historical play-by-play and live feeds: options, limits, terms, delay.
- [ ] T4.2 Win-probability model from score, time left, possession, pre-game rating; calibration by game phase.
- [ ] T4.3 Mid-game patterns: runs, foul trouble, lineup changes, shooting vs expectation; allow for chance findings from testing many patterns.
- [ ] T4.4 Replay demo: past games as if live, win probability + patterns that held up; measure compute speed.
- [ ] T4.5 Build-or-don't-build recommendation with architecture, risks, next steps → `/shared/out/nba-4-live.md`.