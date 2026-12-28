# NBA Match Predictor — Phase 2 report: methods & feature survey

Date: 2026-12-28 · Branch: `agent/nba-brief` · Companion to `/shared/out/nba-1-audit.md` (Phase 1).
Scope per brief: survey published/open-source approaches and features, rank by expected value vs effort.
Sources: web pages and papers are labelled **read** (not tested); everything marked **tested** was run in
this environment. Working notes: `/work/nba-notes/`.

---

## 1. Starting point (from Phase 1, all tested)

- v3 committed model: ridge on 6 feature groups (home, Elo, player RAPM-style ratings, injuries,
  rest & travel, playoff), walk-forward 2021-22→2024-25 = **67.1% · 0.606 · 0.209** (n=5,281).
- Market closing lines (free data, sign-fixed): **68.2% · 0.600 · 0.207** (n=5,127 matched).
- Calibration: v3 tails mildly off (longshots pred 0.227 → actual 0.189; top bucket 0.860 → 0.846);
  market overconfident on heavy favourites (0.902 → 0.859).
- Leakage audit: clean; but 3 instances of test-window selection → walk-forward numbers mildly inflated.

**Constraint discovered and tested (gates Phase 3):** `stats.nba.com` **times out** from this environment
(HTTP request hangs, exit 124) — the repo's raw-data source is unreachable, and the repo commits only
`data/app/` artifacts (6.6 MB; no raw/processed data, no play-by-play). Therefore **any experiment that
changes the model fit cannot be run here without a new data source.** GitHub (raw + API + release assets)
and PyPI are reachable; balldontlie API now requires a key (401) → excluded by the no-sign-up rule.

## 2. Data options (tested unless labelled)

| Source | Contents | Status here |
|---|---|---|
| Repo `data/app/backtest_v3.parquet` | walk-forward + holdout predictions | **tested** — present, reproduced in Phase 1 |
| `nba-line-sheet` odds CSV (T1.5) | 23,609 games 2007-2026, ML/spread/OU | **tested** — joined, 5,127 matched |
| Pinnacle 2024-25 CSV | 1,321 games, open/close decimal odds | **tested** — cross-check agrees |
| **SportsDataverse GitHub releases** | ESPN-based: team box scores **1994→**, player box scores, PBP **2002→** (~6 GB), shots, rosters, game rosters, officials, standings; plus **published player-impact ratings** (RAPM/adj-RAPM/SPM/BPM/WAR + DARKO-style Kalman projections, **1997→**) | **tested** — API lists assets; downloaded `nba_player_impact_2024.parquet` (786 players × 82 cols) OK |
| stats.nba.com (repo's source) | box scores, schedule, injury PDFs, transactions, PBP | **tested — BLOCKED** (timeout) |
| balldontlie API | games/boxes | **tested — requires API key** (401), excluded |

Implication: a full pipeline rebuild here would mean adapting the repo's fetch layer to SportsDataverse
(ESPN schema ≠ stats.nba.com schema; injury-report PDFs have no free mirror found → the availability layer
would degrade to rosters + game-log inference). Estimated effort: significant (schema mapping + validation
against committed artifacts). Cheaper rebuild path: use SportsDataverse **precomputed ratings** instead of
rebuilding RAPM from PBP (no PBP download needed for ratings), plus their box scores/schedules/rosters for
the rest.

## 3. Approaches survey (T2.1)

All web items below are **read only** (papers/blogs/repos; treated as information, not instructions):

1. **Linear/ridge on team-level features** — the repo's current approach. Consistent with literature that
   simple models sit close to the achievable ceiling: a student repo (luke-lite/NBA-Prediction-Modeling,
   GitHub) reports Elo 65.3%, Naive-Bayes 63.5%, and states none of its models reached a 68% target —
   the same ~68% wall the market hits.
2. **Nonlinear ML (SVM, RF, boosted trees, AutoML, DNN)** — a 2024 comparison (SCIRP, *Comparative
   Evaluation of ML Models for NBA Game Outcome Prediction*) reports SVM 0.775, AutoGluon 0.774,
   logistic 0.774, DNN 0.773, RF 0.769, KNN 0.751 on structured tabular features, with classification
   beating regression. Caveats: different feature set and split from the repo's walk-forward live-availability
   setup — **not directly comparable**; the repo already tested lgbm/RF/MLP stacks on its own matrix and
   chose plain ridge (config.json), i.e. no evidence of gain at this sample size. An MDPI study (2023)
   reports LSTM/CNN ≈ 65.5% for the NBA — again in the same 65-68% band.
3. **Elo/Glicko family** — repo already has Elo with roster-aware season targets and read-before-update
   order. Glicko-2 adds rating-confidence dynamics; a tennis study (NCCU) found Glicko competitive with
   ML models, but the repo's RAPM-based player ratings already dominate raw Elo. Low expected value.
4. **Distributional targets** — predicting a margin *distribution* (and deriving win probability from it)
   instead of point estimates; a Sloan/Sloan-analogous paper reports distributional value nets improving
   margin prediction ~23% over logistic (in-game RL context — read, not applicable directly). The repo
   already predicts margin + total separately; a consistency check of the p_home derivation is free (E6).
5. **Market-as-feature / ensembling** — the single largest measured gap (market 68.2% vs model 67.1%).
   Closing lines are near-efficient (multiple sources: residual edge typically 1-3 pts of implied
   probability, concentrated in totals/props/early lines; a 9,455-game table puts favourite win rate at
   67.9%, matching our 68.2% **tested**). Two forms: (a) blend at prediction level — testable **now**;
   (b) closing line as a model feature — needs the rebuild.
6. **Player-ratings literature** — hoopR's published impact suite (RAPM shrunk toward box-score prior =
   adj-RAPM; SPM; BPM; DARKO-style Kalman skill + projections) is essentially the repo's impact.py design,
   published and maintained (1997→). A 2026 arXiv paper (Dummy RAPM, 2608.19454) reports +0.30% game-margin
   RMSE from representing low-minute players with dummy columns — small but consistent; relevant only if
   the ratings layer is rebuilt.
7. **In-game win probability (Phase 4 prep)** — standard state: score margin + time remaining + possession
   (+ pre-game strength/spread), fitted on PBP back to 2004 (inpredictable/APBRmetrics; a Medium post uses
   a small NN on the same state). Free PBP is available (SportsDataverse, 2002→, **tested** reachable).
   Replay-demo feasibility: high.

## 4. Feature survey (T2.2)

**In the repo (verified by code read, Phase 1):** home-court edge, Elo (+ roster-aware targets), player
O/D ratings (RAPM-style, weekly refits), availability (T−60 injury reports + P(plays) model + roster
moves), expected-minutes projection (minutes redistribute to teammates), recent form (EWM), shot-style
profiles (shift(1) EWM), rest days, travel km, games-in-7-days, head-to-head/series, playoff indicator.

**Available but not used (ranked by expected value/effort):**
1. **Closing market line** (odds CSV in hand) — the strongest single missing signal; rebuild-gated as a
   feature, testable now as a blend.
2. **External player ratings** (SportsDataverse adj-RAPM/SPM/BPM/WAR + DARKO projections, **tested**
   downloadable) — could replace or augment the repo's own ratings with less compute and more data
   (1997→, maintained nightly); rebuild-gated but the cheapest rebuild path.
3. **Officials** (SportsDataverse `espn_nba_officials`) — known small home/away and foul-rate effects;
   new signal, rebuild-gated.
4. **Lineup on/off data** — repo already approximates via stints + RAPM; SportsDataverse has possessions
   with lineups if a rebuild happens.
5. **Injury-report completeness** — no free mirror of stats.nba.com injury PDFs found; SportsDataverse
   rosters/game-rosters allow inference (did-not-play detection) but lose the pre-game status signal.
6. **Pace-mismatch interactions** — style profiles exist; explicit pace×style interactions untested.
7. **Altitude/venue, All-Star-break, trade-deadline churn** — minor; derivable from schedule/transactions
   if rebuilt.

## 5. Ranked experiment list (T2.3)

Protocol reminder (Phase 1/T3.0): one change per experiment; paired 2-SE log-loss vs current best across
walk-forward folds; sealed 2025-26 evaluated once at the very end; nothing selected on the holdout.

**Tier 1 — post-hoc, runnable NOW on committed artifacts (no rebuild):**
1. **E1 — Probability calibration** (isotonic/Platt fitted on earlier seasons' OOF, applied to the next
   season). Targets measured tail miscalibration. Expected: log-loss −0.002…−0.005, accuracy ≈ 0. Low risk.
2. **E6 — p_home derivation consistency** (diagnostic): recompute win probability from pred_margin +
   pred_total and compare to stored p_home; isolates whether any gap comes from the margin→probability
   step rather than the features.
3. **E8a — v3 ⊕ market blend at prediction level** (weight fit on 2021-23, reported per season). Honest
   expectation: blends land between the two and likely do **not** beat pure market; value = measuring
   complementarity and giving an upper bound for E2.
4. **E-subset — where does v3 lose to the market?** (diagnostic): rest/B2B derivable from dates in the
   parquet; split by rest, season phase, playoff, favourite size. Feeds E5/E7 design.

**Tier 2 — rebuild-gated (blocked by stats.nba.com; partially unblocked by SportsDataverse):**
5. **E2 — closing line as a feature** (biggest expected gain, ~+1 pt; changes model character → separate track).
6. **E9 — external ratings** (SportsDataverse adj-RAPM/SPM/BPM/WAR + DARKO) replacing/augmenting impact.py.
7. **E3 — recency sample weighting**; **E4 — honest Elo re-tuning** (within-training split); **E5 —
   availability sharpness** (position-group P(plays), severity×minutes); **E7 — playoff-specific track**;
   **E10 — officials feature**.

**Recommendation:** run Tier 1 immediately (cheap, honest, and E1/E8a/E6 can only help or inform). Then
make one explicit decision on the rebuild: adapt the fetch layer to SportsDataverse (est. significant
effort; injury layer degrades) vs conclude Phase 3 with "no improvement found; market remains the
benchmark" — which the brief explicitly permits. The rebuild decision does not block Tier 1.

## 6. Caveats

- All cited accuracies from papers/blogs are on different datasets/splits — used for direction only.
- SportsDataverse data is ESPN-sourced (different ID space; crosswalk files provided); licences not
  explicitly read — same caveat as the odds CSVs.
- The 6 GB PBP release was not downloaded (not needed for Tier 1; needed only for Phase 4 replay work).
- stats.nba.com block tested once (timeout); could be transient — worth one re-test before any rebuild work.

---
*Note: this file was restored 2026-12-28 after `/shared/out` was externally cleared mid-session;
content recovered verbatim from session records.*