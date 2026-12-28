# NBA Match Predictor — Phase 1 report: leakage audit, reproducibility, baselines

Date: 2026-12-28 · Branch: `agent/nba-brief` · Companion to `TASKS.md` Phase 1.
All numbers marked **tested** were computed in this environment on 2026-12-28; items marked
**read** come from repository documentation or external sources and were not independently verified.
Working notes: `/work/nba-notes/code-audit.md` (full audit), `closing_lines_findings.md`.

---

## 1. Pipeline map (what actually produces the committed model)

`scripts/build_v3.py` → `src/nbapred/features/matrix_v3.py` (feature matrix) →
`src/nbapred/models/v3.py` (ridge ensemble + stacking, walk-forward) → `data/app/` artifacts.
Serving: `src/nbapred/serving_v3.py` reuses `assemble()` (same code path as training);
`live.py` wraps pre-game prediction for today's slate. ~4.0k LOC across `src/`, `scripts/`, `tests/`.

Feature groups: home-court, Elo (roster-aware season targets), player O/D ratings (RAPM-style,
weekly refits), availability (injury reports ≥60 min before tip + P(plays) model), rest & travel,
playoff indicator. Model config: `models/v3/config.json` (ridge; nonlinear alternatives were tested
by the repo and not adopted).

## 2. T1.2 — reproduce the committed numbers (tested)

`data/app/backtest_v3.parquet` (6,602 rows) reproduces:

- Walk-forward 2021-22 → 2024-25 (5,281 games): v3 **67.1% accuracy · 0.606 log-loss · 0.209 Brier**.
  Per season: 2021 0.679/0.609, 2022 0.654/0.631, 2023 0.670/0.590, 2024 0.680/0.594.
  Regular season 0.678; playoffs 0.628 (n=452).
- Sealed holdout 2025-26 (1,321 games): **69.0% · 0.591 · 0.203** — labelled **unverified** per
  protocol; treated as sealed, used only for the single final evaluation in Phase 3.
- Baselines on the same rows: home-always 55.5% / 0.687 / 0.247; Elo 64.8% / 0.627 / 0.219.

No discrepancy between committed artifacts and their stated metrics.

## 3. T1.1/T1.3 — leakage audit verdict: **no material leakage** (read: full code review)

Verified clean by code inspection (line-level evidence in `/work/nba-notes/code-audit.md`):

- League-level features computed with `shift(1)` (`matrix_v3.py:111-112`); same-day games are read
  *before* the daily state update (`matrix_v3.py:158`); candidate history updated only after a whole
  day's games.
- Injury reports: lead time ≥60 min enforced (`data/injuries.py`); hourly report slots ≤2024-25,
  quarter-hourly after — labelling caveat below.
- RAPM-style ratings: weekly refits on strictly-past stints; box-score prior frozen at 2015–2019
  (`features/impact.py`).
- Availability model frozen on FIT_SEASONS 2016–2020 (`models/availability.py`); playoff curve fit on
  `season <= 2020`, applied 2021+ (`features/schedule.py`, `scripts/build_v3.py`).
- v3 stacking: OOF predictions from `season < s` only (`models/v3.py`); walk-forward train window
  `[2016, s)` (`scripts/train.py`); `assert HOLDOUT_SEASON not in test_seasons`
  (`models/evaluate.py`).
- Serving parity: `serving_v3.py` reuses `assemble()`; `tests/test_serving_v3.py` enforces rtol=1e-7
  (test present; **skipped** locally — see §6).
- Style features: `shift(1)` EWMs (`features/style.py:61`) — leak-free.
- `features/gamescore.py` is used only by the v2 legacy path, not v3.

### Six minor findings (none changes the verdict; all **read**, not empirically ablated)

1. `via_box_only` path sets availability `p=1.0` at prediction time (`features/availability.py`).
2. Availability model *type* selected using 2021–24 log-loss (`scripts/build_v3.py:92`) — mild
   test-window selection.
3. Elo `home_adv=50` documented as "tuned on the walk-forward season" (`features/elo.py:16`) — mild.
4. `models/v3/config.json` chosen 2026-09-27 on walk-forward only (not the holdout) — mild.
5. Injury report slot labelling differs pre/post 2024-25 (hourly vs quarter-hourly) — consistency caveat.
6. Serving injury feature uses T−60 snapshot; training uses the report set as of build time — small
   timing nuance, parity-tested elsewhere.

Findings 2–4 mean the walk-forward numbers are *mildly* optimistic (selection touched the test
window). Magnitude unknown; expected well under 1 pt. Phase 3 protocol treats this when judging
small deltas (2-SE paired rule).

## 4. T1.4 — repo test suite (tested)

`pytest tests/ -q` → **19 passed, 15 skipped**. The skips are leakage/serving-parity tests requiring
`data/processed/` artifacts, which are not committed (`data/processed/` empty; repo commits only
`data/app/`). Full pipeline rebuild is impossible in this environment because the raw source
(`stats.nba.com`) is unreachable — see Phase 2 report.

## 5. T1.5 — market baselines from free data (tested)

Source: `aaryanshah607/nba-line-sheet` `nba_odds_clean.csv` (23,609 games, 2007-10-30 → 2026-06-12,
free GitHub file; licence not explicitly read — caveat). Cross-check: `minmaxxxer/pinnacle-historical-odds`
2024-25 file (1,321 games) agrees within noise.

**Data defect found and fixed:** in the line-sheet CSV, `ML_Home`/`ML_Away` are attributed to the
*wrong* sides (raw favourite accuracy 0.320 — inverted). Validated by 2022 Finals score/venue anchors
against the parquet and by the Pinnacle file. All market numbers below use the corrected mapping
(`p_home = am2prob(ML_Away)`, i.e. away-side ML belongs to the home team). Spread column excluded
from headline numbers (sign unreliable: 34.9% vs 65.0% favourite accuracy depending on convention).

Matched subset (5,127 of 5,281 walk-forward games; date+team join):

| Model | Acc | Log-loss | Brier |
|---|---|---|---|
| Market closing line | **0.6815** | **0.6003** | **0.2066** |
| v3 (matched rows) | 0.6725 | 0.6050 | 0.2090 |
| Elo | 0.6493 | 0.6258 | 0.2182 |

Per-season market: 2021 0.680/0.605, 2022 0.662/0.629, 2023 0.693/0.581, 2024 0.692/0.586.
Pinnacle 2024-25 independent check: 0.6866 / 0.5851 / 0.2008 (regular 0.6913/0.5808/0.1989 n=1,231;
playoffs 0.6222/0.6433/0.2271 n=90).

**Headline gap: the market beats v3 by ~0.9 accuracy points and ~0.005 log-loss.** Calibration:
market overconfident on heavy favourites (0.902 predicted → 0.859 actual); v3 longshots overconfident
(0.227 → 0.189) and top bucket mildly off (0.860 → 0.846). Full 10-bucket curves in
`/work/nba-notes/tier1_out.txt`.

Known source defects (caveats): one 2022 Finals game date-shifted; last two Finals games missing;
date+team join drops ~1,475 games (no line-sheet coverage).

## 6. What this means for Phase 3 (protocol, locked here)

- Primary metric: walk-forward log-loss on 2021-22→2024-25, paired per-game 2-SE rule vs current best.
- Sealed 2025-26 holdout: **exactly one** final evaluation after all selection is frozen.
- Any candidate that jumps >~5 pts above the 68% market band is treated as a probable leak until explained.
- Rebuild gate: experiments needing the raw pipeline (feature changes) are blocked here — see Phase 2.
- Test skips (§4) mean parity is asserted by code-reading, not by running those two tests.

## 7. Experiment proposals (ranked; details in Phase 2 report)

1. **E1 calibration** (isotonic/Platt on earlier seasons' OOF → next season) — cheap, targets measured tail miscalibration.
2. **E8a v3 ⊕ market blend** at prediction level — measures complementarity; honest expectation: lands between, likely below pure market.
3. **E6 p_home derivation check** (margin+total → probability consistency) — diagnostic, free.
4. **E-subset diagnostic** — where v3 loses to the market (rest, B2B, playoffs, favourite size).
5. **E2 closing-line-as-feature** — biggest expected gain (~+1 pt) but requires pipeline rebuild (blocked; data path identified in Phase 2).
6. **E9 external ratings** (SportsDataverse adj-RAPM/SPM/BPM/WAR + DARKO) — rebuild-gated.
7. E3 recency weighting, E4 honest Elo re-tune, E5 availability sharpness, E7 playoff track, E10 officials.

*Report written once, at phase end, per brief. Sources cited inline; unlabelled external claims are **read**.*

---
*Note: this file was restored 2026-12-28 after `/shared/out` was externally cleared mid-session;
content reconstructed from session records (all tested numbers preserved verbatim).*