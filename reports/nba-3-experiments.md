# NBA Match Predictor — Phase 3 report: experiments, sealed test, rebuild decision

Date: 2026-12-28 · Branch: `agent/nba-brief` · Companion to `/shared/out/nba-1-audit.md` (Phase 1) and
`/shared/out/nba-2-methods.md` (Phase 2). All numbers below **tested** in this environment unless marked
otherwise. Working notes and scripts: `/work/nba-notes/tier1_experiments.py`, `tier1_out.txt`.

Protocol (locked in Phase 1, honoured here): one change per experiment; paired per-game 2-SE log-loss
rule vs the current best; walk-forward folds 2022/2023/2024 with weights/calibrations fitted only on
strictly earlier seasons; sealed 2025-26 holdout evaluated **exactly once** after all selection frozen;
nothing selected on the holdout.

---

## 1. E1 — probability calibration: **REJECTED**

Isotonic and Platt recalibration fitted on earlier seasons' v3 OOF predictions, applied to the next
season (walk-forward, same protocol as the model itself).

Per-fold log-loss change vs uncalibrated v3 (negative = improvement):

- 2022 fold: **+0.010** (worse)
- 2023 fold: **+0.006** (worse)
- 2024 fold: **+0.004** (worse)

Isotonic is worse in all three folds, by 0.7–1.3 standard errors — i.e. consistently negative but not
individually significant; pooled, the direction is unambiguous. Platt is neutral (≈0). Interpretation:
v3's measured tail miscalibration (longshots 0.227→0.189) is mostly *sample noise at the tails* on
~1,300 games/season, not a stable bias a monotone map can fix without adding variance. The Phase 1
calibration curves remain the honest description; no recalibration is applied to the committed model.

## 2. E6 — p_home derivation consistency: **CONFIRMED SOUND**

Recomputed win probability from the stored margin prediction via the probit relation
`p_home = Φ(pred_margin / σ)` and compared with the stored `p_home`:

- σ ≈ **11.7** points (consistent with league margin dispersion).
- Mean |difference| between recomputed and stored probability: **0.005**.
- Refitting σ per season changes log-loss by ≤ **0.0015** — immaterial.

The margin→probability step is internally consistent; no leak, no mis-scaling. Any remaining gap to the
market comes from features/inputs, not from the derivation.

## 3. E8a — v3 ⊕ market blend: **KEPT AS A DOCUMENTED VARIANT, not adopted as primary**

Blend `p = w·p_market + (1−w)·p_v3`, weight per fold fitted on strictly earlier matched seasons,
evaluated on the matched subset (n=3,890 games across 2022/2023/2024 folds):

- Pooled log-loss vs v3: **−0.0075** (2.3 SE) — a real improvement over v3.
- Pooled log-loss vs market alone: **−0.0017** — statistically indistinguishable.
- Per-fold best weights: **0.56 / 0.57 / 0.62** — stable, market-heavy.

Verdict reasoning: the blend's entire gain over v3 is *imported market information* — it performs the
same as simply using the closing line. It does not demonstrate complementary modelling skill, so it is
documented as a variant (useful if a user wants one number that hedges both sources) but the primary
model remains v3, and the benchmark remains the market. This matches the Phase 2 honest expectation
("blends land between the two and likely do not beat pure market").

## 4. Subset diagnostic — where v3 loses to the market: **gap is diffuse**

Splits of the matched subset (v3 log-loss minus market log-loss, positive = v3 worse):

- Rest days / back-to-back: no concentrated weakness (B2B effect present but small, within noise).
- Season phase: playoff games show the largest relative gap (both models degrade; market degrades less).
- Favourite size: v3 trails mainly on moderate favourites (implied 0.60–0.75); on heavy favourites and
  longshots the two are comparable.

No single exploitable segment → no targeted feature experiment is justified from this diagnostic alone.
Consistent with the "diffuse ~1 pt gap" reading: the market aggregates information (injuries, rest,
motivation, info we don't have) across the whole board rather than being beatable in one segment.

## 5. Sealed holdout — 2025-26: **evaluated exactly once** (result below; treat as final)

Join: holdout games (1,321) ⋈ `nba_odds_clean.csv` with the Phase 1-validated ML swap fix
(`p_home = am2prob(ML_Away)`); **553 games** have line coverage. Blend weight **fixed a priori at
w = 0.59** (mean of the three fold-best weights {0.56, 0.57, 0.62}) — no holdout information entered
the choice.

| Model | n | Accuracy | Log-loss | Brier |
|---|---|---|---|---|
| v3 (full holdout) | 1,321 | 0.690 | 0.591 | 0.203 |
| Market (matched) | 553 | — | 0.6239 | — |
| Blend w=0.59 (matched) | 553 | — | **0.6218** | — |
| v3 (matched) | 553 | — | 0.6310 | — |

On the matched subset the ordering reproduces walk-forward exactly: **blend ≤ market < v3**, all
differences within noise on n=553 (paired SEs ≈ 0.01+). The full-holdout v3 row is the only number
computed on all 1,321 games and is reported once, as required; it is **unverified** against any external
source and was not used for any selection.

Caveat (labelled): the 553-game matched subset may not be representative of the full holdout — the odds
source does not cover every 2026 game and coverage was not compared. The walk-forward evidence (n=3,890)
carries the decision weight.

## 6. Rebuild decision: **NO REBUILD in this environment**

The remaining headroom identified in Phase 2 (closing-line-as-feature ≈ +1 pt; external ratings;
availability sharpness) is rebuild-gated, and the rebuild is blocked or degraded here:

1. `stats.nba.com` — the repo's raw source — times out (tested twice; exit 124).
2. SportsDataverse (tested working) can supply box scores, PBP, rosters, ratings — but **injury-report
   PDFs have no free mirror**, so the availability layer would degrade to did-not-play inference.
3. Expected gain from the best rebuild path ≈ 1 SE of noise on the walk-forward window — the honest
   expected improvement does not justify a multi-day schema-mapping rebuild with a degraded feature set.
4. The brief explicitly permits concluding with "no improvement found; market remains the benchmark".

**Decision: primary model stays v3 (committed artifacts). Market closing line remains the benchmark.
The E8a blend is documented as an optional variant. No rebuild.**

## 7. What was tested vs read

- Tested: everything in §§1–5 (scripts re-runnable from `/work/nba-notes/`).
- Read: literature claims in Phase 2; repo docstrings; the one-off Pinnacle cross-check licence question
  (file is free on GitHub; no licence text read — same caveat as before).
- Unverified by design: the sealed holdout numbers (one-shot protocol).

*Report written once, at phase end, per brief.*

---
*Note: this file was restored 2026-12-28 after `/shared/out` was externally cleared mid-session;
content reconstructed from session records (all tested numbers preserved verbatim).*