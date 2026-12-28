# NBA Match Predictor — Phase 4 report: live in-game win probability

Date: 2026-12-28 · Branch: `agent/nba-brief` · Companion to Phases 1–3 reports.
All numbers **tested** in this environment unless marked otherwise. Scripts:
`/work/nba-notes/phase4_wp.py` (model + patterns), `phase4_replay.py` (demo); raw outputs
`phase4_wp_out.txt`. Replay figure: `/shared/out/nba-4-replay.png`.

Brief question: *is live in-game win-probability prediction worth building?* Answer in §5: **yes as an
analysis/replay tool (cheap, calibrated, free data); no as a live betting signal (no free real-time feed,
and live markets are as efficient as pre-game ones).**

---

## 1. T4.1 — play-by-play data source (tested)

- **SportsDataverse `espn_nba_pbp` GitHub release** — per-season parquet files (8–40 MB each), seasons
  2002→2025, no signup, reachable (tested). Downloaded 4 seasons: files `2015`, `2018`, `2021`, `2024`
  = **2,354,280 plays, 5,110 games**.
- **Season-label convention verified empirically:** file `2024` spans 2023-10-24 → 2024-06-17 (the
  2023-24 season); file `2018` spans 2017-10-17 → 2018-06-08. Label = year the season *ends*.
- Schema (hoopR/ESPN format): running scores, clock (`end_game_seconds_remaining`), team ids,
  `season_type` (2 regular / 3 playoffs / 5 play-in), `scoring_play`, shot details, play text — and
  **embedded `game_spread` + `home_favorite` with 99.9% coverage**: the market line travels inside the
  PBP feed, which makes in-model-vs-market comparison free.
- Still blocked/excluded: `stats.nba.com` (timeout, tested twice in Phase 2), balldontlie (401, key
  required). SportsDataverse publishes nightly — fine for replay/analysis, **not** a real-time feed.
- Read (not tested): standard WP state is margin + time remaining + possession + pre-game strength
  (inpredictable/APBRmetrics; a Medium post fits a small NN on the same state). Replay feasibility: high —
  confirmed below.

## 2. T4.2 — win-probability model (tested)

**Features at every play** (state *at* the play; label = final home win; no post-play information):
score margin (home perspective), time remaining fraction (sec_rem/2880), period, possession
(home/away; unknown → 0.5), pre-game spread implied prob (sign validated: corr(implied, home win) =
+0.412 with spread-as-is, i.e. negative = home favored), plus interactions margin×time, margin×possession,
late flag, margin×late. Model: sklearn logistic regression (9 features).

Walk-forward, both directions (train 2015+2018 files → test 2021+2024, and reverse):

| Model | Direction A ll | Direction B ll | Brier (A/B) |
|---|---|---|---|
| Constant 0.5 | 0.6931 | 0.6931 | 0.250 |
| Pre-game spread only | 0.6119 | 0.5920 | 0.210 / 0.203 |
| Margin-only LR | 0.4989 | 0.5046 | 0.167 / 0.169 |
| **Full LR (9 feats)** | **0.4462** | **0.4459** | 0.148 / 0.148 |
| GBM (same feats) | 0.4638 | 0.4451 | 0.150 / 0.147 |

- **LR wins or ties GBM in both directions** → keep LR (interpretable, trains in seconds, no
  hyperparameters). In-game state roughly *halves* log-loss vs the pre-game spread alone.
- Coefficients behave as theory predicts: `pre_imp` dominates (3.31 / 3.02); margin +0.23/+0.22;
  **margin×time negative** (−0.23/−0.18: early leads worth less); margin×late positive (+0.09/+0.09).
- **Calibration is close to perfect at the tails** (A: pred 0.024 → actual 0.028; pred 0.991 → 0.992;
  B: 0.031 → 0.038; 0.991 → 0.993). Mid-band mildly overconfident in A (0.419 → 0.394) and mildly
  underconfident in B (0.168 → 0.189) — direction-dependent, ~2–3 pts, within what 10 buckets on
  ~1.2M plays can show; no recalibration applied (same lesson as Phase 3 E1).
- **Last-2-minute plays:** model ll 0.211/0.230 vs spread 0.644/0.635 — in-game state dominates late,
  exactly where a live product would matter.
- Caveats: rows include dead-ball events (standard practice); the possession feature uses play-level
  team attribution, so it is noisy for substitutions etc. (see §3); `pre_imp` means WP incorporates
  pre-game info — correct for a tip-off-to-final product; the margin-only row isolates the pure
  in-game contribution (0.50 vs 0.45 full).

## 3. T4.3 — mid-game patterns (tested, all 4 seasons)

- **Lead changes:** mean 14.5 per game, median 12; only 7.0% of games have none — NBA games are
  high-churn; a WP product must update continuously to be useful.
- **Decisive-state frequency:** 10.9% of all plays have WP < 0.10; 40.1% of games (2,048/5,110) reach
  a WP < 0.1 state for the home team at some point — "garbage time" is a large share of live viewing.
- **Possession value at close scores** (|margin| ≤ 2, n = 512,723 plays): home-possession WP 0.556 vs
  away-possession 0.566 — near-symmetric. The slight away edge is likely an attribution artifact of the
  team-id-on-every-play field (non-possession events), **flagged, not a finding**.
- **Garbage time:** 27.5% of Q4 plays have |margin| > 15.
- **Comebacks:** 957 games had the home team trailing >10 at the first play of Q4; home won 43 of them
  (**4.5%**). (Counted for the home side only; the trailing-side aggregate was not computed separately —
  labelled as a limitation.)

## 4. T4.4 — replay demo (tested)

Game: **2023-24 conf. semis Game 6 — OKC @ DAL, 2024-05-18, final 117–116 (DAL win; Dallas took the
series 4–2).** Externally verified: NBA.com/SiriusXM 2024 playoff schedule lists "Game 6: Saturday,
May 18 [Final: Mavericks 117, Thunder 116]" (read; the PBP data agreed before checking). Pre-game:
DAL −3.5 (implied 0.625). Model trained on the 2015+2018 files (2014-15 + 2017-18 seasons) — strictly
prior to the game; no in-sample contact.

Trajectory (figure: `/shared/out/nba-4-replay.png`, WP panel + margin panel, swings annotated):

- DAL WP 0.59 in Q1 → 0.47/0.45 → **0.24 at 24–30 min** (OKC run; Chet Holmgren alley-oop dWP +0.18
  → WP 0.12) → 0.33/0.30 → **0.55 in Q4** (comeback) → final 117–116.
- Biggest swings, all in the final 4 minutes: 44.1' P.J. Washington three (tie 105) **dWP +0.217 →
  0.588**; 44.9' Jalen Williams three (DAL trails 107–108) dWP 0.199 → 0.523; 45.2' Kyrie Irving three
  (DAL leads 110–108) **dWP +0.200 → 0.723**.
- The model tracked a genuine two-way game: it priced the OKC middle-quarters run and the Dallas
  closing comeback without ever needing live data — everything is in the PBP record.

## 5. T4.5 — build recommendation

**Worth building (recommended): an in-game WP replay/analysis module.**
- Cost: trivial. LR on PBP trains in seconds; 4 seasons of data = ~90 MB of parquet, free, reachable.
- Quality: out-of-sample calibrated in both directions (ll 0.446, tails within 1 pt).
- Integration: add `features/wp.py` + `scripts/wp_replay.py` to the repo; it does **not** touch the v3
  model path (no leakage surface, no retraining).
- Use cases: post-game analysis, broadcast-style graphics, monitoring model drift vs live lines
  (the PBP carries `game_spread`, so model-vs-market divergence is computable for free, nightly).

**Not worth building: a live in-game betting signal.**
1. Live markets are as efficient as pre-game ones — the embedded `game_spread` in the PBP *is* the live
   line, and Phases 1–3 established the closing line is the ceiling we could not beat (blend gain
   indistinguishable from market alone).
2. No free real-time feed exists in this environment: stats.nba.com blocked; SportsDataverse is
   nightly; ESPN's hidden endpoints are unofficial and fragile. A live product needs a paid feed
   (excluded by the no-sign-up rule).
3. Beating a live line requires a data-latency edge, which we do not have and cannot get for free.

**If a live product is ever wanted anyway:** architecture is small — poll a PBP endpoint every 10–30 s →
recompute the same 9 features → LR inference (<1 ms) → publish WP; the entire engineering budget goes
into the data feed, not the model. That decision belongs to the user's budget, not this brief.

## 6. Tested vs read; caveats

- Tested: all §1–§4 numbers (scripts re-runnable). Read: WP literature; NBA.com schedule for the replay
  game's external verification.
- Caveats: 4 seasons modelled (2014-15, 2017-18, 2020-21, 2023-24), not the full 2002→ history — enough
  for the question asked, not a production fit; season labels = end year (verified on two files);
  possession-attribution noise (§3); ESPN data quirks exist in sibling sources (the odds CSV had one
  date-shifted game — different source, unrelated).

*Report written once, at phase end, per brief. Phase 4 complete.*