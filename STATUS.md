# STATUS.md

Updated: 2026-12-28 (phases 1-3 COMPLETE; phase 4 starting)
Phase: 4 (live in-game prediction)
Mode: continuous hands-off execution per user directive (2026-12-28): run phases 1-4 without waiting, verify outputs continuously, post a progress note after each step.
Current task: T4.1-T4.5 live in-game win-probability survey, model, replay demo, recommendation
- Phase 2 done (2026-12-28): survey + ranking → /shared/out/nba-2-methods.md. KEY GATE (tested): stats.nba.com times out here → model-fit experiments are rebuild-gated (SportsDataverse releases verified working as free alternative: box scores 1994→, PBP 2002→, player-impact ratings 1997→ downloaded OK). Post-hoc experiments run on committed parquet. REVIEW.md Q2/Q3/Q4 resolved.
- Phase 1 done (2026-12-28): leakage verdict = NO material leakage (6 minor findings); baselines home 55.5% · Elo 64.8% · market 68.2%/0.600 · v3 67.1%/0.606; report /shared/out/nba-1-audit.md.
- Subagent audit failed after 2h/99 calls ("context compression" infra error, no output) → audit redone by main agent, serially. No further delegation unless needed; local strata only per budget directive.
- Phase 3 done: E1 calibration REJECTED; E6 derivation sound; E8a blend KEPT as variant (2.3 SE vs v3, ≈ market alone); gap diffuse; NO REBUILD (evidenced honest no-improvement). Sealed test ONCE (n=553): blend 0.6218 ≤ mkt 0.6239 < v3 0.6310, within noise. Report: /shared/out/nba-3-experiments.md. PHASE 3 CLOSED.
- T1.5 done (2026-12-28): free closing-lines data found + market baseline computed. Market ≈68.2%/0.600 beats v3 ≈67.3%/0.605 on matched games. Notes: /work/nba-notes/closing_lines_findings.md
- Budget note (user 2026-12-28): keep delegation on local strata model (free); API-provider subagents cost money — £50 total limit, check budget before delegating to paid providers. Local sub model is heavy/serial-ish — run one at a time.
Blocked: nothing yet (REVIEW.md Q2 resolved: stats.nba.com blocked, SportsDataverse works)
Sealed test: 2025-26 season — NOT evaluated until end of phase 3 (see REVIEW.md Q1: repo already peeked twice).
Working notes: /work/nba-notes/ (outside the repo)