# STATUS.md

Updated: 2026-12-28 (ALL PHASES 1-4 COMPLETE — brief closed)
Phase: done
Mode: continuous hands-off execution per user directive (2026-12-28): run phases 1-4 without waiting, verify outputs continuously, post a progress note after each step.
Current task: none — brief complete. Final state: primary model stays v3; market closing line remains the benchmark; WP replay module recommended (not built into v3 path).
- Phase 4 done (2026-12-28): in-game WP from SportsDataverse PBP (4 seasons, 2.35M plays, 5,110 games). LR on 9 state features: walk-forward ll 0.446 both directions vs 0.693 constant / 0.61 spread-only / 0.50 margin-only; calibrated at tails; GBM no better. Replay demo: 2023-24 conf semis G6 (DAL 117-116 OKC, externally verified) tracked 0.59→0.24→0.55. Recommendation: build as replay/analysis tool; NOT as live betting signal (no free real-time feed; live lines efficient). Report: /shared/out/nba-4-live.md.
- NOTE (2026-12-28): host process cleared /shared/out twice mid-session (reports + PNG vanished ~18:40 and ~18:55; git-courier files rewritten each time). Durable copies now in repo `reports/` (pushed via courier PR #2) and /work/nba-notes/reports/. nba-1/nba-3 restored from session records after loss.
- Phase 3 done: E1 calibration REJECTED; E6 derivation sound; E8a blend KEPT as variant (2.3 SE vs v3, ≈ market alone); gap diffuse; NO REBUILD (evidenced honest no-improvement). Sealed test ONCE (n=553): blend 0.6218 ≤ mkt 0.6239 < v3 0.6310, within noise. Report: /shared/out/nba-3-experiments.md. PHASE 3 CLOSED.
- T1.5 done (2026-12-28): free closing-lines data found + market baseline computed. Market ≈68.2%/0.600 beats v3 ≈67.3%/0.605 on matched games. Notes: /work/nba-notes/closing_lines_findings.md
- Budget note (user 2026-12-28): keep delegation on local strata model (free); API-provider subagents cost money — £50 total limit, check budget before delegating to paid providers. Local sub model is heavy/serial-ish — run one at a time.
Blocked: nothing yet (REVIEW.md Q2 resolved: stats.nba.com blocked, SportsDataverse works)
Sealed test: 2025-26 season — NOT evaluated until end of phase 3 (see REVIEW.md Q1: repo already peeked twice).
Working notes: /work/nba-notes/ (outside the repo)