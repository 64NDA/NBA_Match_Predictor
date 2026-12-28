# STATUS.md

Updated: 2026-12-28 (phase 1 COMPLETE)
Phase: 1 (audit) — DONE; starting phase 2 (methods survey)
Mode: continuous hands-off execution per user directive (2026-12-28): run phases 1-4 without waiting, verify outputs continuously, post a progress note after each step.
Current task: T2.1/T2.2 methods + feature survey → T2.3 ranking report
- Phase 1 done (2026-12-28): pipeline mapped, leakage audit verdict = NO material leakage (6 minor findings, incl. 3 instances of test-window selection → walk-forward numbers mildly inflated; sealed holdout is the honest estimate). Baselines: home 55.5% · Elo 64.8% · market 68.2%/0.600 · v3 67.1%/0.606 (walk-forward); calibration computed (v3 tails slightly off; market overconfident on heavy favs). Report: /shared/out/nba-1-audit.md. Notes: /work/nba-notes/code-audit.md.
- Subagent audit failed after 2h/99 calls ("context compression" infra error, no output) → audit redone by main agent, serially. No further delegation unless needed; local strata only per budget directive.
- Next: phase 2 survey (T2.1-T2.3) → phase 3 experiments (≤30, one change each, paired 2-SE, sealed test once at end) → phase 4 live-prediction assessment.
- T1.5 done (2026-12-28): free closing-lines data found + market baseline computed. Market ≈68.2%/0.600 beats v3 ≈67.3%/0.605 on matched games. Notes: /work/nba-notes/closing_lines_findings.md
- Budget note (user 2026-12-28): keep delegation on local strata model (free); API-provider subagents cost money — £50 total limit, check budget before delegating to paid providers. Local sub model is heavy/serial-ish — run one at a time.
Blocked: nothing yet (watch items in REVIEW.md: Q2 backfill access, Q3 closing lines)
Sealed test: 2025-26 season — NOT evaluated until end of phase 3 (see REVIEW.md Q1: repo already peeked twice).
Working notes: /work/nba-notes/ (outside the repo)