# REVIEW.md — open questions

For the user, or a stronger model to check later. Anything here labels affected results **unverified**.

## Q1 — Sealed test already peeked at (leak/protocol)
The brief requires the latest complete season (2025-26) as a sealed test, not evaluated until end of phase 3.
But `README.md` and `analysis/V3_RESULTS.md` show the 2025-26 "holdout" was already evaluated twice:
first look 67.3% · 0.594, then 69.0% · 0.591 after post-holdout bug fixes.
Options: (a) accept the contaminated holdout with an explicit caveat, (b) re-seal and wait for a later season.
Files: README.md, analysis/V3_RESULTS.md, data/app/holdout_metrics_v3.json.
Until resolved: all historical 2025-26 numbers are **unverified**.

## Q2 — Backfill access (data)
Full reproduction of player ratings may need the play-by-play backfill (~3 h, `scripts/backfill_v3.py stats`)
via nba_api; stats.nba.com blocks many cloud/datacenter IPs. Our egress IP type (WSL2 host) is untested.
Committed `data/app/` artifacts may be enough for the audit — try that first. If blocked, ask the user.

## Q3 — Closing lines (baselines)
README says closing lines (~68–70% accuracy) are the real bar, and no line data is committed.
Free sources for historical closing lines are limited. Decide whether this baseline matters; if yes, ask the user.

## Q4 — Headline numbers pending reproduction
All README headline results (67.1% · 0.606 walk-forward etc.) are **unverified** until T1.2 reproduces them.