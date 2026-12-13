# NSE Breakout Radar

Self-updating web app: after every NSE trading day it scans all NSE equities for 16 breakout patterns
and publishes the **top 10 breakout candidates for the next session** — pattern, breakout level, entry,
stop-loss, target, expected time to target and an annotated chart with the reasons for each pick.

- Website: GitHub Pages from the repository root (`index.html`)
- Daily run: `.github/workflows/daily-scan.yml`, Monday–Friday at 18:15 IST
- `engine.py` — pattern detectors and scoring · `run_daily.py` — download, scan, write `latest.json` / `history.json`

Educational research tool, not investment advice. Patterns fail; always use a stop-loss.
