# FizzleTheory Intelligence

Autonomous YouTube SEO, Topic Discovery, Trend Intelligence, Opportunity Scoring, and Content Strategy Platform built for **FizzleTheory** (US English 2D animated popular science channel).

## Architectural Guarantees
- **100% FREE_ONLY_MODE:** Runs exclusively on free-tier APIs (YouTube Autocomplete, Google Trends, YouTube Data API v3 with strict daily quota guard, and Gemini free-tier models with automatic deterministic fallback).
- **Zero-Fabrication & Cold-Start Safe:** Operates transparently in COLD_START mode using public market proxies until at least 10 published channel videos with analytics snapshots unlock CHANNEL_LEARNING.
- **ML vs. AI Separation:** All numerical scoring, clustering, and chronological predictions run deterministically in Python/Scikit-Learn/LightGBM; Gemini agents synthesize structured briefs strictly grounded in database evidence.
- **Direct Production Bridge:** Exports standardized JSON packages (reports/studio_handoff/<slug>.json) ready for consumption by fun_science_studio.

## Quick Start (Local)

1. Activate virtual environment: .\.venv\Scripts\Activate.ps1
2. Configure local environment variables: Copy-Item .env.example .env
3. Run full end-to-end pipeline: python scripts/run_full_pipeline.py --top-n 3
4. Run quality checks and unit tests: ruff check src tests scripts && pytest

## CLI Entrypoints
| Command | Purpose |
|---|---|
| python scripts/run_ingestion.py | Collect keywords, Google Trends series, and public YouTube competitor snapshots |
| python scripts/run_ml_pipeline.py | Clean snapshots, engineer topic features, score opportunities (0-100), and train/evaluate ML models |
| python scripts/run_ai_strategy.py --top-n 3 | Run the 4 independent AI agents + SEO engine to generate ContentBrief & 5 GeneratedTitle candidates |
| python scripts/run_full_pipeline.py --top-n 3 | Execute Ingestion -> ML/Scoring -> AI/SEO -> Markdown/JSON Reports -> Studio Handoff -> Telegram Summary |

## GitHub Actions & Secrets
Configure the following optional repository secrets under **Settings > Secrets and variables > Actions**:
- GEMINI_API_KEY (Free tier from Google AI Studio; falls back cleanly to deterministic engine if omitted)
- YOUTUBE_API_KEY (Google Cloud Console YouTube Data API v3 free quota)
- TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID (Optional executive summary notifications)
