"""Orkestrator CLI End-to-End: Ingestion -> ML & Scoring -> AI & SEO -> Report & Handoff."""

import argparse

from fizzletheory_intel.ai.agents import AIContentStrategist
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.session import engine, get_db_session, init_database
from fizzletheory_intel.ingestion.pipeline import IngestionPipeline
from fizzletheory_intel.ml.pipeline import IntelligenceMLPipeline
from fizzletheory_intel.notifications.telegram_notifier import TelegramExecutiveNotifier
from fizzletheory_intel.reporting.exporter import IntelligenceReportExporter

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Jalankan seluruh pipeline FizzleTheory Intelligence.")
    parser.add_argument("--skip-trends", action="store_true", help="Lewati Google Trends.")
    parser.add_argument("--skip-youtube-api", action="store_true", help="Lewati YouTube Data API v3.")
    parser.add_argument("--top-n", type=int, default=3, help="Jumlah Content Brief teratas.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    init_database(engine)

    with get_db_session() as session:
        # 1. Ingestion
        ing_pipeline = IngestionPipeline(session=session)
        ing_summary = ing_pipeline.run_all(
            enable_trends=not args.skip_trends,
            enable_youtube_api=not args.skip_youtube_api,
        )
        logger.info("Stage 1 (Ingestion) selesai: %s", ing_summary)

        # 2. Feature Engineering, Opportunity Scoring & ML
        ml_pipeline = IntelligenceMLPipeline(session=session)
        ml_summary = ml_pipeline.run()
        logger.info("Stage 2 (ML & Scoring) selesai: %s", ml_summary)

        # 3. AI Content Strategist & SEO Optimization
        strategist = AIContentStrategist(session=session)
        briefs = strategist.generate_top_briefs(top_n=args.top_n)
        logger.info("Stage 3 (AI & SEO Strategy) selesai: %d briefs dibuat.", len(briefs))

        # 4. Executive Report & Studio Handoff Export
        exporter = IntelligenceReportExporter(session=session)
        report_summary = exporter.generate_executive_report()
        top_topics = exporter._collect_top_topics_data(limit=3)
        logger.info("Stage 4 (Reporting & Handoff) selesai: %s", report_summary)

        # 5. Telegram Notification (opsional jika kredensial tersedia)
        notifier = TelegramExecutiveNotifier()
        msg = notifier.format_executive_message(report_summary, top_topics)
        notifier.send_message(msg)


if __name__ == "__main__":
    main()
