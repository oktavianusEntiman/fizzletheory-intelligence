"""Pengujian unit untuk Post-Publication Learning Engine, Report Exporter, & Telegram Notifier."""

import json
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from fizzletheory_intel.ai.agents import AIContentStrategist
from fizzletheory_intel.core.config import AppSettings, load_yaml_settings
from fizzletheory_intel.database.models import DataSource, Keyword, Topic, TopicFeature
from fizzletheory_intel.database.session import create_db_engine, get_db_session, init_database
from fizzletheory_intel.learning.post_publish import PostPublicationLearningEngine
from fizzletheory_intel.notifications.telegram_notifier import TelegramExecutiveNotifier
from fizzletheory_intel.reporting.exporter import IntelligenceReportExporter


def test_post_publish_learning_and_report_export(tmp_path) -> None:
    """Menguji siklus pelacakan pasca-publikasi, laporan MD/JSON, dan ekspor studio handoff."""
    db_file = tmp_path / "test_step8.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_database(test_engine)
    factory = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    settings = AppSettings(gemini_api_key="", domain=load_yaml_settings())

    with get_db_session(factory) as session:
        src = session.scalar(
            select(DataSource).where(DataSource.source_code == "youtube_autocomplete")
        )
        assert src is not None
        topic = Topic(
            slug="why-do-we-get-brain-freeze",
            title="Why Do We Get Brain Freeze?",
            niche_category="Human Biology",
            subtopic_cluster_label="brain / freeze",
            source_id=src.id,
        )
        session.add(topic)
        session.flush()
        topic_id = topic.id

        session.add(
            Keyword(
                topic_id=topic.id,
                keyword_text="why do we get brain freeze",
                keyword_type="primary",
                search_interest_index=82.0,
                source_id=src.id,
            )
        )
        session.add(
            TopicFeature(
                topic_id=topic.id,
                feature_set_version="v1.0",
                operation_mode="COLD_START",
                demand_potential_score=75.0,
                trend_momentum_score=60.0,
                content_relevance_score=88.0,
                competitive_attractiveness_score=68.0,
                data_reliability_score=66.7,
                overall_opportunity_score=72.4,
                confidence_level="medium",
                data_limitations_notes="COLD_START MODE",
            )
        )

    with get_db_session(factory) as session:
        strategist = AIContentStrategist(session=session, settings=settings)
        brief_info = strategist.generate_brief_for_topic(topic_id)

        learner = PostPublicationLearningEngine(session=session, settings=settings)
        learner.register_published_video(
            topic_id=topic_id,
            youtube_video_id="FT_PUB_001",
            published_title=brief_info["top_title_candidate"],
            published_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
            brief_id=brief_info["brief_id"],
            duration_seconds=562,
        )
        learner.record_channel_metric_snapshot(
            youtube_video_id="FT_PUB_001",
            video_age_days=7,
            views=18500,
            impressions=140000,
            impressions_ctr=7.8,
            average_percentage_viewed=52.4,
            subscribers_gained=420,
        )

        exporter = IntelligenceReportExporter(session=session, settings=settings)
        report_res = exporter.generate_executive_report(output_dir=tmp_path / "reports")

        assert report_res["studio_handoffs_exported"] == 1
        handoff_file = tmp_path / "reports" / "studio_handoff" / "why-do-we-get-brain-freeze.json"
        assert handoff_file.exists()

        handoff_data = json.loads(handoff_file.read_text(encoding="utf-8"))
        assert handoff_data["target_pipeline"] == "fun_science_studio"
        assert len(handoff_data["production_metadata"]["alternative_titles"]) == 5

        feedback = learner.generate_post_publish_feedback_summary()
        assert feedback["evaluated_videos"] == 1
        assert feedback["median_views"] == 18500.0
        assert feedback["readiness"]["recommended_mode"] == "COLD_START"


def test_telegram_notifier_skips_gracefully_without_token() -> None:
    """Memastikan notifier tidak error saat kredensial Telegram kosong."""
    settings = AppSettings(telegram_bot_token="", telegram_chat_id="", domain=load_yaml_settings())
    notifier = TelegramExecutiveNotifier(settings=settings)
    assert notifier.is_configured() is False
    assert notifier.send_message("Test message") is False
