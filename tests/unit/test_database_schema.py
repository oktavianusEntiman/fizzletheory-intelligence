"""Pengujian unit untuk konfigurasi inti dan skema database relasional."""

from datetime import datetime, timezone

import pytest
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from fizzletheory_intel.core.config import AppSettings, OpportunityWeightsConfig, load_yaml_settings
from fizzletheory_intel.database.models import (
    CompetitorChannel,
    CompetitorVideo,
    DataSource,
    Topic,
)
from fizzletheory_intel.database.session import create_db_engine, get_db_session, init_database

EXPECTED_TABLES = {
    "ai_usage_logs",
    "competitor_channels",
    "competitor_videos",
    "content_briefs",
    "content_projects",
    "data_sources",
    "generated_titles",
    "ingestion_logs",
    "keywords",
    "ml_predictions",
    "model_evaluations",
    "model_registry",
    "published_videos",
    "search_trends",
    "topic_features",
    "topics",
    "youtube_metrics",
}


def test_yaml_settings_and_free_only_guard() -> None:
    """Memastikan YAML termuat benar dan model berbayar diblokir di FREE_ONLY_MODE."""
    domain_cfg = load_yaml_settings()
    settings = AppSettings(free_only_mode=True, domain=domain_cfg)

    assert settings.domain.channel_profile.name == "FizzleTheory"
    assert settings.validate_model_allowed("gemini-2.5-flash") is True
    assert settings.validate_model_allowed("gemini-2.5-flash-lite") is True
    assert settings.validate_model_allowed("gemini-2.5-pro") is False
    assert settings.validate_model_allowed("veo-2.0") is False


def test_opportunity_weights_must_sum_to_one() -> None:
    """Memastikan validator menolak bobot skor peluang yang tidak berjumlah 1.0."""
    with pytest.raises(ValueError, match="harus 1.0"):
        OpportunityWeightsConfig(
            demand_potential=0.50,
            trend_momentum=0.50,
            content_relevance=0.20,
            competitive_attractiveness=0.15,
            data_reliability=0.15,
        )


def test_database_schema_and_historical_snapshots(tmp_path) -> None:
    """Memverifikasi pembentukan 17 tabel, FK constraint, dan snapshot historis."""
    db_file = tmp_path / "test_fizzletheory.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_database(test_engine)

    inspector = inspect(test_engine)
    created_tables = set(inspector.get_table_names())
    assert EXPECTED_TABLES.issubset(created_tables)

    factory = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    with get_db_session(factory) as session:
        yt_source = session.scalar(
            select(DataSource).where(DataSource.source_code == "youtube_data_api_v3")
        )
        assert yt_source is not None

        topic = Topic(
            slug="why-do-we-get-brain-freeze",
            title="Why Do We Get Brain Freeze?",
            niche_category="Human Biology",
            source_id=yt_source.id,
        )
        session.add(topic)
        session.flush()

        channel = CompetitorChannel(
            youtube_channel_id="UC_TEST_SCIENCE_01",
            channel_title="Test Science Channel",
            subscriber_count=250000,
            source_id=yt_source.id,
        )
        session.add(channel)
        session.flush()

        snap_1 = CompetitorVideo(
            youtube_video_id="VID_TEST_001",
            channel_id=channel.id,
            topic_id=topic.id,
            title="The Science of Brain Freeze",
            published_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
            view_count=10000,
            original_url="https://www.youtube.com/watch?v=VID_TEST_001",
            source_id=yt_source.id,
        )
        snap_2 = CompetitorVideo(
            youtube_video_id="VID_TEST_001",
            channel_id=channel.id,
            topic_id=topic.id,
            title="The Science of Brain Freeze",
            published_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
            view_count=25000,
            original_url="https://www.youtube.com/watch?v=VID_TEST_001",
            source_id=yt_source.id,
        )
        session.add_all([snap_1, snap_2])

    with get_db_session(factory) as session:
        snapshots = session.scalars(
            select(CompetitorVideo).where(CompetitorVideo.youtube_video_id == "VID_TEST_001")
        ).all()
        assert len(snapshots) == 2
        assert {s.view_count for s in snapshots} == {10000, 25000}

    with pytest.raises(IntegrityError):
        with get_db_session(factory) as session:
            bad_video = CompetitorVideo(
                youtube_video_id="VID_BAD_FK",
                topic_id=999999,
                title="Invalid FK Video",
                published_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
                view_count=100,
                original_url="https://www.youtube.com/watch?v=VID_BAD_FK",
            )
            session.add(bad_video)
