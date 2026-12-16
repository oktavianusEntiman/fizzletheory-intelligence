"""Pengujian unit untuk Feature Engineering, Opportunity Scoring, Clustering, dan LightGBM."""

from datetime import datetime, timedelta, timezone

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from fizzletheory_intel.core.config import AppSettings, load_yaml_settings
from fizzletheory_intel.database.models import (
    CompetitorVideo,
    DataSource,
    Keyword,
    MLPrediction,
    ModelRegistry,
    SearchTrend,
    Topic,
    TopicFeature,
)
from fizzletheory_intel.database.session import create_db_engine, get_db_session, init_database
from fizzletheory_intel.ml.pipeline import IntelligenceMLPipeline
from fizzletheory_intel.ml.predictors import VideoIntelligenceMLSuite


def test_ml_pipeline_end_to_end_cold_start(tmp_path) -> None:
    """Menguji seluruh alur pemrosesan, clustering, scoring, dan ML pada data sintetis."""
    db_file = tmp_path / "test_ml.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_database(test_engine)
    factory = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    settings = AppSettings(operation_mode="COLD_START", domain=load_yaml_settings())

    base_dt = datetime(2026, 9, 1, tzinfo=timezone.utc)
    with get_db_session(factory) as session:
        yt_src = session.scalar(
            select(DataSource).where(DataSource.source_code == "youtube_data_api_v3")
        )
        assert yt_src is not None

        topics_data = [
            ("why-do-we-get-brain-freeze", "Why Do We Get Brain Freeze?", "Human Biology"),
            ("quantum-tunneling-explained", "Quantum Tunneling Explained", "Physics"),
            ("why-time-feels-faster-as-we-age", "Why Time Feels Faster As We Age", "Psychology"),
            ("how-bees-navigate-earth", "How Bees Navigate Earth", "Fun Science"),
        ]
        created_topics = []
        for slug, title, niche in topics_data:
            t = Topic(slug=slug, title=title, niche_category=niche, source_id=yt_src.id)
            session.add(t)
            session.flush()
            created_topics.append(t)

            session.add(
                Keyword(
                    topic_id=t.id,
                    keyword_text=title.lower(),
                    keyword_type="primary",
                    search_interest_index=75.0,
                    source_id=yt_src.id,
                )
            )
            for week in range(10):
                session.add(
                    SearchTrend(
                        keyword_text=title.lower(),
                        trend_date=base_dt + timedelta(days=week * 7),
                        interest_score=40.0 + (week * 3.5),
                        source_id=yt_src.id,
                    )
                )

        # Tambahkan 25 sampel video kompetitor dengan variasi performa tinggi & rendah di tiap periode
        for i in range(25):
            target_topic = created_topics[i % len(created_topics)]
            is_hit = i % 2 == 0
            views = (220000 + (i * 5000)) if is_hit else (12000 + (i * 500))
            session.add(
                CompetitorVideo(
                    youtube_video_id=f"ML_VID_{i:03d}",
                    topic_id=target_topic.id,
                    title=f"{target_topic.title} Part {i}?" if is_hit else f"{target_topic.title} Note {i}",
                    duration_seconds=540 + (i % 4) * 60,
                    published_at=base_dt + timedelta(days=i * 3),
                    view_count=views,
                    views_per_day_proxy=round(views / 30.0, 2),
                    original_url=f"https://www.youtube.com/watch?v=ML_VID_{i:03d}",
                    source_id=yt_src.id,
                )
            )

    with get_db_session(factory) as session:
        pipeline = IntelligenceMLPipeline(session=session, settings=settings)
        summary = pipeline.run()

        assert summary["status"] == "success"
        assert summary["topics_processed"] == 4
        assert summary["opportunity_clf_status"] == "trained"
        assert summary["views_reg_status"] == "trained"

    with get_db_session(factory) as session:
        features = session.scalars(select(TopicFeature)).all()
        preds = session.scalars(select(MLPrediction)).all()
        models = session.scalars(select(ModelRegistry)).all()

        assert len(features) == 4
        assert all(0.0 <= f.overall_opportunity_score <= 100.0 for f in features)
        assert all(f.confidence_level == "high" for f in features)
        assert len(preds) == 4
        assert len(models) >= 3


def test_ml_suite_handles_small_cold_start_gracefully() -> None:
    """Memastikan ML Suite tidak memaksakan model kompleks jika sampel di bawah ambang batas."""
    suite = VideoIntelligenceMLSuite(random_seed=42)
    small_df = pd.DataFrame(
        [
            {
                "youtube_video_id": "V1",
                "title": "Short Sample?",
                "duration_seconds": 500,
                "age_days": 10.0,
                "published_at": datetime(2026, 11, 1, tzinfo=timezone.utc),
                "view_count": 5000,
                "views_per_day_proxy": 500.0,
            }
        ]
    )
    res = suite.train_and_evaluate_opportunity_classifier(small_df)
    assert res["status"] == "insufficient_samples"
    assert res["beats_baseline"] is False
