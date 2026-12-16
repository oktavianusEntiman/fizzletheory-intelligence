"""Mesin pembelajaran pasca-publikasi dan evaluasi transisi COLD_START -> CHANNEL_LEARNING."""

from datetime import datetime, timezone
from typing import Any

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fizzletheory_intel.core.config import AppSettings, get_settings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.models import (
    ContentProject,
    MLPrediction,
    PublishedVideo,
    Topic,
    YouTubeMetric,
)

logger = get_logger(__name__)


class PostPublicationLearningEngine:
    """Mengevaluasi performa nyata video FizzleTheory dan membandingkannya dengan prediksi."""

    def __init__(self, session: Session, settings: AppSettings | None = None) -> None:
        self.session = session
        self.settings = settings or get_settings()

    def register_published_video(
        self,
        topic_id: int,
        youtube_video_id: str,
        published_title: str,
        published_at: datetime | None = None,
        brief_id: int | None = None,
        duration_seconds: int = 560,
    ) -> PublishedVideo:
        """Mendaftarkan video FizzleTheory yang baru terbit untuk pelacakan performa."""
        existing = self.session.scalar(
            select(PublishedVideo).where(PublishedVideo.youtube_video_id == youtube_video_id)
        )
        if existing is not None:
            return existing

        pub_dt = published_at or datetime.now(timezone.utc)
        project = ContentProject(
            topic_id=topic_id,
            brief_id=brief_id,
            production_status="published",
            selected_title=published_title,
            target_duration_seconds=duration_seconds,
        )
        self.session.add(project)
        self.session.flush()

        video = PublishedVideo(
            project_id=project.id,
            topic_id=topic_id,
            youtube_video_id=youtube_video_id,
            published_title=published_title,
            published_at=pub_dt,
            duration_seconds=duration_seconds,
        )
        self.session.add(video)
        topic = self.session.get(Topic, topic_id)
        if topic is not None:
            topic.status = "published"
        self.session.flush()
        return video

    def record_channel_metric_snapshot(
        self,
        youtube_video_id: str,
        video_age_days: int,
        views: int,
        snapshot_date: datetime | None = None,
        impressions: int | None = None,
        impressions_ctr: float | None = None,
        watch_time_minutes: float | None = None,
        average_view_duration_seconds: float | None = None,
        average_percentage_viewed: float | None = None,
        subscribers_gained: int = 0,
        likes: int = 0,
        comments: int = 0,
    ) -> YouTubeMetric:
        """Menyimpan snapshot metrik analitik kanal pihak pertama (7d/14d/30d)."""
        video = self.session.scalar(
            select(PublishedVideo).where(PublishedVideo.youtube_video_id == youtube_video_id)
        )
        if video is None:
            raise ValueError(f"PublishedVideo '{youtube_video_id}' tidak ditemukan.")

        metric = YouTubeMetric(
            published_video_id=video.id,
            snapshot_date=snapshot_date or datetime.now(timezone.utc),
            video_age_days=max(0, video_age_days),
            views=max(0, views),
            impressions=impressions,
            impressions_ctr=impressions_ctr,
            watch_time_minutes=watch_time_minutes,
            average_view_duration_seconds=average_view_duration_seconds,
            average_percentage_viewed=average_percentage_viewed,
            subscribers_gained=subscribers_gained,
            likes=likes,
            comments=comments,
        )
        self.session.add(metric)
        self.session.flush()
        return metric

    def evaluate_channel_learning_readiness(self) -> dict[str, Any]:
        """Memeriksa apakah kanal sudah memenuhi syarat transisi ke CHANNEL_LEARNING."""
        min_videos = int(
            getattr(self.settings.domain.channel_profile, "min_published_videos_for_learning", 10)
        )
        published_count = int(
            self.session.scalar(select(func.count(PublishedVideo.id))) or 0
        )

        videos_with_metrics = int(
            self.session.scalar(
                select(func.count(func.distinct(YouTubeMetric.published_video_id)))
            )
            or 0
        )

        ready_for_learning = videos_with_metrics >= min_videos
        recommended_mode = "CHANNEL_LEARNING" if ready_for_learning else "COLD_START"

        return {
            "current_configured_mode": self.settings.operation_mode,
            "recommended_mode": recommended_mode,
            "published_videos_total": published_count,
            "videos_with_analytics_snapshots": videos_with_metrics,
            "required_minimum_videos": min_videos,
            "is_ready_for_channel_learning": ready_for_learning,
        }

    def generate_post_publish_feedback_summary(self) -> dict[str, Any]:
        """Membandingkan hasil aktual video terbitan dengan skor prediksi awal."""
        readiness = self.evaluate_channel_learning_readiness()
        videos = self.session.scalars(select(PublishedVideo)).all()
        if not videos:
            return {
                "readiness": readiness,
                "evaluated_videos": 0,
                "median_views": None,
                "median_ctr": None,
                "median_retention_pct": None,
                "prediction_alignment_notes": [
                    "Belum ada video FizzleTheory terbitan yang tercatat di published_videos."
                ],
            }

        latest_views: list[int] = []
        latest_ctrs: list[float] = []
        latest_retentions: list[float] = []
        video_comparisons: list[dict[str, Any]] = []

        for vid in videos:
            latest_metric = self.session.scalar(
                select(YouTubeMetric)
                .where(YouTubeMetric.published_video_id == vid.id)
                .order_by(YouTubeMetric.snapshot_date.desc())
            )
            if latest_metric is None:
                continue

            latest_views.append(latest_metric.views)
            if latest_metric.impressions_ctr is not None:
                latest_ctrs.append(latest_metric.impressions_ctr)
            if latest_metric.average_percentage_viewed is not None:
                latest_retentions.append(latest_metric.average_percentage_viewed)

            pred = self.session.scalar(
                select(MLPrediction)
                .where(MLPrediction.topic_id == vid.topic_id)
                .order_by(MLPrediction.predicted_at.desc())
            )
            video_comparisons.append(
                {
                    "youtube_video_id": vid.youtube_video_id,
                    "title": vid.published_title,
                    "video_age_days": latest_metric.video_age_days,
                    "actual_views": latest_metric.views,
                    "actual_ctr": latest_metric.impressions_ctr,
                    "actual_retention_pct": latest_metric.average_percentage_viewed,
                    "initial_opportunity_score": pred.predicted_value if pred else None,
                }
            )

        return {
            "readiness": readiness,
            "evaluated_videos": len(video_comparisons),
            "median_views": round(float(np.median(latest_views)), 1) if latest_views else None,
            "median_ctr": round(float(np.median(latest_ctrs)), 2) if latest_ctrs else None,
            "median_retention_pct": (
                round(float(np.median(latest_retentions)), 2) if latest_retentions else None
            ),
            "video_comparisons": video_comparisons,
        }
