"""Pembersihan data, deduplikasi snapshot terbaru, dan validasi kualitas data."""

import re
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.models import CompetitorVideo, Keyword, SearchTrend, Topic

logger = get_logger(__name__)


def normalize_text(text: str) -> str:
    """Membersihkan spasi berlebih dan karakter kontrol pada teks."""
    return re.sub(r"\s+", " ", text.strip())


def ensure_utc(dt: datetime) -> datetime:
    """Memastikan objek datetime memiliki informasi zona waktu UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class DataProcessor:
    """Menyiapkan DataFrame tervalidasi dan bebas duplikasi untuk ekstraksi fitur & ML."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_clean_topics_df(self) -> pd.DataFrame:
        """Mengambil daftar topik aktif beserta metadata dasarnya."""
        topics = self.session.scalars(select(Topic)).all()
        if not topics:
            return pd.DataFrame(
                columns=[
                    "topic_id",
                    "slug",
                    "title",
                    "niche_category",
                    "geographic_scope",
                    "status",
                    "discovered_at",
                ]
            )

        rows = [
            {
                "topic_id": t.id,
                "slug": t.slug,
                "title": normalize_text(t.title),
                "niche_category": normalize_text(t.niche_category),
                "geographic_scope": t.geographic_scope,
                "status": t.status,
                "discovered_at": ensure_utc(t.discovered_at),
            }
            for t in topics
        ]
        df = pd.DataFrame(rows).drop_duplicates(subset=["slug"], keep="last")
        return df.reset_index(drop=True)

    def get_latest_competitor_videos_df(self) -> pd.DataFrame:
        """Mengambil snapshot terbaru untuk setiap video kompetitor unik (menjaga histori)."""
        videos = self.session.scalars(
            select(CompetitorVideo).order_by(CompetitorVideo.collected_at.asc())
        ).all()
        if not videos:
            return pd.DataFrame(
                columns=[
                    "video_row_id",
                    "youtube_video_id",
                    "topic_id",
                    "channel_id",
                    "title",
                    "duration_seconds",
                    "published_at",
                    "view_count",
                    "like_count",
                    "comment_count",
                    "views_per_day_proxy",
                    "engagement_rate_proxy",
                    "age_days",
                    "collected_at",
                ]
            )

        now_utc = datetime.now(timezone.utc)
        rows = []
        for v in videos:
            pub_utc = ensure_utc(v.published_at)
            col_utc = ensure_utc(v.collected_at)
            age_days = max(1.0, (col_utc - pub_utc).total_seconds() / 86400.0)
            vpd = (
                float(v.views_per_day_proxy)
                if v.views_per_day_proxy is not None
                else round(v.view_count / age_days, 4)
            )
            rows.append(
                {
                    "video_row_id": v.id,
                    "youtube_video_id": v.youtube_video_id,
                    "topic_id": v.topic_id,
                    "channel_id": v.channel_id,
                    "title": normalize_text(v.title),
                    "duration_seconds": v.duration_seconds,
                    "published_at": pub_utc,
                    "view_count": max(0, int(v.view_count)),
                    "like_count": v.like_count,
                    "comment_count": v.comment_count,
                    "views_per_day_proxy": vpd,
                    "engagement_rate_proxy": v.engagement_rate_proxy,
                    "age_days": round(age_days, 2),
                    "collected_at": col_utc,
                    "now_age_days": round(max(1.0, (now_utc - pub_utc).total_seconds() / 86400.0), 2),
                }
            )

        df = pd.DataFrame(rows)
        # Ambil snapshot terbaru per youtube_video_id tanpa menghapus baris di database
        df = df.sort_values("collected_at").drop_duplicates(
            subset=["youtube_video_id"], keep="last"
        )
        return df.reset_index(drop=True)

    def get_clean_trends_df(self) -> pd.DataFrame:
        """Mengambil deret waktu Google Trends yang bersih dari duplikasi tanggal."""
        trends = self.session.scalars(
            select(SearchTrend).order_by(SearchTrend.trend_date.asc())
        ).all()
        if not trends:
            return pd.DataFrame(
                columns=[
                    "keyword_id",
                    "keyword_text",
                    "trend_date",
                    "interest_score",
                    "is_partial",
                    "geographic_scope",
                ]
            )

        rows = [
            {
                "keyword_id": tr.keyword_id,
                "keyword_text": normalize_text(tr.keyword_text).lower(),
                "trend_date": ensure_utc(tr.trend_date),
                "interest_score": float(min(100.0, max(0.0, tr.interest_score))),
                "is_partial": bool(tr.is_partial),
                "geographic_scope": tr.geographic_scope,
            }
            for tr in trends
        ]
        df = pd.DataFrame(rows).drop_duplicates(
            subset=["keyword_text", "trend_date", "geographic_scope"], keep="last"
        )
        return df.sort_values(["keyword_text", "trend_date"]).reset_index(drop=True)

    def get_clean_keywords_df(self) -> pd.DataFrame:
        """Mengambil kata kunci tervalidasi dari database."""
        keywords = self.session.scalars(select(Keyword)).all()
        if not keywords:
            return pd.DataFrame(
                columns=[
                    "keyword_id",
                    "topic_id",
                    "keyword_text",
                    "keyword_type",
                    "search_intent",
                    "search_interest_index",
                ]
            )

        rows = [
            {
                "keyword_id": k.id,
                "topic_id": k.topic_id,
                "keyword_text": normalize_text(k.keyword_text).lower(),
                "keyword_type": k.keyword_type,
                "search_intent": k.search_intent,
                "search_interest_index": k.search_interest_index,
            }
            for k in keywords
        ]
        return pd.DataFrame(rows).drop_duplicates(subset=["keyword_text"], keep="last")
