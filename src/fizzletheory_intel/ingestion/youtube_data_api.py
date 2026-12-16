"""Adapter resmi YouTube Data API v3 dengan manajemen kuota harian ketat."""

import re
from datetime import datetime, timezone
from typing import Any

from googleapiclient.discovery import build
from sqlalchemy import select
from sqlalchemy.orm import Session

from fizzletheory_intel.core.config import AppSettings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.models import CompetitorChannel, CompetitorVideo, Topic
from fizzletheory_intel.ingestion.base import (
    BaseIngestionAdapter,
    IngestionResult,
    slugify_topic,
)

logger = get_logger(__name__)

ISO_DURATION_PATTERN = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)


def parse_iso8601_duration(duration_str: str | None) -> int:
    """Mengonversi durasi ISO 8601 YouTube (misal 'PT10M24S') menjadi total detik."""
    if not duration_str:
        return 0
    match = ISO_DURATION_PATTERN.match(duration_str.strip())
    if not match:
        return 0
    days = int(match.group("days") or 0)
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def parse_youtube_timestamp(ts_str: str) -> datetime:
    """Mengonversi string RFC3339 YouTube menjadi datetime UTC timezone-aware."""
    cleaned = ts_str.replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class YouTubeDataAPIAdapter(BaseIngestionAdapter):
    """Mengumpulkan metadata publik video dan kanal kompetitor via YouTube Data API v3."""

    source_code = "youtube_data_api_v3"
    min_interval_seconds = 0.5

    def __init__(
        self,
        session: Session,
        settings: AppSettings | None = None,
        youtube_service: Any | None = None,
    ) -> None:
        super().__init__(session=session, settings=settings)
        self._service = youtube_service

    def _get_service(self) -> Any:
        """Membangun client Google API YouTube v3."""
        if self._service is not None:
            return self._service
        if not self.settings.youtube_api_key:
            raise ValueError("YOUTUBE_API_KEY belum dikonfigurasi di file .env.")
        return build(
            "youtube",
            "v3",
            developerKey=self.settings.youtube_api_key,
            cache_discovery=False,
        )

    def _has_quota_for(self, required_units: int) -> bool:
        """Memeriksa sisa kuota harian sebelum melakukan panggilan API."""
        used_today = self.get_today_quota_used()
        return (used_today + required_units) <= self.settings.youtube_daily_quota_limit

    def collect(
        self,
        queries: list[str] | None = None,
        max_results_per_query: int = 10,
        niche_category: str = "Fun Science",
        **kwargs: Any,
    ) -> IngestionResult:
        """Mencari video sains publik dan menyimpan snapshot statistiknya secara batch."""
        run_id = self.generate_run_id()
        started_at = datetime.now(timezone.utc)
        source = self.get_source_record()
        region = self.settings.domain.channel_profile.primary_region

        if not self.settings.youtube_api_key and self._service is None:
            result = IngestionResult(
                run_id=run_id,
                source_code=self.source_code,
                endpoint_or_task="youtube_search_and_videos_list",
                status="skipped_no_key",
                error_message="YOUTUBE_API_KEY kosong; lewati pengumpulan live YouTube Data API v3.",
            )
            self.record_ingestion_log(result, started_at)
            logger.warning(result.error_message)
            return result

        target_queries = queries or self.settings.domain.channel_profile.seed_keywords
        service = self._get_service()

        quota_used = 0
        fetched_count = 0
        saved_count = 0
        errors: list[str] = []

        for query in target_queries:
            # search.list = 100 unit, videos.list = 1 unit, channels.list = 1 unit
            if not self._has_quota_for(quota_used + 102):
                errors.append(
                    f"Batas aman kuota harian ({self.settings.youtube_daily_quota_limit} unit) tercapai."
                )
                break

            try:
                self._respect_rate_limit()
                search_resp = (
                    service.search()
                    .list(
                        q=query,
                        part="id,snippet",
                        type="video",
                        maxResults=min(max_results_per_query, 25),
                        regionCode=region,
                        relevanceLanguage="en",
                        videoDuration="medium",  # 4-20 menit (selaras target 8-12 menit)
                    )
                    .execute()
                )
                quota_used += 100

                search_items = search_resp.get("items", [])
                video_ids = [
                    item["id"]["videoId"]
                    for item in search_items
                    if item.get("id", {}).get("videoId")
                ]
                if not video_ids:
                    continue

                # Ambil statistik & durasi detail seluruh video dalam 1 panggilan batch (1 unit)
                self._respect_rate_limit()
                videos_resp = (
                    service.videos()
                    .list(
                        id=",".join(video_ids),
                        part="snippet,contentDetails,statistics",
                    )
                    .execute()
                )
                quota_used += 1
                video_items = videos_resp.get("items", [])
                fetched_count += len(video_items)

                # Kumpulkan ID kanal unik untuk diambil metadatanya dalam 1 batch (1 unit)
                channel_ids = sorted(
                    {
                        v["snippet"]["channelId"]
                        for v in video_items
                        if v.get("snippet", {}).get("channelId")
                    }
                )
                channel_map: dict[str, CompetitorChannel] = {}
                if channel_ids:
                    self._respect_rate_limit()
                    channels_resp = (
                        service.channels()
                        .list(
                            id=",".join(channel_ids[:50]),
                            part="snippet,statistics",
                        )
                        .execute()
                    )
                    quota_used += 1
                    for ch_item in channels_resp.get("items", []):
                        yt_ch_id = ch_item["id"]
                        ch_snippet = ch_item.get("snippet", {})
                        ch_stats = ch_item.get("statistics", {})
                        hidden_subs = bool(ch_stats.get("hiddenSubscriberCount", False))
                        subs = (
                            None
                            if hidden_subs or "subscriberCount" not in ch_stats
                            else int(ch_stats["subscriberCount"])
                        )

                        channel_obj = self.session.scalar(
                            select(CompetitorChannel).where(
                                CompetitorChannel.youtube_channel_id == yt_ch_id
                            )
                        )
                        if channel_obj is None:
                            channel_obj = CompetitorChannel(
                                youtube_channel_id=yt_ch_id,
                                channel_title=ch_snippet.get("title", "Unknown Channel"),
                                custom_url=ch_snippet.get("customUrl"),
                                country=ch_snippet.get("country"),
                                subscriber_count=subs,
                                hidden_subscriber_count=hidden_subs,
                                total_view_count=int(ch_stats.get("viewCount", 0)),
                                video_count=int(ch_stats.get("videoCount", 0)),
                                source_id=source.id,
                                geographic_scope=region,
                            )
                            self.session.add(channel_obj)
                            self.session.flush()
                        else:
                            channel_obj.subscriber_count = subs
                            channel_obj.total_view_count = int(ch_stats.get("viewCount", 0))
                            channel_obj.video_count = int(ch_stats.get("videoCount", 0))
                        channel_map[yt_ch_id] = channel_obj

                # Pastikan topik terkait tersedia
                topic_slug = slugify_topic(query)
                topic = self.session.scalar(select(Topic).where(Topic.slug == topic_slug))
                if topic is None:
                    topic = Topic(
                        slug=topic_slug,
                        title=query.strip().title(),
                        niche_category=niche_category,
                        geographic_scope=region,
                        source_id=source.id,
                        original_identifier=query,
                    )
                    self.session.add(topic)
                    self.session.flush()

                now_utc = datetime.now(timezone.utc)
                for v_item in video_items:
                    yt_vid_id = v_item["id"]
                    snippet = v_item.get("snippet", {})
                    content_details = v_item.get("contentDetails", {})
                    stats = v_item.get("statistics", {})

                    published_dt = parse_youtube_timestamp(snippet["publishedAt"])
                    age_days = max(1.0, (now_utc - published_dt).total_seconds() / 86400.0)
                    views = int(stats.get("viewCount", 0))
                    likes = int(stats["likeCount"]) if "likeCount" in stats else None
                    comments = int(stats["commentCount"]) if "commentCount" in stats else None

                    views_per_day = round(views / age_days, 4)
                    engagement_proxy = (
                        round(((likes or 0) + (comments or 0)) / views, 6) if views > 0 else 0.0
                    )

                    yt_ch_id = snippet.get("channelId", "")
                    db_channel = channel_map.get(yt_ch_id)

                    # Simpan sebagai snapshot historis baru (append-only)
                    video_snap = CompetitorVideo(
                        youtube_video_id=yt_vid_id,
                        channel_id=db_channel.id if db_channel else None,
                        topic_id=topic.id,
                        search_query_used=query,
                        title=snippet.get("title", ""),
                        description_snippet=(snippet.get("description") or "")[:500],
                        tags_json=snippet.get("tags", []),
                        category_id=snippet.get("categoryId"),
                        duration_seconds=parse_iso8601_duration(content_details.get("duration")),
                        published_at=published_dt,
                        view_count=views,
                        like_count=likes,
                        comment_count=comments,
                        views_per_day_proxy=views_per_day,
                        engagement_rate_proxy=engagement_proxy,
                        source_id=source.id,
                        original_url=f"https://www.youtube.com/watch?v={yt_vid_id}",
                        geographic_scope=region,
                        measurement_period="point_in_time",
                        availability_status="public",
                    )
                    self.session.add(video_snap)
                    saved_count += 1

            except Exception as exc:
                logger.error("Error YouTube Data API v3 untuk kueri '%s': %s", query, exc)
                errors.append(f"{query}: {exc}")

        status = "success" if not errors else ("partial" if saved_count > 0 else "failed")
        result = IngestionResult(
            run_id=run_id,
            source_code=self.source_code,
            endpoint_or_task="youtube_search_and_videos_list",
            status=status,
            records_fetched=fetched_count,
            records_saved=saved_count,
            quota_units_used=quota_used,
            error_message="; ".join(errors[:5]) if errors else None,
        )
        self.record_ingestion_log(result, started_at)
        logger.info(
            "YouTube Data API v3 selesai: fetched=%d, saved=%d, quota=%d, status=%s",
            fetched_count,
            saved_count,
            quota_used,
            status,
        )
        return result
