"""Importer dataset publik berlisensi (CSV/JSON) untuk fase COLD_START."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from fizzletheory_intel.core.config import AppSettings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.models import CompetitorVideo, Keyword, Topic
from fizzletheory_intel.ingestion.base import (
    BaseIngestionAdapter,
    IngestionResult,
    slugify_topic,
)

logger = get_logger(__name__)


class PublicVideoDatasetRow(BaseModel):
    """Skema validasi baris dataset video sains publik berlisensi."""

    youtube_video_id: str = Field(min_length=3, max_length=32)
    title: str = Field(min_length=3, max_length=500)
    topic_query: str = Field(min_length=2, max_length=255)
    niche_category: str = Field(default="Fun Science", max_length=100)
    published_at: datetime
    view_count: int = Field(ge=0)
    like_count: int | None = Field(default=None, ge=0)
    comment_count: int | None = Field(default=None, ge=0)
    duration_seconds: int | None = Field(default=None, ge=1)
    geographic_scope: str = Field(default="US", max_length=32)
    dataset_license: str = Field(default="CC-BY-4.0", max_length=100)


class PublicDatasetImporter(BaseIngestionAdapter):
    """Mengimpor data historis video publik dari file CSV atau JSON berlisensi."""

    source_code = "public_licensed_dataset"
    min_interval_seconds = 0.0

    def __init__(self, session: Session, settings: AppSettings | None = None) -> None:
        super().__init__(session=session, settings=settings)

    def _read_records(self, file_path: Path) -> list[dict[str, Any]]:
        """Membaca baris mentah dari file CSV atau JSON."""
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(file_path)
            df = df.where(pd.notnull(df), None)
            return df.to_dict(orient="records")
        if suffix == ".json":
            with file_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, list):
                return data
            raise ValueError("Format JSON dataset harus berupa array of objects.")
        raise ValueError(f"Format file dataset tidak didukung: {suffix} (gunakan .csv atau .json)")

    def collect(self, file_path: str | Path | None = None, **kwargs: Any) -> IngestionResult:
        """Memvalidasi dan mengimpor baris dataset ke tabel topics, keywords, & competitor_videos."""
        run_id = self.generate_run_id()
        started_at = datetime.now(timezone.utc)
        source = self.get_source_record()

        if file_path is None:
            result = IngestionResult(
                run_id=run_id,
                source_code=self.source_code,
                endpoint_or_task="import_licensed_dataset",
                status="failed",
                error_message="Parameter file_path wajib diisi.",
            )
            self.record_ingestion_log(result, started_at)
            return result

        path_obj = Path(file_path)
        if not path_obj.exists():
            result = IngestionResult(
                run_id=run_id,
                source_code=self.source_code,
                endpoint_or_task=f"import:{path_obj.name}",
                status="failed",
                error_message=f"File dataset tidak ditemukan: {path_obj}",
            )
            self.record_ingestion_log(result, started_at)
            return result

        raw_rows = self._read_records(path_obj)
        fetched_count = len(raw_rows)
        saved_count = 0
        validation_errors: list[str] = []
        now_utc = datetime.now(timezone.utc)

        for row_idx, raw_row in enumerate(raw_rows, start=1):
            try:
                validated = PublicVideoDatasetRow.model_validate(raw_row)
            except ValidationError as exc:
                validation_errors.append(f"Row {row_idx}: {exc.errors()[0]['msg']}")
                continue

            pub_dt = validated.published_at
            if pub_dt.tzinfo is None:
                pub_dt = pub_dt.replace(tzinfo=timezone.utc)

            topic_slug = slugify_topic(validated.topic_query)
            topic = self.session.scalar(select(Topic).where(Topic.slug == topic_slug))
            if topic is None:
                topic = Topic(
                    slug=topic_slug,
                    title=validated.topic_query.strip().title(),
                    niche_category=validated.niche_category,
                    geographic_scope=validated.geographic_scope,
                    source_id=source.id,
                    original_identifier=path_obj.name,
                )
                self.session.add(topic)
                self.session.flush()

            norm_kw = validated.topic_query.lower().strip()
            existing_kw = self.session.scalar(
                select(Keyword).where(
                    Keyword.keyword_text == norm_kw,
                    Keyword.geographic_scope == validated.geographic_scope,
                )
            )
            if existing_kw is None:
                self.session.add(
                    Keyword(
                        topic_id=topic.id,
                        keyword_text=norm_kw,
                        keyword_type="primary",
                        is_internal_proxy=True,
                        source_id=source.id,
                        geographic_scope=validated.geographic_scope,
                        measurement_period="historical_dataset",
                        availability_status="licensed_dataset",
                    )
                )

            age_days = max(1.0, (now_utc - pub_dt).total_seconds() / 86400.0)
            views_per_day = round(validated.view_count / age_days, 4)
            engagement_proxy = (
                round(
                    ((validated.like_count or 0) + (validated.comment_count or 0))
                    / validated.view_count,
                    6,
                )
                if validated.view_count > 0
                else 0.0
            )

            video_snap = CompetitorVideo(
                youtube_video_id=validated.youtube_video_id,
                topic_id=topic.id,
                search_query_used=validated.topic_query,
                title=validated.title,
                duration_seconds=validated.duration_seconds,
                published_at=pub_dt,
                view_count=validated.view_count,
                like_count=validated.like_count,
                comment_count=validated.comment_count,
                views_per_day_proxy=views_per_day,
                engagement_rate_proxy=engagement_proxy,
                source_id=source.id,
                original_url=f"https://www.youtube.com/watch?v={validated.youtube_video_id}",
                geographic_scope=validated.geographic_scope,
                measurement_period=f"dataset:{validated.dataset_license}",
                availability_status="licensed_dataset",
            )
            self.session.add(video_snap)
            saved_count += 1

        status = "success" if not validation_errors else ("partial" if saved_count > 0 else "failed")
        result = IngestionResult(
            run_id=run_id,
            source_code=self.source_code,
            endpoint_or_task=f"import:{path_obj.name}",
            status=status,
            records_fetched=fetched_count,
            records_saved=saved_count,
            quota_units_used=0,
            error_message="; ".join(validation_errors[:5]) if validation_errors else None,
        )
        self.record_ingestion_log(result, started_at)
        logger.info(
            "Dataset import selesai (%s): fetched=%d, saved=%d, status=%s",
            path_obj.name,
            fetched_count,
            saved_count,
            status,
        )
        return result
