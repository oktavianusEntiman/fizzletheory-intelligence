"""Adapter pengumpulan indeks minat pencarian relatif Google Trends (0-100)."""

from datetime import datetime, timezone
from typing import Any

import pandas as pd
import urllib3.util.retry as _urllib3_retry
from pytrends.request import TrendReq
from sqlalchemy import select
from sqlalchemy.orm import Session

from fizzletheory_intel.core.config import AppSettings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.models import Keyword, SearchTrend
from fizzletheory_intel.ingestion.base import BaseIngestionAdapter, IngestionResult

_orig_retry_init = _urllib3_retry.Retry.__init__


def _patched_retry_init(self, *args, **kwargs):
    if "method_whitelist" in kwargs:
        kwargs["allowed_methods"] = kwargs.pop("method_whitelist")
    return _orig_retry_init(self, *args, **kwargs)


_urllib3_retry.Retry.__init__ = _patched_retry_init

logger = get_logger(__name__)


class GoogleTrendsAdapter(BaseIngestionAdapter):
    """Mengumpulkan deret waktu minat pencarian publik Google Trends secara gratis."""

    source_code = "google_trends_pytrends"
    min_interval_seconds = 3.0

    def __init__(
        self,
        session: Session,
        settings: AppSettings | None = None,
        trend_client: Any | None = None,
    ) -> None:
        super().__init__(session=session, settings=settings)
        self._client = trend_client

    def _get_client(self) -> Any:
        """Membuat atau mengembalikan instance TrendReq dengan konfigurasi bahasa Inggris US."""
        if self._client is not None:
            return self._client
        return TrendReq(hl="en-US", tz=0, timeout=(10, 25), retries=2, backoff_factor=1.5)

    def fetch_interest_over_time(
        self,
        keywords: list[str],
        timeframe: str = "today 12-m",
        geo: str = "US",
    ) -> pd.DataFrame:
        """Mengambil DataFrame minat pencarian mingguan/harian (maksimal 5 kata kunci per batch)."""
        if not keywords:
            return pd.DataFrame()
        self._respect_rate_limit()
        client = self._get_client()
        batch = keywords[:5]
        client.build_payload(kw_list=batch, cat=0, timeframe=timeframe, geo=geo, gprop="")
        df = client.interest_over_time()
        return df if df is not None else pd.DataFrame()

    def collect(
        self,
        keywords: list[str] | None = None,
        timeframe: str = "today 12-m",
        **kwargs: Any,
    ) -> IngestionResult:
        """Mengumpulkan dan menyimpan snapshot tren historis ke tabel search_trends."""
        run_id = self.generate_run_id()
        started_at = datetime.now(timezone.utc)
        source = self.get_source_record()
        geo = self.settings.domain.channel_profile.primary_region

        target_keywords = keywords or self.settings.domain.channel_profile.seed_keywords
        fetched_count = 0
        saved_count = 0
        errors: list[str] = []

        # Proses dalam batch berisi maksimal 5 kata kunci sesuai batasan Google Trends
        for idx in range(0, len(target_keywords), 5):
            batch = target_keywords[idx : idx + 5]
            try:
                df = self.fetch_interest_over_time(keywords=batch, timeframe=timeframe, geo=geo)
                if df.empty:
                    continue

                for kw in batch:
                    if kw not in df.columns:
                        continue

                    kw_row = self.session.scalar(
                        select(Keyword).where(Keyword.keyword_text == kw.lower().strip())
                    )
                    kw_id = kw_row.id if kw_row is not None else None

                    for ts_index, row in df.iterrows():
                        fetched_count += 1
                        trend_dt = pd.Timestamp(ts_index).to_pydatetime()
                        if trend_dt.tzinfo is None:
                            trend_dt = trend_dt.replace(tzinfo=timezone.utc)

                        # Hindari duplikasi titik tanggal yang sama untuk keyword + geo + period
                        exists = self.session.scalar(
                            select(SearchTrend.id).where(
                                SearchTrend.keyword_text == kw.lower().strip(),
                                SearchTrend.trend_date == trend_dt,
                                SearchTrend.geographic_scope == geo,
                                SearchTrend.measurement_period == timeframe,
                            )
                        )
                        if exists is not None:
                            continue

                        is_partial_val = bool(row["isPartial"]) if "isPartial" in df.columns else False
                        trend_record = SearchTrend(
                            keyword_id=kw_id,
                            keyword_text=kw.lower().strip(),
                            trend_date=trend_dt,
                            interest_score=float(row[kw]),
                            is_partial=is_partial_val,
                            source_id=source.id,
                            original_url_or_id=f"https://trends.google.com/trends/explore?q={kw}&geo={geo}",
                            geographic_scope=geo,
                            measurement_period=timeframe,
                            availability_status="available",
                        )
                        self.session.add(trend_record)
                        saved_count += 1

            except Exception as exc:
                logger.warning("Google Trends batch gagal untuk %s: %s", batch, exc)
                errors.append(f"{batch}: {exc}")

        status = "success" if not errors else ("partial" if saved_count > 0 else "failed")
        result = IngestionResult(
            run_id=run_id,
            source_code=self.source_code,
            endpoint_or_task="google_trends_interest_over_time",
            status=status,
            records_fetched=fetched_count,
            records_saved=saved_count,
            quota_units_used=0,
            error_message="; ".join(errors[:5]) if errors else None,
        )
        self.record_ingestion_log(result, started_at)
        logger.info(
            "Google Trends selesai: fetched=%d, saved=%d, status=%s",
            fetched_count,
            saved_count,
            status,
        )
        return result
