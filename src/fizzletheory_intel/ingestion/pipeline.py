"""Orkestrator pengumpulan data multi-sumber dengan isolasi kegagalan per adapter."""

from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from fizzletheory_intel.core.config import AppSettings, get_settings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.ingestion.base import IngestionResult
from fizzletheory_intel.ingestion.dataset_importer import PublicDatasetImporter
from fizzletheory_intel.ingestion.google_trends import GoogleTrendsAdapter
from fizzletheory_intel.ingestion.youtube_autocomplete import YouTubeAutocompleteAdapter
from fizzletheory_intel.ingestion.youtube_data_api import YouTubeDataAPIAdapter

logger = get_logger(__name__)


class IngestionPipeline:
    """Menjalankan seluruh adapter sumber data secara independen dan terukur."""

    def __init__(self, session: Session, settings: AppSettings | None = None) -> None:
        self.session = session
        self.settings = settings or get_settings()

    def run_all(
        self,
        seed_queries: list[str] | None = None,
        enable_trends: bool = True,
        enable_youtube_api: bool = True,
        dataset_path: str | Path | None = None,
    ) -> dict[str, IngestionResult]:
        """Menjalankan siklus ingesti penuh dan mengembalikan ringkasan per sumber."""
        queries = seed_queries or self.settings.domain.channel_profile.seed_keywords
        results: dict[str, IngestionResult] = {}

        # 1. Impor dataset publik jika disediakan
        if dataset_path is not None:
            importer = PublicDatasetImporter(self.session, self.settings)
            results["dataset_importer"] = importer.collect(file_path=dataset_path)

        # 2. YouTube Autocomplete (gratis, tanpa API key)
        ac_adapter = YouTubeAutocompleteAdapter(self.session, self.settings)
        results["youtube_autocomplete"] = ac_adapter.collect(seed_queries=queries)

        # 3. Google Trends (gratis, indeks minat relatif 0-100)
        if enable_trends:
            trends_adapter = GoogleTrendsAdapter(self.session, self.settings)
            results["google_trends"] = trends_adapter.collect(keywords=queries)

        # 4. YouTube Data API v3 (gratis dalam batas kuota harian 10.000 unit)
        if enable_youtube_api:
            yt_adapter = YouTubeDataAPIAdapter(self.session, self.settings)
            results["youtube_data_api"] = yt_adapter.collect(queries=queries)

        return results

    def summarize(self, results: dict[str, IngestionResult]) -> dict[str, Any]:
        """Membuat ringkasan statistik gabungan dari hasil eksekusi pipeline."""
        return {
            "total_adapters_run": len(results),
            "total_records_fetched": sum(r.records_fetched for r in results.values()),
            "total_records_saved": sum(r.records_saved for r in results.values()),
            "total_quota_units_used": sum(r.quota_units_used for r in results.values()),
            "statuses": {name: r.status for name, r in results.items()},
        }
