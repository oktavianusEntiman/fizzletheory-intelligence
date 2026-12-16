"""Adapter gratis YouTube Search Suggestions (Autocomplete) tanpa API key."""

from datetime import datetime, timezone
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from fizzletheory_intel.core.config import AppSettings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.models import Keyword, Topic
from fizzletheory_intel.ingestion.base import (
    BaseIngestionAdapter,
    IngestionResult,
    slugify_topic,
)

logger = get_logger(__name__)

AUTOCOMPLETE_ENDPOINT = "https://suggestqueries.google.com/complete/search"


def classify_search_intent(query_text: str) -> str:
    """Mengklasifikasikan intensi pencarian berdasarkan pola bahasa Inggris."""
    q = query_text.strip().lower()
    if q.startswith(("why ", "how ", "what happens if ", "what if ")):
        return "how_why"
    if " vs " in q or "versus" in q or "difference between" in q:
        return "comparison"
    if any(word in q for word in ("weird", "strange", "paradox", "secret", "myth", "mind")):
        return "curiosity"
    return "informational"


class YouTubeAutocompleteAdapter(BaseIngestionAdapter):
    """Mengumpulkan saran pencarian long-tail YouTube untuk riset topik sains."""

    source_code = "youtube_autocomplete"
    min_interval_seconds = 1.0

    def __init__(
        self,
        session: Session,
        settings: AppSettings | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(session=session, settings=settings)
        self._external_client = http_client

    def fetch_suggestions(self, seed_query: str, region: str = "US", lang: str = "en") -> list[str]:
        """Mengambil daftar saran kueri dari endpoint publik YouTube Autocomplete."""
        self._respect_rate_limit()
        params = {
            "client": "firefox",
            "ds": "yt",
            "hl": lang,
            "gl": region,
            "q": seed_query,
        }

        if self._external_client is not None:
            response = self._external_client.get(AUTOCOMPLETE_ENDPOINT, params=params, timeout=15.0)
            response.raise_for_status()
            payload = response.json()
        else:
            with httpx.Client(timeout=15.0) as client:
                response = client.get(AUTOCOMPLETE_ENDPOINT, params=params)
                response.raise_for_status()
                payload = response.json()

        if isinstance(payload, list) and len(payload) >= 2 and isinstance(payload[1], list):
            return [str(item).strip() for item in payload[1] if str(item).strip()]
        return []

    def collect(
        self,
        seed_queries: list[str] | None = None,
        niche_category: str = "Fun Science",
        expand_questions: bool = True,
        **kwargs: Any,
    ) -> IngestionResult:
        """Mengumpulkan dan menyimpan kata kunci long-tail dari daftar kueri benih."""
        run_id = self.generate_run_id()
        started_at = datetime.now(timezone.utc)
        source = self.get_source_record()
        region = self.settings.domain.channel_profile.primary_region

        base_queries = seed_queries or self.settings.domain.channel_profile.seed_keywords
        expanded_queries: list[str] = []
        for q in base_queries:
            expanded_queries.append(q)
            if expand_questions and not q.lower().startswith(("why ", "how ")):
                expanded_queries.append(f"why {q}")
                expanded_queries.append(f"how {q}")

        fetched_count = 0
        saved_count = 0
        errors: list[str] = []

        for query in expanded_queries:
            try:
                suggestions = self.fetch_suggestions(seed_query=query, region=region)
                fetched_count += len(suggestions)

                # Pastikan topik induk untuk kueri benih tercatat
                topic_slug = slugify_topic(query)
                topic = self.session.scalar(select(Topic).where(Topic.slug == topic_slug))
                if topic is None:
                    topic = Topic(
                        slug=topic_slug,
                        title=query.strip().title(),
                        niche_category=niche_category,
                        language=self.settings.domain.channel_profile.primary_language,
                        geographic_scope=region,
                        source_id=source.id,
                        original_identifier=query,
                        availability_status="available",
                    )
                    self.session.add(topic)
                    self.session.flush()

                for rank_idx, suggestion in enumerate(suggestions):
                    norm_kw = suggestion.lower().strip()
                    existing_kw = self.session.scalar(
                        select(Keyword).where(
                            Keyword.keyword_text == norm_kw,
                            Keyword.geographic_scope == region,
                        )
                    )
                    if existing_kw is not None:
                        continue

                    # Skor proksi posisi autocomplete (urutan lebih atas = sinyal relevansi/minat lebih tinggi)
                    rank_proxy_score = max(10.0, round(100.0 - (rank_idx * 7.5), 2))
                    kw_type = "primary" if norm_kw == query.lower().strip() else "long_tail"

                    kw_record = Keyword(
                        topic_id=topic.id,
                        keyword_text=norm_kw,
                        keyword_type=kw_type,
                        search_intent=classify_search_intent(norm_kw),
                        search_interest_index=rank_proxy_score,
                        is_internal_proxy=True,
                        source_id=source.id,
                        geographic_scope=region,
                        measurement_period="point_in_time_autocomplete",
                        availability_status="proxy_estimate",
                    )
                    self.session.add(kw_record)
                    saved_count += 1

            except Exception as exc:
                logger.warning("Gagal mengambil autocomplete untuk '%s': %s", query, exc)
                errors.append(f"{query}: {exc}")

        status = "success" if not errors else ("partial" if saved_count > 0 else "failed")
        result = IngestionResult(
            run_id=run_id,
            source_code=self.source_code,
            endpoint_or_task="youtube_autocomplete_suggestions",
            status=status,
            records_fetched=fetched_count,
            records_saved=saved_count,
            quota_units_used=0,
            error_message="; ".join(errors[:5]) if errors else None,
        )
        self.record_ingestion_log(result, started_at)
        logger.info(
            "YouTube Autocomplete selesai: fetched=%d, saved=%d, status=%s",
            fetched_count,
            saved_count,
            status,
        )
        return result
