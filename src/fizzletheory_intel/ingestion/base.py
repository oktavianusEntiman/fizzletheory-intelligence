"""Kelas dasar abstrak untuk seluruh adapter sumber data eksternal."""

import re
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fizzletheory_intel.core.config import AppSettings, get_settings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.models import DataSource, IngestionLog

logger = get_logger(__name__)


class IngestionResult(BaseModel):
    """Hasil terstandar dari satu eksekusi adapter pengumpulan data."""

    run_id: str
    source_code: str
    endpoint_or_task: str
    status: str  # success, partial, failed, rate_limited, skipped_no_key
    records_fetched: int = 0
    records_saved: int = 0
    quota_units_used: int = 0
    error_message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def slugify_topic(text: str) -> str:
    """Mengubah teks topik menjadi slug URL-safe yang konsisten."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s-]", "", text.strip().lower())
    collapsed = re.sub(r"[\s_-]+", "-", cleaned).strip("-")
    return collapsed[:175] or "untitled-topic"


class BaseIngestionAdapter(ABC):
    """Kelas induk untuk adapter sumber data dengan rate limiting & audit log."""

    source_code: str = ""
    min_interval_seconds: float = 1.0

    def __init__(self, session: Session, settings: AppSettings | None = None) -> None:
        self.session = session
        self.settings = settings or get_settings()
        self._last_request_ts: float = 0.0

    def _respect_rate_limit(self) -> None:
        """Menegakkan jeda minimum antar-permintaan HTTP."""
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)
        self._last_request_ts = time.monotonic()

    def get_source_record(self) -> DataSource:
        """Mengambil entitas DataSource terdaftar dari database."""
        source = self.session.scalar(
            select(DataSource).where(DataSource.source_code == self.source_code)
        )
        if source is None:
            raise RuntimeError(
                f"DataSource '{self.source_code}' belum terdaftar. Jalankan init_database()."
            )
        return source

    def get_today_quota_used(self) -> int:
        """Menghitung total unit kuota yang sudah terpakai hari ini (UTC)."""
        source = self.get_source_record()
        today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        stmt = select(func.coalesce(func.sum(IngestionLog.quota_units_used), 0)).where(
            IngestionLog.source_id == source.id,
            IngestionLog.started_at >= today_start,
        )
        used = self.session.scalar(stmt)
        return int(used or 0)

    def record_ingestion_log(
        self,
        result: IngestionResult,
        started_at: datetime,
    ) -> None:
        """Menyimpan jejak audit eksekusi ingesti ke tabel ingestion_logs."""
        source = self.get_source_record()
        log_entry = IngestionLog(
            run_id=result.run_id,
            source_id=source.id,
            endpoint_or_task=result.endpoint_or_task,
            status=result.status,
            records_fetched=result.records_fetched,
            records_saved=result.records_saved,
            quota_units_used=result.quota_units_used,
            error_message=result.error_message,
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
        )
        self.session.add(log_entry)
        self.session.flush()

    @staticmethod
    def generate_run_id() -> str:
        """Membuat ID eksekusi unik berbasis waktu UTC."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"ing_{stamp}_{uuid.uuid4().hex[:8]}"

    @abstractmethod
    def collect(self, **kwargs: Any) -> IngestionResult:
        """Menjalankan proses pengumpulan dan normalisasi data."""
