"""Manajemen koneksi database SQLAlchemy, transaksi, dan inisialisasi sumber data."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import create_engine, event, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from fizzletheory_intel.core.config import get_settings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.models import Base, DataSource

logger = get_logger(__name__)


@event.listens_for(Engine, "connect")
def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
    """Mengaktifkan integritas Foreign Key dan WAL mode pada SQLite."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.close()


def create_db_engine(database_url: str | None = None) -> Engine:
    """Membuat SQLAlchemy Engine berdasarkan konfigurasi atau URL kustom."""
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, future=True)


engine = create_db_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


@contextmanager
def get_db_session(
    custom_session_factory: sessionmaker[Session] | None = None,
) -> Generator[Session, None, None]:
    """Context manager transaksi database dengan rollback otomatis saat terjadi error."""
    factory = custom_session_factory or SessionLocal
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


DEFAULT_DATA_SOURCES: list[dict[str, Any]] = [
    {
        "source_code": "youtube_data_api_v3",
        "source_name": "YouTube Data API v3 (Public Metadata & Search)",
        "source_type": "api",
        "base_url": "https://www.googleapis.com/youtube/v3",
        "license_terms": "YouTube API Services Terms of Service (Free Quota 10,000 units/day)",
        "daily_quota_limit": 10000,
        "is_free_tier": True,
    },
    {
        "source_code": "google_trends_pytrends",
        "source_name": "Google Trends Public Interest Index",
        "source_type": "api",
        "base_url": "https://trends.google.com",
        "license_terms": "Public relative search interest index (0-100 scale)",
        "daily_quota_limit": None,
        "is_free_tier": True,
    },
    {
        "source_code": "youtube_autocomplete",
        "source_name": "YouTube Public Search Suggestions",
        "source_type": "api",
        "base_url": "https://suggestqueries.google.com/complete/search",
        "license_terms": "Public autocomplete suggestions",
        "daily_quota_limit": None,
        "is_free_tier": True,
    },
    {
        "source_code": "youtube_analytics_oauth",
        "source_name": "YouTube Analytics API (First-Party OAuth 2.0)",
        "source_type": "oauth_analytics",
        "base_url": "https://youtubeanalytics.googleapis.com/v2",
        "license_terms": "Authorized Channel Owner OAuth 2.0",
        "daily_quota_limit": None,
        "is_free_tier": True,
    },
    {
        "source_code": "public_licensed_dataset",
        "source_name": "Licensed Historical Science/Video Dataset Import",
        "source_type": "dataset",
        "base_url": None,
        "license_terms": "CC-BY / Public Domain / Open Dataset",
        "daily_quota_limit": None,
        "is_free_tier": True,
    },
]


def init_database(target_engine: Engine | None = None) -> None:
    """Membuat seluruh tabel skema dan mengisi katalog sumber data bawaan."""
    active_engine = target_engine or engine
    Base.metadata.create_all(bind=active_engine)
    factory = sessionmaker(bind=active_engine, autoflush=False, autocommit=False)

    with get_db_session(factory) as session:
        for src in DEFAULT_DATA_SOURCES:
            existing = session.scalar(
                select(DataSource).where(DataSource.source_code == src["source_code"])
            )
            if existing is None:
                session.add(DataSource(**src))

    logger.info("Database schema initialized and default data sources verified.")
