"""Pengujian unit terisolasi untuk seluruh adapter pengumpulan data."""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import httpx
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from fizzletheory_intel.core.config import AppSettings, load_yaml_settings
from fizzletheory_intel.database.models import (
    CompetitorChannel,
    CompetitorVideo,
    IngestionLog,
    Keyword,
    SearchTrend,
    Topic,
)
from fizzletheory_intel.database.session import create_db_engine, get_db_session, init_database
from fizzletheory_intel.ingestion.dataset_importer import PublicDatasetImporter
from fizzletheory_intel.ingestion.google_trends import GoogleTrendsAdapter
from fizzletheory_intel.ingestion.youtube_autocomplete import (
    YouTubeAutocompleteAdapter,
    classify_search_intent,
)
from fizzletheory_intel.ingestion.youtube_data_api import (
    YouTubeDataAPIAdapter,
    parse_iso8601_duration,
)


def _setup_test_session(tmp_path):
    db_file = tmp_path / "test_ingest.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_database(test_engine)
    return sessionmaker(bind=test_engine, autoflush=False, autocommit=False)


def test_helpers_duration_and_intent() -> None:
    """Menguji parser durasi ISO8601 YouTube dan klasifikasi intensi pencarian."""
    assert parse_iso8601_duration("PT10M25S") == 625
    assert parse_iso8601_duration("PT1H2M3S") == 3723
    assert parse_iso8601_duration("INVALID") == 0

    assert classify_search_intent("why do we get brain freeze") == "how_why"
    assert classify_search_intent("quantum physics vs classical physics") == "comparison"
    assert classify_search_intent("weird human body paradox") == "curiosity"


def test_youtube_autocomplete_adapter(tmp_path) -> None:
    """Menguji penyimpanan topik dan kata kunci long-tail dari YouTube Autocomplete."""
    factory = _setup_test_session(tmp_path)
    settings = AppSettings(domain=load_yaml_settings())

    def mock_handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params.get("q", "")
        payload = [q, [q, f"{q} explained", f"{q} science animation"]]
        return httpx.Response(200, json=payload)

    mock_client = httpx.Client(transport=httpx.MockTransport(mock_handler))

    with get_db_session(factory) as session:
        adapter = YouTubeAutocompleteAdapter(session, settings, http_client=mock_client)
        res = adapter.collect(seed_queries=["why do we get brain freeze"], expand_questions=False)
        assert res.status == "success"
        assert res.records_saved == 3
        assert res.quota_units_used == 0

    with get_db_session(factory) as session:
        keywords = session.scalars(select(Keyword)).all()
        assert len(keywords) == 3
        assert all(k.is_internal_proxy is True for k in keywords)


def test_google_trends_adapter(tmp_path) -> None:
    """Menguji penyimpanan deret waktu minat pencarian Google Trends."""
    factory = _setup_test_session(tmp_path)
    settings = AppSettings(domain=load_yaml_settings())

    dates = pd.to_datetime(["2026-11-01", "2026-11-08"])
    mock_df = pd.DataFrame(
        {
            "brain freeze": [45, 62],
            "isPartial": [False, True],
        },
        index=dates,
    )
    mock_pytrends = MagicMock()
    mock_pytrends.interest_over_time.return_value = mock_df

    with get_db_session(factory) as session:
        adapter = GoogleTrendsAdapter(session, settings, trend_client=mock_pytrends)
        res = adapter.collect(keywords=["brain freeze"])
        assert res.status == "success"
        assert res.records_saved == 2

    with get_db_session(factory) as session:
        rows = session.scalars(select(SearchTrend)).all()
        assert len(rows) == 2
        assert rows[0].geographic_scope == "US"


def test_youtube_data_api_adapter_and_quota_guard(tmp_path) -> None:
    """Menguji YouTube Data API v3 batching, penghitungan proksi, dan pelacakan kuota."""
    factory = _setup_test_session(tmp_path)
    settings = AppSettings(youtube_api_key="DUMMY_TEST_KEY", domain=load_yaml_settings())

    mock_yt = MagicMock()
    mock_yt.search().list().execute.return_value = {
        "items": [{"id": {"videoId": "VID_SCI_123"}, "snippet": {"title": "Brain Freeze"}}]
    }
    mock_yt.videos().list().execute.return_value = {
        "items": [
            {
                "id": "VID_SCI_123",
                "snippet": {
                    "title": "Why Brain Freeze Happens",
                    "description": "Science explainer",
                    "channelId": "UC_KURZ_TEST",
                    "publishedAt": "2026-10-01T12:00:00Z",
                    "tags": ["science", "brain freeze"],
                    "categoryId": "27",
                },
                "contentDetails": {"duration": "PT9M30S"},
                "statistics": {"viewCount": "500000", "likeCount": "25000", "commentCount": "1200"},
            }
        ]
    }
    mock_yt.channels().list().execute.return_value = {
        "items": [
            {
                "id": "UC_KURZ_TEST",
                "snippet": {"title": "Science Explainer Lab", "country": "US"},
                "statistics": {
                    "subscriberCount": "1500000",
                    "viewCount": "100000000",
                    "videoCount": "180",
                },
            }
        ]
    }

    with get_db_session(factory) as session:
        adapter = YouTubeDataAPIAdapter(session, settings, youtube_service=mock_yt)
        res = adapter.collect(queries=["brain freeze science"])
        assert res.status == "success"
        assert res.records_saved == 1
        assert res.quota_units_used == 102

    with get_db_session(factory) as session:
        vid = session.scalar(select(CompetitorVideo))
        ch = session.scalar(select(CompetitorChannel))
        log = session.scalar(
            select(IngestionLog).where(IngestionLog.endpoint_or_task == "youtube_search_and_videos_list")
        )
        assert vid is not None
        assert vid.duration_seconds == 570
        assert vid.views_per_day_proxy is not None and vid.views_per_day_proxy > 0
        assert ch is not None and ch.subscriber_count == 1500000
        assert log is not None and log.quota_units_used == 102


def test_public_dataset_importer(tmp_path) -> None:
    """Menguji impor dataset CSV publik berlisensi ke database."""
    factory = _setup_test_session(tmp_path)
    settings = AppSettings(domain=load_yaml_settings())

    csv_file = tmp_path / "sample_science_videos.csv"
    df = pd.DataFrame(
        [
            {
                "youtube_video_id": "DS_VID_001",
                "title": "How Black Holes Evaporate",
                "topic_query": "hawking radiation explained",
                "niche_category": "Physics",
                "published_at": datetime(2026, 8, 15, tzinfo=timezone.utc).isoformat(),
                "view_count": 320000,
                "like_count": 18000,
                "comment_count": 900,
                "duration_seconds": 610,
                "geographic_scope": "US",
                "dataset_license": "CC-BY-4.0",
            }
        ]
    )
    df.to_csv(csv_file, index=False)

    with get_db_session(factory) as session:
        importer = PublicDatasetImporter(session, settings)
        res = importer.collect(file_path=csv_file)
        assert res.status == "success"
        assert res.records_saved == 1

    with get_db_session(factory) as session:
        topic = session.scalar(select(Topic).where(Topic.slug == "hawking-radiation-explained"))
        assert topic is not None
        assert topic.niche_category == "Physics"
