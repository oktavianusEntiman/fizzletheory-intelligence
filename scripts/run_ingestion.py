"""Skrip CLI untuk menjalankan pipeline pengumpulan data FizzleTheory Intelligence."""

import argparse

from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.session import engine, get_db_session, init_database
from fizzletheory_intel.ingestion.pipeline import IngestionPipeline

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Mem-parsing argumen baris perintah untuk eksekusi ingesti."""
    parser = argparse.ArgumentParser(description="Jalankan Data Ingestion Engine FizzleTheory.")
    parser.add_argument(
        "--skip-trends",
        action="store_true",
        help="Lewati pengumpulan Google Trends.",
    )
    parser.add_argument(
        "--skip-youtube-api",
        action="store_true",
        help="Lewati pengumpulan live YouTube Data API v3.",
    )
    parser.add_argument(
        "--dataset-file",
        type=str,
        default=None,
        help="Path opsional ke file CSV/JSON dataset publik berlisensi.",
    )
    return parser.parse_args()


def main() -> None:
    """Titik masuk utama eksekusi ingesti data."""
    args = parse_args()
    init_database(engine)

    with get_db_session() as session:
        pipeline = IngestionPipeline(session=session)
        results = pipeline.run_all(
            enable_trends=not args.skip_trends,
            enable_youtube_api=not args.skip_youtube_api,
            dataset_path=args.dataset_file,
        )
        summary = pipeline.summarize(results)
        logger.info("Ringkasan Ingestion Pipeline: %s", summary)


if __name__ == "__main__":
    main()
