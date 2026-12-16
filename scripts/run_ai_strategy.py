"""Skrip CLI untuk menghasilkan Content Brief & Rekomendasi SEO untuk topik teratas."""

import argparse

from fizzletheory_intel.ai.agents import AIContentStrategist
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.session import engine, get_db_session, init_database

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Jalankan AI Content Strategist & SEO Engine.")
    parser.add_argument(
        "--top-n",
        type=int,
        default=3,
        help="Jumlah topik teratas yang akan dibuatkan Content Brief lengkap.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    init_database(engine)
    with get_db_session() as session:
        strategist = AIContentStrategist(session=session)
        briefs = strategist.generate_top_briefs(top_n=args.top_n)
        logger.info("Content Briefs yang dihasilkan (%d): %s", len(briefs), briefs)


if __name__ == "__main__":
    main()
