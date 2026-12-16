"""Skrip CLI untuk menjalankan Feature Engineering, Opportunity Scoring, dan ML."""

from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.session import engine, get_db_session, init_database
from fizzletheory_intel.ml.pipeline import IntelligenceMLPipeline

logger = get_logger(__name__)


def main() -> None:
    """Titik masuk utama eksekusi pipeline pemrosesan fitur & Machine Learning."""
    init_database(engine)
    with get_db_session() as session:
        ml_pipeline = IntelligenceMLPipeline(session=session)
        summary = ml_pipeline.run()
        logger.info("Ringkasan ML & Scoring Pipeline: %s", summary)


if __name__ == "__main__":
    main()
