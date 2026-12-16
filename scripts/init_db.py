"""Skrip CLI untuk menginisialisasi database SQLite FizzleTheory Intelligence."""

from sqlalchemy import inspect

from fizzletheory_intel.core.config import get_settings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.session import engine, init_database

logger = get_logger(__name__)


def main() -> None:
    """Menjalankan inisialisasi skema database dan verifikasi tabel."""
    settings = get_settings()
    logger.info("Initializing database at: %s", settings.database_url)
    init_database(engine)

    inspector = inspect(engine)
    tables = sorted(inspector.get_table_names())
    logger.info("Verified %d database tables: %s", len(tables), ", ".join(tables))


if __name__ == "__main__":
    main()
