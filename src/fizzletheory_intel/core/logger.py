"""Konfigurasi logging terstruktur dengan standar waktu UTC."""

import logging
import sys
import time
from logging.handlers import RotatingFileHandler

from fizzletheory_intel.core.config import PROJECT_ROOT, get_settings

LOG_DIR = PROJECT_ROOT / "logs"


class UTCFormatter(logging.Formatter):
    """Formatter log yang memaksa seluruh stempel waktu menggunakan zona waktu UTC."""

    converter = time.gmtime


def get_logger(name: str) -> logging.Logger:
    """Membuat atau mengambil logger terkonfigurasi untuk modul tertentu."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    formatter = UTCFormatter(
        fmt="%(asctime)sZ | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        filename=LOG_DIR / "fizzletheory.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
