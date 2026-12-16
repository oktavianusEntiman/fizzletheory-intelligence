"""Notifier Telegram opsional untuk mengirimkan ringkasan eksekutif mingguan/harian."""

import time
from typing import Any

import httpx

from fizzletheory_intel.core.config import AppSettings, get_settings
from fizzletheory_intel.core.logger import get_logger

logger = get_logger(__name__)


class TelegramExecutiveNotifier:
    """Mengirim notifikasi ringkas ke Telegram Bot API tanpa memblokir pipeline jika nonaktif."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def is_configured(self) -> bool:
        return bool(self.settings.telegram_bot_token and self.settings.telegram_chat_id)

    def format_executive_message(self, report_summary: dict[str, Any], top_topics: list[dict[str, Any]]) -> str:
        """Menyusun pesan ringkasan teks bersih tanpa pratinjau tautan."""
        lines = [
            f"FizzleTheory Intelligence ({self.settings.operation_mode})",
            f"Topik Dianalisis: {report_summary.get('top_topics_count', 0)} | "
            f"Studio Handoff: {report_summary.get('studio_handoffs_exported', 0)}",
            "",
            "Top 3 Peluang Konten Sains:",
        ]
        for idx, item in enumerate(top_topics[:3], start=1):
            lines.append(
                f"{idx}. {item['title']} — Skor {item['overall_opportunity_score']:.1f}/100 "
                f"[{item['confidence_level']}]"
            )
        return "\n".join(lines)

    def send_message(self, text: str) -> bool:
        """Mengirim pesan ke Telegram dengan retry ringan dan disable_web_page_preview=True."""
        if not self.is_configured():
            logger.info("Telegram tidak dikonfigurasi; melewati pengiriman notifikasi.")
            return False

        url = f"https://api.telegram.org/bot{self.settings.telegram_bot_token}/sendMessage"
        payload = {
            "chat_id": self.settings.telegram_chat_id,
            "text": text[:4000],
            "disable_web_page_preview": True,
        }

        for attempt in range(1, 4):
            try:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.post(url, json=payload)
                    resp.raise_for_status()
                logger.info("Notifikasi ringkasan eksekutif berhasil dikirim ke Telegram.")
                return True
            except Exception as exc:
                logger.warning("Percobaan Telegram %d/3 gagal: %s", attempt, exc)
                if attempt < 3:
                    time.sleep(1.5 * attempt)
        return False
