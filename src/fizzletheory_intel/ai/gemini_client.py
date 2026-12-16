"""Klien Gemini API gratis (google-genai) dengan penjagaan kuota, caching, dan fallback."""

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from typing import Any, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fizzletheory_intel.core.config import AppSettings, get_settings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.models import AIUsageLog

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Mengekstrak objek JSON valid dari teks respons LLM (termasuk jika dibungkus markdown)."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
            cleaned = cleaned[brace_start : brace_end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Respons JSON Gemini harus berupa objek dict.")
    return parsed


class FreeTierGeminiClient:
    """Wrapper Gemini API yang menegakkan FREE_ONLY_MODE, batas harian, dan audit log."""

    def __init__(
        self,
        session: Session,
        settings: AppSettings | None = None,
        genai_client: Any | None = None,
    ) -> None:
        self.session = session
        self.settings = settings or get_settings()
        self._client = genai_client
        self._response_cache: dict[str, dict[str, Any]] = {}

    def _get_client(self) -> Any:
        """Menginisialisasi klien google-genai resmi."""
        if self._client is not None:
            return self._client
        if not self.settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY belum dikonfigurasi di .env.")
        self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    def get_today_request_count(self) -> int:
        """Menghitung jumlah panggilan Gemini API hari ini (UTC)."""
        today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        stmt = select(func.count(AIUsageLog.id)).where(
            AIUsageLog.created_at >= today_start,
            AIUsageLog.status.in_(["success", "rate_limited", "error"]),
        )
        return int(self.session.scalar(stmt) or 0)

    @staticmethod
    def _compute_prompt_hash(agent_name: str, model_name: str, prompt: str) -> str:
        raw = f"{agent_name}|{model_name}|{prompt}".encode()
        return hashlib.sha256(raw).hexdigest()

    def _log_usage(
        self,
        agent_name: str,
        model_name: str,
        prompt_hash: str,
        status: str,
        cache_hit: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: int = 0,
        error_message: str | None = None,
    ) -> None:
        """Mencatat setiap pemanggilan (atau cache hit/fallback) ke ai_usage_logs."""
        entry = AIUsageLog(
            agent_name=agent_name,
            model_name=model_name,
            prompt_hash=prompt_hash,
            cache_hit=cache_hit,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            status=status,
            error_message=error_message[:500] if error_message else None,
        )
        self.session.add(entry)
        self.session.flush()

    def generate_structured(
        self,
        agent_name: str,
        system_instruction: str,
        user_prompt: str,
        response_model: type[T],
        fallback_factory: Any,
    ) -> tuple[T, str]:
        """Menghasilkan output tervalidasi Pydantic via Gemini atau fallback deterministik."""
        primary_model = self.settings.gemini_primary_model
        fallback_model = self.settings.gemini_fallback_model
        prompt_hash = self._compute_prompt_hash(
            agent_name, primary_model, f"{system_instruction}\n{user_prompt}"
        )

        # 1. Cek cache memori sesi
        if prompt_hash in self._response_cache:
            self._log_usage(
                agent_name, primary_model, prompt_hash, status="cached", cache_hit=True
            )
            return response_model.model_validate(self._response_cache[prompt_hash]), "cache_hit"

        # 2. Penegakan FREE_ONLY_MODE
        if not self.settings.validate_model_allowed(primary_model):
            fb_obj = fallback_factory()
            self._log_usage(
                agent_name,
                primary_model,
                prompt_hash,
                status="blocked_paid_model",
                error_message=f"Model '{primary_model}' diblokir oleh FREE_ONLY_MODE.",
            )
            return fb_obj, "deterministic_fallback"

        # 3. Jika tidak ada API key, langsung gunakan fallback deterministik tanpa error
        if not self.settings.gemini_api_key and self._client is None:
            fb_obj = fallback_factory()
            self._log_usage(
                agent_name,
                "deterministic_fallback",
                prompt_hash,
                status="fallback_no_key",
                error_message="GEMINI_API_KEY kosong; menggunakan fallback deterministik.",
            )
            return fb_obj, "deterministic_fallback"

        # 4. Cek batas aman permintaan harian
        if self.get_today_request_count() >= self.settings.ai_max_daily_requests:
            fb_obj = fallback_factory()
            self._log_usage(
                agent_name,
                primary_model,
                prompt_hash,
                status="quota_exceeded",
                error_message="Batas harian aman Gemini tercapai; beralih ke fallback deterministik.",
            )
            return fb_obj, "deterministic_fallback"

        # 5. Panggil Gemini API dengan rantai model gratis (primary -> fallback_model)
        client = self._get_client()
        candidate_models = [primary_model]
        if (
            fallback_model
            and fallback_model != primary_model
            and self.settings.validate_model_allowed(fallback_model)
        ):
            candidate_models.append(fallback_model)

        max_retries = self.settings.ai_max_retries
        last_error = ""
        for model_name in candidate_models:
            for attempt in range(1, max_retries + 1):
                t0 = time.monotonic()
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.35,
                            response_mime_type="application/json",
                        ),
                    )
                    latency = int((time.monotonic() - t0) * 1000)
                    raw_text = getattr(response, "text", "") or ""
                    parsed_dict = extract_json_object(raw_text)
                    validated = response_model.model_validate(parsed_dict)

                    usage_meta = getattr(response, "usage_metadata", None)
                    p_tokens = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
                    c_tokens = int(getattr(usage_meta, "candidates_token_count", 0) or 0)

                    self._response_cache[prompt_hash] = validated.model_dump()
                    self._log_usage(
                        agent_name=agent_name,
                        model_name=model_name,
                        prompt_hash=prompt_hash,
                        status="success",
                        prompt_tokens=p_tokens,
                        completion_tokens=c_tokens,
                        latency_ms=latency,
                    )
                    return validated, "gemini_live"

                except Exception as exc:
                    latency = int((time.monotonic() - t0) * 1000)
                    last_error = str(exc)
                    is_model_missing = "404" in last_error or "NOT_FOUND" in last_error
                    if is_model_missing:
                        self._log_usage(
                            agent_name=agent_name,
                            model_name=model_name,
                            prompt_hash=prompt_hash,
                            status="model_not_found",
                            latency_ms=latency,
                            error_message=last_error,
                        )
                        break
                    is_rate_limit = any(
                        code in last_error
                        for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")
                    )
                    self._log_usage(
                        agent_name=agent_name,
                        model_name=model_name,
                        prompt_hash=prompt_hash,
                        status="rate_limited" if is_rate_limit else "error",
                        latency_ms=latency,
                        error_message=last_error,
                    )
                    if attempt < max_retries:
                        time.sleep(min(4.0, 1.5 * attempt))
                    elif is_rate_limit:
                        break

        logger.warning(
            "Semua percobaan Gemini gagal untuk %s (%s); menggunakan fallback deterministik.",
            agent_name,
            last_error,
        )
        return fallback_factory(), "deterministic_fallback"
