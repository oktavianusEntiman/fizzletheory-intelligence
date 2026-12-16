"""Manajemen konfigurasi terpusat untuk FizzleTheory Intelligence.

Menggabungkan rahasia dari environment (.env) dengan parameter domain (config/settings.yaml)
menggunakan validasi tipe ketat Pydantic.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_YAML_PATH = PROJECT_ROOT / "config" / "settings.yaml"


class DurationRangeConfig(BaseModel):
    """Target rentang durasi video dalam menit."""

    min: int = Field(default=8, ge=1)
    max: int = Field(default=12, ge=1)


class ChannelProfileConfig(BaseModel):
    """Konfigurasi profil kanal YouTube (mendukung multi-kanal di masa depan)."""

    name: str = "FizzleTheory"
    tagline: str = "Curiosity, with a Twist!"
    primary_language: str = "en-US"
    primary_region: str = "US"
    secondary_regions: list[str] = Field(default_factory=lambda: ["GB", "CA", "AU"])
    target_duration_minutes: DurationRangeConfig = Field(default_factory=DurationRangeConfig)
    format: str = "2D animation voice-over science storytelling"
    niches: list[str] = Field(default_factory=list)
    seed_keywords: list[str] = Field(default_factory=list)


class ColdStartConfig(BaseModel):
    """Ambang batas transisi dari mode COLD_START ke CHANNEL_LEARNING."""

    min_published_videos_for_learning: int = Field(default=10, ge=1)
    min_total_analytics_days: int = Field(default=30, ge=7)
    competitor_sample_size_target: int = Field(default=50, ge=5)


class OpportunityWeightsConfig(BaseModel):
    """Bobot terukur untuk Opportunity Scoring Engine."""

    demand_potential: float = Field(default=0.30, ge=0.0, le=1.0)
    trend_momentum: float = Field(default=0.20, ge=0.0, le=1.0)
    content_relevance: float = Field(default=0.20, ge=0.0, le=1.0)
    competitive_attractiveness: float = Field(default=0.15, ge=0.0, le=1.0)
    data_reliability: float = Field(default=0.15, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_sum_to_one(self) -> "OpportunityWeightsConfig":
        """Memastikan total bobot skor peluang berjumlah tepat 1.0."""
        total = (
            self.demand_potential
            + self.trend_momentum
            + self.content_relevance
            + self.competitive_attractiveness
            + self.data_reliability
        )
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"Total bobot opportunity_scoring harus 1.0, ditemukan: {total:.4f}")
        return self


class OpportunityScoringConfig(BaseModel):
    """Konfigurasi mesin penilaian peluang topik."""

    weights: OpportunityWeightsConfig = Field(default_factory=OpportunityWeightsConfig)
    missing_data_penalty: float = Field(default=0.15, ge=0.0, le=0.5)


class AICostProtectionConfig(BaseModel):
    """Aturan perlindungan kuota dan pencegahan penggunaan model AI berbayar."""

    free_only_mode: bool = True
    allowed_free_models: list[str] = Field(
        default_factory=lambda: [
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-2.0-flash",
        ]
    )
    blocked_model_keywords: list[str] = Field(
        default_factory=lambda: ["pro", "ultra", "exp", "veo", "imagen"]
    )
    cache_ttl_hours: int = Field(default=24, ge=1)
    min_seconds_between_calls: float = Field(default=4.0, ge=0.5)


class AutomationScheduleConfig(BaseModel):
    """Jadwal harian alur kerja otomatis dalam UTC."""

    data_collection: str = "06:00"
    validation_processing: str = "06:15"
    trend_analysis: str = "06:30"
    ml_inference: str = "06:45"
    opportunity_scoring: str = "07:00"
    ai_report_generation: str = "07:15"
    telegram_notification: str = "07:30"


class DomainSettings(BaseModel):
    """Skema keseluruhan dari file config/settings.yaml."""

    channel_profile: ChannelProfileConfig = Field(default_factory=ChannelProfileConfig)
    cold_start: ColdStartConfig = Field(default_factory=ColdStartConfig)
    opportunity_scoring: OpportunityScoringConfig = Field(default_factory=OpportunityScoringConfig)
    ai_cost_protection: AICostProtectionConfig = Field(default_factory=AICostProtectionConfig)
    automation_schedule_utc: AutomationScheduleConfig = Field(
        default_factory=AutomationScheduleConfig
    )


class AppSettings(BaseSettings):
    """Pengaturan utama aplikasi yang memuat variabel lingkungan (.env) dan YAML."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    operation_mode: Literal["COLD_START", "CHANNEL_LEARNING"] = "COLD_START"
    free_only_mode: bool = True
    ai_max_daily_requests: int = Field(default=50, ge=1)
    ai_max_retries: int = Field(default=3, ge=1, le=5)
    ai_request_timeout_seconds: int = Field(default=30, ge=5)

    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'fizzletheory.db').as_posix()}"

    youtube_api_key: str = ""
    youtube_daily_quota_limit: int = Field(default=9500, ge=100)

    youtube_channel_id: str = ""
    youtube_oauth_client_secrets: str = "credentials_youtube.json"
    youtube_oauth_token_file: str = "token_youtube.json"

    gemini_api_key: str = ""
    gemini_primary_model: str = "gemini-3.5-flash"
    gemini_fallback_model: str = "gemini-3.5-flash-lite"

    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    log_level: str = "INFO"
    display_timezone: str = "UTC"

    domain: DomainSettings = Field(default_factory=DomainSettings)

    @field_validator("database_url")
    @classmethod
    def resolve_relative_sqlite_path(cls, value: str) -> str:
        """Memastikan path SQLite relatif selalu mengarah ke PROJECT_ROOT."""
        if value.startswith("sqlite:///") and not value.startswith("sqlite:////"):
            rel_path = value.replace("sqlite:///", "", 1)
            path_obj = Path(rel_path)
            if not path_obj.is_absolute():
                resolved = (PROJECT_ROOT / path_obj).resolve()
                return f"sqlite:///{resolved.as_posix()}"
        return value

    def validate_model_allowed(self, model_name: str) -> bool:
        """Memeriksa apakah nama model AI diizinkan di bawah kebijakan FREE_ONLY_MODE."""
        normalized = model_name.strip().lower()
        if not self.free_only_mode and not self.domain.ai_cost_protection.free_only_mode:
            return True

        for blocked in self.domain.ai_cost_protection.blocked_model_keywords:
            if blocked.lower() in normalized:
                return False

        allowed_set = {m.lower() for m in self.domain.ai_cost_protection.allowed_free_models}
        return normalized in allowed_set


def load_yaml_settings(yaml_path: Path = DEFAULT_YAML_PATH) -> DomainSettings:
    """Memuat pengaturan domain dari file YAML."""
    if not yaml_path.exists():
        return DomainSettings()
    with yaml_path.open("r", encoding="utf-8") as handle:
        raw_data: dict[str, Any] = yaml.safe_load(handle) or {}
    return DomainSettings.model_validate(raw_data)


@lru_cache(maxsize=1)
def get_settings(yaml_path: Path = DEFAULT_YAML_PATH) -> AppSettings:
    """Mengembalikan instance konfigurasi singleton yang sudah tervalidasi."""
    domain_cfg = load_yaml_settings(yaml_path)
    return AppSettings(domain=domain_cfg)
