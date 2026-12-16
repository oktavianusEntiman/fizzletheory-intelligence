"""Definisi skema database relasional lengkap untuk FizzleTheory Intelligence.

Mencakup 17 tabel ternormalisasi dengan pelacakan asal data (provenance),
stempel waktu UTC konsisten, dan penyimpanan snapshot historis (append-only).
"""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Mengembalikan waktu saat ini dalam zona waktu UTC (timezone-aware)."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Kelas dasar deklaratif SQLAlchemy."""


class DataSource(Base):
    """1. Registri sumber data eksternal maupun dataset publik berlisensi."""

    __tablename__ = "data_sources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    source_name: Mapped[str] = mapped_column(String(150), nullable=False)
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)
    base_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    license_terms: Mapped[str | None] = mapped_column(String(255), nullable=True)
    daily_quota_limit: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_free_tier: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class IngestionLog(Base):
    """2. Log eksekusi pengumpulan data, penggunaan kuota API, dan status keandalan."""

    __tablename__ = "ingestion_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"), nullable=False, index=True)
    endpoint_or_task: Mapped[str] = mapped_column(String(150), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    records_fetched: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    records_saved: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    quota_units_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Topic(Base):
    """3. Entitas topik video sains & edukasi yang ditemukan atau dievaluasi."""

    __tablename__ = "topics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    slug: Mapped[str] = mapped_column(String(180), unique=True, nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    niche_category: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    subtopic_cluster_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    subtopic_cluster_label: Mapped[str | None] = mapped_column(String(150), nullable=True)
    language: Mapped[str] = mapped_column(String(16), default="en-US", nullable=False)
    geographic_scope: Mapped[str] = mapped_column(String(32), default="US", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="discovered", nullable=False, index=True)
    source_id: Mapped[int | None] = mapped_column(ForeignKey("data_sources.id"), nullable=True)
    original_identifier: Mapped[str | None] = mapped_column(String(255), nullable=True)
    availability_status: Mapped[str] = mapped_column(String(32), default="available", nullable=False)
    discovered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    keywords: Mapped[list["Keyword"]] = relationship(back_populates="topic", cascade="all, delete")
    features: Mapped[list["TopicFeature"]] = relationship(
        back_populates="topic", cascade="all, delete"
    )
    predictions: Mapped[list["MLPrediction"]] = relationship(
        back_populates="topic", cascade="all, delete"
    )


class Keyword(Base):
    """4. Riset kata kunci (utama, sekunder, long-tail) beserta indikator internal SEO."""

    __tablename__ = "keywords"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    topic_id: Mapped[int | None] = mapped_column(
        ForeignKey("topics.id", ondelete="CASCADE"), nullable=True, index=True
    )
    keyword_text: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    keyword_type: Mapped[str] = mapped_column(String(32), default="primary", nullable=False)
    search_intent: Mapped[str] = mapped_column(String(50), default="informational", nullable=False)
    semantic_cluster_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)

    search_interest_index: Mapped[float | None] = mapped_column(Float, nullable=True)
    trend_momentum_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    competition_index: Mapped[float | None] = mapped_column(Float, nullable=True)
    keyword_relevance_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    content_saturation_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_internal_proxy: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    source_id: Mapped[int | None] = mapped_column(ForeignKey("data_sources.id"), nullable=True)
    geographic_scope: Mapped[str] = mapped_column(String(32), default="US", nullable=False)
    measurement_period: Mapped[str | None] = mapped_column(String(64), nullable=True)
    availability_status: Mapped[str] = mapped_column(String(32), default="estimated", nullable=False)
    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True
    )

    topic: Mapped["Topic | None"] = relationship(back_populates="keywords")


class SearchTrend(Base):
    """5. Deret waktu historis minat pencarian (Google Trends / sinyal pencarian publik)."""

    __tablename__ = "search_trends"
    __table_args__ = (
        Index("ix_search_trends_kw_date_geo", "keyword_text", "trend_date", "geographic_scope"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    keyword_id: Mapped[int | None] = mapped_column(
        ForeignKey("keywords.id", ondelete="SET NULL"), nullable=True, index=True
    )
    keyword_text: Mapped[str] = mapped_column(String(255), nullable=False)
    trend_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    interest_score: Mapped[float] = mapped_column(Float, nullable=False)
    is_partial: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    source_id: Mapped[int | None] = mapped_column(ForeignKey("data_sources.id"), nullable=True)
    original_url_or_id: Mapped[str | None] = mapped_column(String(500), nullable=True)
    geographic_scope: Mapped[str] = mapped_column(String(32), default="US", nullable=False)
    measurement_period: Mapped[str] = mapped_column(String(64), default="today 12-m", nullable=False)
    availability_status: Mapped[str] = mapped_column(String(32), default="available", nullable=False)
    collected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class CompetitorChannel(Base):
    """6. Metadata kanal kompetitor sains & edutainment publik."""

    __tablename__ = "competitor_channels"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    youtube_channel_id: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    channel_title: Mapped[str] = mapped_column(String(255), nullable=False)
    custom_url: Mapped[str | None] = mapped_column(String(255), nullable=True)
    country: Mapped[str | None] = mapped_column(String(16), nullable=True)
    subscriber_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    hidden_subscriber_count: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    total_view_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    video_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    niche_tier: Mapped[str] = mapped_column(String(32), default="direct", nullable=False)

    source_id: Mapped[int | None] = mapped_column(ForeignKey("data_sources.id"), nullable=True)
    geographic_scope: Mapped[str] = mapped_column(String(32), default="US", nullable=False)
    availability_status: Mapped[str] = mapped_column(String(32), default="public", nullable=False)
    collected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    videos: Mapped[list["CompetitorVideo"]] = relationship(
        back_populates="channel", cascade="all, delete"
    )


class CompetitorVideo(Base):
    """7. Snapshot performa video kompetitor dari YouTube Data API v3 (append-only)."""

    __tablename__ = "competitor_videos"
    __table_args__ = (
        Index("ix_comp_videos_vid_collected", "youtube_video_id", "collected_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    youtube_video_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    channel_id: Mapped[int | None] = mapped_column(
        ForeignKey("competitor_channels.id", ondelete="SET NULL"), nullable=True, index=True
    )
    topic_id: Mapped[int | None] = mapped_column(
        ForeignKey("topics.id", ondelete="SET NULL"), nullable=True, index=True
    )
    search_query_used: Mapped[str | None] = mapped_column(String(255), nullable=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    description_snippet: Mapped[str | None] = mapped_column(Text, nullable=True)
    tags_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    category_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    duration_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    view_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    like_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    comment_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    views_per_day_proxy: Mapped[float | None] = mapped_column(Float, nullable=True)
    engagement_rate_proxy: Mapped[float | None] = mapped_column(Float, nullable=True)

    source_id: Mapped[int | None] = mapped_column(ForeignKey("data_sources.id"), nullable=True)
    original_url: Mapped[str] = mapped_column(String(500), nullable=False)
    geographic_scope: Mapped[str] = mapped_column(String(32), default="US", nullable=False)
    measurement_period: Mapped[str] = mapped_column(String(64), default="point_in_time", nullable=False)
    availability_status: Mapped[str] = mapped_column(String(32), default="public", nullable=False)
    collected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    channel: Mapped["CompetitorChannel | None"] = relationship(back_populates="videos")


class TopicFeature(Base):
    """8. Snapshot fitur rekayasa (engineered features) & skor peluang topik."""

    __tablename__ = "topic_features"
    __table_args__ = (
        Index("ix_topic_features_topic_version", "topic_id", "feature_set_version", "computed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    topic_id: Mapped[int] = mapped_column(
        ForeignKey("topics.id", ondelete="CASCADE"), nullable=False, index=True
    )
    feature_set_version: Mapped[str] = mapped_column(String(32), default="v1.0", nullable=False)
    operation_mode: Mapped[str] = mapped_column(String(32), default="COLD_START", nullable=False)

    search_interest_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    trend_slope_30d: Mapped[float | None] = mapped_column(Float, nullable=True)
    trend_acceleration: Mapped[float | None] = mapped_column(Float, nullable=True)
    competitor_median_views: Mapped[float | None] = mapped_column(Float, nullable=True)
    competitor_median_views_per_day: Mapped[float | None] = mapped_column(Float, nullable=True)
    competitor_median_age_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    competition_density_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    niche_semantic_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    data_completeness_ratio: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    demand_potential_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    trend_momentum_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    content_relevance_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    competitive_attractiveness_score: Mapped[float] = mapped_column(
        Float, default=0.0, nullable=False
    )
    data_reliability_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    overall_opportunity_score: Mapped[float] = mapped_column(
        Float, default=0.0, nullable=False, index=True
    )
    confidence_level: Mapped[str] = mapped_column(String(32), default="low", nullable=False)
    data_limitations_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_features_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    topic: Mapped["Topic"] = relationship(back_populates="features")


class ModelRegistry(Base):
    """9. Registri artefak model Machine Learning & parameter eksperimen reproduktif."""

    __tablename__ = "model_registry"
    __table_args__ = (UniqueConstraint("model_name", "version", name="uq_model_name_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    model_task: Mapped[str] = mapped_column(String(64), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(100), nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    training_mode: Mapped[str] = mapped_column(String(32), default="COLD_START", nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(500), nullable=False)
    hyperparameters_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    feature_columns_json: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    training_sample_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    random_seed: Mapped[int] = mapped_column(Integer, default=42, nullable=False)
    is_active_production: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    evaluations: Mapped[list["ModelEvaluation"]] = relationship(
        back_populates="model", cascade="all, delete"
    )


class ModelEvaluation(Base):
    """10. Hasil evaluasi kuantitatif model ML (validasi kronologis vs baseline)."""

    __tablename__ = "model_evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[int] = mapped_column(
        ForeignKey("model_registry.id", ondelete="CASCADE"), nullable=False, index=True
    )
    evaluation_split: Mapped[str] = mapped_column(
        String(50), default="chronological_holdout", nullable=False
    )
    sample_size: Mapped[int] = mapped_column(Integer, nullable=False)

    mae: Mapped[float | None] = mapped_column(Float, nullable=True)
    rmse: Mapped[float | None] = mapped_column(Float, nullable=True)
    wape: Mapped[float | None] = mapped_column(Float, nullable=True)

    precision_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    f1_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    pr_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    brier_calibration_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    baseline_comparison_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    feature_importance_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    beats_baseline: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    model: Mapped["ModelRegistry"] = relationship(back_populates="evaluations")


class MLPrediction(Base):
    """11. Keluaran prediksi deterministik model ML (terpisah ketat dari teks LLM)."""

    __tablename__ = "ml_predictions"
    __table_args__ = (Index("ix_ml_pred_topic_task_time", "topic_id", "prediction_task", "predicted_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    topic_id: Mapped[int] = mapped_column(
        ForeignKey("topics.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_registry.id", ondelete="SET NULL"), nullable=True
    )
    prediction_task: Mapped[str] = mapped_column(String(64), nullable=False)
    prediction_mode: Mapped[str] = mapped_column(
        String(32), default="COLD_START_PROXY", nullable=False
    )
    predicted_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    predicted_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    probability_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence_interval_low: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence_interval_high: Mapped[float | None] = mapped_column(Float, nullable=True)
    explanation_features_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    predicted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    topic: Mapped["Topic"] = relationship(back_populates="predictions")


class ContentBrief(Base):
    """12. Strategi konten dan SEO terstruktur hasil sintesis AI Content Strategist."""

    __tablename__ = "content_briefs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    topic_id: Mapped[int] = mapped_column(
        ForeignKey("topics.id", ondelete="CASCADE"), nullable=False, index=True
    )
    primary_keyword: Mapped[str] = mapped_column(String(255), nullable=False)
    secondary_keywords_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    search_intent: Mapped[str] = mapped_column(String(64), nullable=False)
    seo_description: Mapped[str] = mapped_column(Text, nullable=False)
    tags_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    content_brief_text: Mapped[str] = mapped_column(Text, nullable=False)
    opening_hook: Mapped[str] = mapped_column(Text, nullable=False)
    storytelling_structure_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    thumbnail_concepts_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    video_chapters_json: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    differentiation_strategy: Mapped[str] = mapped_column(Text, nullable=False)
    scientific_sources_json: Mapped[list[dict[str, str]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    model_used: Mapped[str] = mapped_column(String(100), nullable=False)
    human_approved: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class GeneratedTitle(Base):
    """13. Kandidat judul video YouTube yang dihasilkan untuk sebuah content brief."""

    __tablename__ = "generated_titles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    brief_id: Mapped[int] = mapped_column(
        ForeignKey("content_briefs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    topic_id: Mapped[int] = mapped_column(
        ForeignKey("topics.id", ondelete="CASCADE"), nullable=False, index=True
    )
    rank_order: Mapped[int] = mapped_column(Integer, nullable=False)
    title_text: Mapped[str] = mapped_column(String(255), nullable=False)
    psychological_angle: Mapped[str | None] = mapped_column(String(100), nullable=True)
    character_count: Mapped[int] = mapped_column(Integer, nullable=False)
    is_selected_for_production: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ContentProject(Base):
    """14. Manajemen alur proyek produksi konten internal (jembatan API ke Animation Studio)."""

    __tablename__ = "content_projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    topic_id: Mapped[int] = mapped_column(
        ForeignKey("topics.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    brief_id: Mapped[int | None] = mapped_column(
        ForeignKey("content_briefs.id", ondelete="SET NULL"), nullable=True
    )
    selected_title: Mapped[str] = mapped_column(String(255), nullable=False)
    production_status: Mapped[str] = mapped_column(
        String(32), default="planned", nullable=False, index=True
    )
    target_duration_seconds: Mapped[int] = mapped_column(Integer, default=600, nullable=False)
    external_studio_project_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    human_publish_approved: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class PublishedVideo(Base):
    """15. Registri video resmi kanal FizzleTheory yang telah dipublikasikan."""

    __tablename__ = "published_videos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("content_projects.id", ondelete="SET NULL"), nullable=True
    )
    topic_id: Mapped[int | None] = mapped_column(
        ForeignKey("topics.id", ondelete="SET NULL"), nullable=True, index=True
    )
    youtube_video_id: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    published_title: Mapped[str] = mapped_column(String(255), nullable=False)
    duration_seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class YouTubeMetric(Base):
    """16. Snapshot performa analitik pihak pertama via YouTube Analytics API (CHANNEL_LEARNING)."""

    __tablename__ = "youtube_metrics"
    __table_args__ = (
        Index("ix_yt_metrics_video_snapshot", "published_video_id", "snapshot_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    published_video_id: Mapped[int] = mapped_column(
        ForeignKey("published_videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    snapshot_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    video_age_days: Mapped[int] = mapped_column(Integer, nullable=False)

    impressions: Mapped[int | None] = mapped_column(Integer, nullable=True)
    impressions_ctr: Mapped[float | None] = mapped_column(Float, nullable=True)
    views: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    watch_time_minutes: Mapped[float | None] = mapped_column(Float, nullable=True)
    average_view_duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    average_percentage_viewed: Mapped[float | None] = mapped_column(Float, nullable=True)
    likes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    comments: Mapped[int | None] = mapped_column(Integer, nullable=True)
    subscribers_gained: Mapped[int | None] = mapped_column(Integer, nullable=True)
    traffic_sources_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    source_id: Mapped[int | None] = mapped_column(ForeignKey("data_sources.id"), nullable=True)
    collected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AIUsageLog(Base):
    """17. Audit penggunaan LLM, cache hit, pelacakan token, dan penegakan FREE_ONLY_MODE."""

    __tablename__ = "ai_usage_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    prompt_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="success", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
