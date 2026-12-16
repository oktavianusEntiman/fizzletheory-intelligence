"""Opportunity Scoring Engine berbasis bobot terkonfigurasi dan keandalan data."""

import math
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from fizzletheory_intel.core.config import AppSettings, get_settings


class OpportunityScoreBreakdown(BaseModel):
    """Hasil penilaian peluang terukur untuk satu topik."""

    topic_id: int
    demand_potential_score: float = Field(ge=0.0, le=100.0)
    trend_momentum_score: float = Field(ge=0.0, le=100.0)
    content_relevance_score: float = Field(ge=0.0, le=100.0)
    competitive_attractiveness_score: float = Field(ge=0.0, le=100.0)
    data_reliability_score: float = Field(ge=0.0, le=100.0)
    overall_opportunity_score: float = Field(ge=0.0, le=100.0)
    confidence_level: str  # low, medium, high
    evidence_summary: str
    data_limitations: list[str]
    recommended_next_action: str


class OpportunityScoringEngine:
    """Menghitung skor peluang topik (0-100) tanpa memperlakukan missing data sebagai nol buta."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    @staticmethod
    def _normalize_demand(
        search_interest_mean: float | None,
        comp_median_vpd: float | None,
        kw_count: int,
    ) -> float:
        """Menghitung komponen Demand Potential (0-100) dari sinyal pencarian & permintaan."""
        signals: list[float] = []
        if search_interest_mean is not None:
            signals.append(min(100.0, max(0.0, search_interest_mean)))
        if comp_median_vpd is not None and comp_median_vpd > 0:
            # Skala logaritmik views/hari kompetitor (10 vpd -> ~33, 1000 vpd -> ~100)
            log_score = min(100.0, max(10.0, math.log10(comp_median_vpd + 1.0) * 33.3))
            signals.append(log_score)
        if kw_count > 0:
            signals.append(min(100.0, 35.0 + kw_count * 6.0))

        if not signals:
            return 35.0  # Nilai netral konservatif saat data belum terkumpul
        return round(sum(signals) / len(signals), 2)

    @staticmethod
    def _normalize_momentum(
        trend_slope: float | None,
        trend_accel: float | None,
    ) -> float:
        """Menghitung komponen Trend Momentum (0-100); 50.0 = stagnan/netral."""
        if trend_slope is None:
            return 50.0
        accel = trend_accel or 0.0
        raw = 50.0 + (trend_slope * 8.0) + (accel * 4.0)
        return round(min(100.0, max(0.0, raw)), 2)

    @staticmethod
    def _normalize_competitive_attractiveness(
        competition_density: float | None,
        comp_median_age_days: float | None,
        comp_median_views: float | None,
    ) -> float:
        """Menilai peluang celah kompetisi (0-100).

        Topik dengan demand terbukti tetapi video kompetitor sudah tua (>365 hari)
        atau kepadatan rendah mendapat skor daya tarik lebih tinggi.
        """
        if competition_density is None:
            return 50.0

        base_openness = 100.0 - competition_density
        age_bonus = 0.0
        if comp_median_age_days is not None and comp_median_age_days > 365:
            age_bonus = 15.0  # Peluang pembaruan konten (fresh 2D explainer)
        demand_validation_bonus = 10.0 if (comp_median_views or 0) >= 50000 else 0.0

        score = (base_openness * 0.75) + age_bonus + demand_validation_bonus
        return round(min(100.0, max(5.0, score)), 2)

    def score_topic_row(self, row: dict[str, Any]) -> OpportunityScoreBreakdown:
        """Menghitung rincian skor peluang untuk satu baris fitur topik."""
        weights = self.settings.domain.opportunity_scoring.weights
        limitations: list[str] = []

        demand = self._normalize_demand(
            row.get("search_interest_mean"),
            row.get("competitor_median_views_per_day"),
            int(row.get("keyword_count", 0)),
        )
        momentum = self._normalize_momentum(
            row.get("trend_slope_30d"),
            row.get("trend_acceleration"),
        )
        relevance = round(
            min(100.0, max(0.0, float(row.get("niche_semantic_similarity") or 50.0))), 2
        )
        comp_attract = self._normalize_competitive_attractiveness(
            row.get("competition_density_score"),
            row.get("competitor_median_age_days"),
            row.get("competitor_median_views"),
        )

        completeness = float(row.get("data_completeness_ratio", 0.0))
        reliability = round(min(100.0, max(10.0, completeness * 100.0)), 2)

        if not row.get("has_trends_data"):
            limitations.append("Data deret waktu Google Trends belum tersedia (menggunakan proksi).")
        if int(row.get("competitor_video_count", 0)) == 0:
            limitations.append("Belum ada sampel video kompetitor dari YouTube Data API v3.")
        if self.settings.operation_mode == "COLD_START":
            limitations.append("Beroperasi dalam COLD_START MODE (belum ada analitik kanal FizzleTheory).")

        weighted_sum = (
            demand * weights.demand_potential
            + momentum * weights.trend_momentum
            + relevance * weights.content_relevance
            + comp_attract * weights.competitive_attractiveness
            + reliability * weights.data_reliability
        )

        # Terapkan penalti ringan yang terukur jika pilar data hilang
        missing_pillars = max(0.0, 1.0 - completeness)
        penalty_factor = 1.0 - (
            missing_pillars * self.settings.domain.opportunity_scoring.missing_data_penalty
        )
        overall = round(min(100.0, max(0.0, weighted_sum * penalty_factor)), 2)

        if completeness >= 0.99:
            confidence = "high"
        elif completeness >= 0.60:
            confidence = "medium"
        else:
            confidence = "low"

        if overall >= 72.0 and confidence in {"medium", "high"}:
            action = "PRIORITIZE_FOR_BRIEF: Buat Content Brief & 5 kandidat judul AI."
        elif overall >= 55.0:
            action = "COLLECT_MORE_EVIDENCE: Lengkapi data Trends/Kompetitor sebelum produksi."
        else:
            action = "MONITOR_ONLY: Pantau pergerakan tren mingguan."

        evidence = (
            f"Demand={demand:.1f}, Momentum={momentum:.1f}, Relevance={relevance:.1f}, "
            f"CompAttract={comp_attract:.1f}, Reliability={reliability:.1f}"
        )

        return OpportunityScoreBreakdown(
            topic_id=int(row["topic_id"]),
            demand_potential_score=demand,
            trend_momentum_score=momentum,
            content_relevance_score=relevance,
            competitive_attractiveness_score=comp_attract,
            data_reliability_score=reliability,
            overall_opportunity_score=overall,
            confidence_level=confidence,
            evidence_summary=evidence,
            data_limitations=limitations,
            recommended_next_action=action,
        )

    def score_dataframe(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Menghitung skor peluang untuk seluruh baris dalam DataFrame fitur."""
        if features_df.empty:
            return features_df.copy()

        breakdowns = [
            self.score_topic_row(row).model_dump()
            for row in features_df.to_dict(orient="records")
        ]
        scores_df = pd.DataFrame(breakdowns)
        merged = features_df.merge(scores_df, on="topic_id", how="left")
        return merged.sort_values("overall_opportunity_score", ascending=False).reset_index(drop=True)
