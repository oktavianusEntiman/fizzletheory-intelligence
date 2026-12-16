"""Rekayasa fitur (Feature Engineering) deterministik untuk topik dan performa video."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from fizzletheory_intel.core.config import AppSettings, get_settings


def compute_linear_slope(values: list[float]) -> float:
    """Menghitung kemiringan tren linier (OLS slope) terstandar dari deret waktu."""
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    y = np.array(values, dtype=float)
    x_mean = x.mean()
    y_mean = y.mean()
    denom = float(np.sum((x - x_mean) ** 2))
    if denom == 0.0:
        return 0.0
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
    return round(slope, 4)


def compute_niche_relevance(topic_texts: list[str], settings: AppSettings) -> list[float]:
    """Menghitung skor relevansi semantik (0-100) topik terhadap profil niche FizzleTheory."""
    if not topic_texts:
        return []

    profile = settings.domain.channel_profile
    reference_corpus = " ".join(
        profile.niches
        + profile.seed_keywords
        + [profile.format, "science curiosity biology physics psychology everyday phenomena"]
    ).lower()

    corpus = [reference_corpus] + [t.lower() for t in topic_texts]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(corpus)
    sims = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    # Skalakan kesamaan TF-IDF ke rentang 0-100 yang terkalibrasi untuk domain sains
    scores = [round(float(min(100.0, max(15.0, (s * 220.0) + 25.0))), 2) for s in sims]
    return scores


class TopicFeatureBuilder:
    """Membangun matriks fitur per topik dengan penanganan missing data eksplisit."""

    FEATURE_VERSION = "v1.0"

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()

    def build_features_df(
        self,
        topics_df: pd.DataFrame,
        keywords_df: pd.DataFrame,
        trends_df: pd.DataFrame,
        videos_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Menghasilkan DataFrame fitur lengkap untuk seluruh topik di database."""
        if topics_df.empty:
            return pd.DataFrame()

        relevance_scores = compute_niche_relevance(
            topics_df["title"].tolist(), self.settings
        )
        records: list[dict[str, object]] = []

        for idx, topic_row in topics_df.iterrows():
            tid = int(topic_row["topic_id"])
            title_lower = str(topic_row["title"]).lower()

            # 1. Sinyal Kata Kunci & Autocomplete
            topic_kws = (
                keywords_df[keywords_df["topic_id"] == tid]
                if not keywords_df.empty
                else pd.DataFrame()
            )
            kw_count = len(topic_kws)
            kw_proxy_mean = (
                float(topic_kws["search_interest_index"].dropna().mean())
                if not topic_kws.empty and topic_kws["search_interest_index"].notna().any()
                else None
            )

            # 2. Sinyal Google Trends
            topic_trends = pd.DataFrame()
            if not trends_df.empty:
                matched_kw_texts = set(topic_kws["keyword_text"].tolist()) if not topic_kws.empty else set()
                matched_kw_texts.add(title_lower)
                topic_trends = trends_df[trends_df["keyword_text"].isin(matched_kw_texts)]

            search_interest_mean: float | None = None
            trend_slope_30d: float | None = None
            trend_acceleration: float | None = None

            if not topic_trends.empty:
                agg_series = (
                    topic_trends.groupby("trend_date")["interest_score"]
                    .mean()
                    .sort_index()
                    .tolist()
                )
                search_interest_mean = round(float(np.mean(agg_series)), 2)
                recent_window = agg_series[-8:] if len(agg_series) >= 8 else agg_series
                trend_slope_30d = compute_linear_slope(recent_window)
                if len(agg_series) >= 6:
                    mid = len(agg_series) // 2
                    first_half_slope = compute_linear_slope(agg_series[:mid])
                    second_half_slope = compute_linear_slope(agg_series[mid:])
                    trend_acceleration = round(second_half_slope - first_half_slope, 4)
                else:
                    trend_acceleration = 0.0
            elif kw_proxy_mean is not None:
                # Gunakan proksi autocomplete secara eksplisit (bukan data palsu)
                search_interest_mean = round(kw_proxy_mean * 0.65, 2)

            # 3. Sinyal Kompetitor Publik
            topic_vids = (
                videos_df[videos_df["topic_id"] == tid]
                if not videos_df.empty
                else pd.DataFrame()
            )
            comp_video_count = len(topic_vids)
            comp_median_views: float | None = None
            comp_median_vpd: float | None = None
            comp_median_age: float | None = None
            competition_density: float | None = None

            if comp_video_count > 0:
                comp_median_views = round(float(topic_vids["view_count"].median()), 2)
                comp_median_vpd = round(float(topic_vids["views_per_day_proxy"].median()), 2)
                comp_median_age = round(float(topic_vids["age_days"].median()), 2)
                # Kepadatan kompetisi (0-100): semakin banyak video & semakin baru, semakin padat
                freshness_factor = 1.0 if comp_median_age < 90 else 0.7
                raw_density = min(100.0, (comp_video_count * 6.5) * freshness_factor)
                competition_density = round(raw_density, 2)

            # 4. Rasio kelengkapan sumber sinyal (dari 3 pilar: keywords, trends, competitor videos)
            available_pillars = sum(
                [
                    1 if kw_count > 0 else 0,
                    1 if not topic_trends.empty else 0,
                    1 if comp_video_count > 0 else 0,
                ]
            )
            completeness_ratio = round(available_pillars / 3.0, 4)

            records.append(
                {
                    "topic_id": tid,
                    "title": topic_row["title"],
                    "niche_category": topic_row["niche_category"],
                    "feature_set_version": self.FEATURE_VERSION,
                    "operation_mode": self.settings.operation_mode,
                    "keyword_count": kw_count,
                    "competitor_video_count": comp_video_count,
                    "has_trends_data": not topic_trends.empty,
                    "search_interest_mean": search_interest_mean,
                    "trend_slope_30d": trend_slope_30d,
                    "trend_acceleration": trend_acceleration,
                    "competitor_median_views": comp_median_views,
                    "competitor_median_views_per_day": comp_median_vpd,
                    "competitor_median_age_days": comp_median_age,
                    "competition_density_score": competition_density,
                    "niche_semantic_similarity": relevance_scores[idx],
                    "data_completeness_ratio": completeness_ratio,
                }
            )

        return pd.DataFrame(records)
