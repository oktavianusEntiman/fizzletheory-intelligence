"""Orkestrator end-to-end untuk Feature Engineering, Opportunity Scoring, dan ML."""

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from fizzletheory_intel.core.config import AppSettings, get_settings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.models import (
    MLPrediction,
    ModelEvaluation,
    ModelRegistry,
    Topic,
    TopicFeature,
)
from fizzletheory_intel.features.engineering import TopicFeatureBuilder
from fizzletheory_intel.intelligence.scoring import OpportunityScoringEngine
from fizzletheory_intel.ml.clustering import TopicClusterer
from fizzletheory_intel.ml.predictors import VideoIntelligenceMLSuite
from fizzletheory_intel.ml.trend_model import TrendMomentumAnalyzer
from fizzletheory_intel.processing.cleaner import DataProcessor

logger = get_logger(__name__)


class IntelligenceMLPipeline:
    """Menjalankan siklus pemrosesan fitur, penilaian peluang, dan inferensi ML."""

    def __init__(self, session: Session, settings: AppSettings | None = None) -> None:
        self.session = session
        self.settings = settings or get_settings()
        self.processor = DataProcessor(session)
        self.feature_builder = TopicFeatureBuilder(self.settings)
        self.scoring_engine = OpportunityScoringEngine(self.settings)
        self.clusterer = TopicClusterer(random_seed=42)
        self.trend_analyzer = TrendMomentumAnalyzer()
        self.ml_suite = VideoIntelligenceMLSuite(random_seed=42)

    def _upsert_model_record(
        self,
        model_name: str,
        model_task: str,
        algorithm: str,
        version: str,
        artifact_path: str,
        sample_count: int,
        is_active: bool,
        feature_cols: list[str] | None = None,
    ) -> ModelRegistry:
        """Mencatat atau memperbarui entri model pada model_registry."""
        reg = self.session.scalar(
            select(ModelRegistry).where(
                ModelRegistry.model_name == model_name,
                ModelRegistry.version == version,
            )
        )
        if reg is None:
            reg = ModelRegistry(
                model_name=model_name,
                model_task=model_task,
                algorithm=algorithm,
                version=version,
                training_mode=self.settings.operation_mode,
                artifact_path=artifact_path,
                feature_columns_json=feature_cols,
                training_sample_count=sample_count,
                is_active_production=is_active,
            )
            self.session.add(reg)
            self.session.flush()
        else:
            reg.algorithm = algorithm
            reg.artifact_path = artifact_path
            reg.training_sample_count = sample_count
            reg.is_active_production = is_active
        return reg

    def run(self) -> dict[str, Any]:
        """Menjalankan seluruh tahap fitur, clustering, scoring, dan ML secara berurutan."""
        topics_df = self.processor.get_clean_topics_df()
        keywords_df = self.processor.get_clean_keywords_df()
        trends_df = self.processor.get_clean_trends_df()
        videos_df = self.processor.get_latest_competitor_videos_df()

        if topics_df.empty:
            logger.warning("Tidak ada topik di database. Jalankan ingestion terlebih dahulu.")
            return {"topics_processed": 0, "status": "no_topics"}

        # 1. Model 1: Topic Clustering
        cluster_res = self.clusterer.fit_predict(topics_df)
        cluster_artifact = self.clusterer.save_artifact()
        self._upsert_model_record(
            model_name=self.clusterer.MODEL_NAME,
            model_task="clustering",
            algorithm="TFIDF_KMeans",
            version=self.clusterer.VERSION,
            artifact_path=cluster_artifact,
            sample_count=len(topics_df),
            is_active=True,
        )
        for item in cluster_res["assignments"]:
            topic_obj = self.session.get(Topic, item["topic_id"])
            if topic_obj is not None:
                topic_obj.subtopic_cluster_id = item["cluster_id"]
                topic_obj.subtopic_cluster_label = item["cluster_label"]
                topic_obj.status = "analyzed"

        # 2. Feature Engineering & Opportunity Scoring
        features_df = self.feature_builder.build_features_df(
            topics_df=topics_df,
            keywords_df=keywords_df,
            trends_df=trends_df,
            videos_df=videos_df,
        )
        scored_df = self.scoring_engine.score_dataframe(features_df)

        # Simpan snapshot fitur & skor ke tabel topic_features (append-only)
        for row in scored_df.to_dict(orient="records"):
            tf_record = TopicFeature(
                topic_id=int(row["topic_id"]),
                feature_set_version=str(row["feature_set_version"]),
                operation_mode=str(row["operation_mode"]),
                search_interest_mean=row.get("search_interest_mean"),
                trend_slope_30d=row.get("trend_slope_30d"),
                trend_acceleration=row.get("trend_acceleration"),
                competitor_median_views=row.get("competitor_median_views"),
                competitor_median_views_per_day=row.get("competitor_median_views_per_day"),
                competitor_median_age_days=row.get("competitor_median_age_days"),
                competition_density_score=row.get("competition_density_score"),
                niche_semantic_similarity=row.get("niche_semantic_similarity"),
                data_completeness_ratio=float(row["data_completeness_ratio"]),
                demand_potential_score=float(row["demand_potential_score"]),
                trend_momentum_score=float(row["trend_momentum_score"]),
                content_relevance_score=float(row["content_relevance_score"]),
                competitive_attractiveness_score=float(row["competitive_attractiveness_score"]),
                data_reliability_score=float(row["data_reliability_score"]),
                overall_opportunity_score=float(row["overall_opportunity_score"]),
                confidence_level=str(row["confidence_level"]),
                data_limitations_notes="; ".join(row.get("data_limitations", [])),
                raw_features_json={
                    "keyword_count": int(row.get("keyword_count", 0)),
                    "competitor_video_count": int(row.get("competitor_video_count", 0)),
                    "recommended_next_action": row.get("recommended_next_action"),
                },
            )
            self.session.add(tf_record)

        # 3. Model 2: Evaluasi Baseline Tren
        trend_eval = self.trend_analyzer.evaluate_baseline_mae(trends_df)

        # 4. Model 3 & 4: Pelatihan & Evaluasi Kronologis LightGBM (jika sampel mencukupi)
        clf_eval = self.ml_suite.train_and_evaluate_opportunity_classifier(videos_df)
        reg_eval = self.ml_suite.train_and_evaluate_views_regressor(videos_df)

        if clf_eval.get("status") == "trained":
            reg_clf = self._upsert_model_record(
                model_name=clf_eval["model_name"],
                model_task="opportunity_clf",
                algorithm=clf_eval["algorithm"],
                version=clf_eval["version"],
                artifact_path=clf_eval["artifact_path"],
                sample_count=clf_eval["sample_size"],
                is_active=clf_eval["beats_baseline"],
            )
            self.session.add(
                ModelEvaluation(
                    model_id=reg_clf.id,
                    sample_size=clf_eval["holdout_size"],
                    precision_score=clf_eval["precision_score"],
                    recall_score=clf_eval["recall_score"],
                    f1_score=clf_eval["f1_score"],
                    pr_auc=clf_eval["pr_auc"],
                    brier_calibration_score=clf_eval["brier_calibration_score"],
                    baseline_comparison_json={"baseline_f1": clf_eval["baseline_f1"]},
                    feature_importance_json=clf_eval["feature_importance"],
                    beats_baseline=clf_eval["beats_baseline"],
                )
            )

        if reg_eval.get("status") == "trained":
            reg_views = self._upsert_model_record(
                model_name=reg_eval["model_name"],
                model_task="performance_reg",
                algorithm=reg_eval["algorithm"],
                version=reg_eval["version"],
                artifact_path=reg_eval["artifact_path"],
                sample_count=reg_eval["sample_size"],
                is_active=reg_eval["beats_baseline"],
            )
            self.session.add(
                ModelEvaluation(
                    model_id=reg_views.id,
                    sample_size=reg_eval["holdout_size"],
                    mae=reg_eval["mae"],
                    rmse=reg_eval["rmse"],
                    wape=reg_eval["wape"],
                    baseline_comparison_json={"baseline_mae": reg_eval["baseline_mae"]},
                    feature_importance_json=reg_eval["feature_importance"],
                    beats_baseline=reg_eval["beats_baseline"],
                )
            )

        # 5. Model 5 & Inferensi Prediksi Peluang per Topik (disimpan ke ml_predictions)
        if not videos_df.empty and len(videos_df) >= 4:
            q25_vpd = float(videos_df["views_per_day_proxy"].quantile(0.25))
            q75_vpd = float(videos_df["views_per_day_proxy"].quantile(0.75))
        else:
            q25_vpd, q75_vpd = 50.0, 500.0

        pred_mode = (
            "COLD_START_PROXY"
            if self.settings.operation_mode == "COLD_START"
            else "CHANNEL_LEARNING_MODEL"
        )

        for row in scored_df.to_dict(orient="records"):
            tid = int(row["topic_id"])
            prob_opp = round(float(row["overall_opportunity_score"]) / 100.0, 4)
            perf_band = self.ml_suite.classify_performance_band(
                row.get("competitor_median_views_per_day"),
                q25_vpd,
                q75_vpd,
            )
            self.session.add(
                MLPrediction(
                    topic_id=tid,
                    prediction_task="topic_opportunity_and_band",
                    prediction_mode=pred_mode,
                    predicted_value=float(row["overall_opportunity_score"]),
                    predicted_label=perf_band,
                    probability_score=prob_opp,
                    explanation_features_json={
                        "demand_potential_score": row["demand_potential_score"],
                        "trend_momentum_score": row["trend_momentum_score"],
                        "content_relevance_score": row["content_relevance_score"],
                        "competitive_attractiveness_score": row["competitive_attractiveness_score"],
                        "confidence_level": row["confidence_level"],
                    },
                )
            )

        self.session.flush()
        top_topic = scored_df.iloc[0]["title"] if not scored_df.empty else "N/A"
        top_score = float(scored_df.iloc[0]["overall_opportunity_score"]) if not scored_df.empty else 0.0

        return {
            "status": "success",
            "topics_processed": len(scored_df),
            "clusters_created": cluster_res["n_clusters"],
            "top_opportunity_topic": top_topic,
            "top_opportunity_score": top_score,
            "trend_baseline_eval": trend_eval,
            "opportunity_clf_status": clf_eval.get("status"),
            "views_reg_status": reg_eval.get("status"),
        }
