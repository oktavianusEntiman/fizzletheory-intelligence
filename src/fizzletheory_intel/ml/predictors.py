"""Model 3, 4 & 5: Prediksi peluang topik, performa video, dan kelas performa.

Menegakkan pemisahan data publik vs analitik kanal, validasi kronologis,
perbandingan wajib terhadap baseline sederhana, dan fallback rule-based saat cold-start.
"""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    root_mean_squared_error,
)

from fizzletheory_intel.core.config import PROJECT_ROOT
from fizzletheory_intel.core.logger import get_logger

logger = get_logger(__name__)

MIN_TRAIN_SAMPLES = 20

VIDEO_FEATURE_COLS = [
    "duration_seconds",
    "age_days",
    "title_length",
    "has_question_mark",
]


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Menghitung Weighted Absolute Percentage Error (WAPE)."""
    denom = float(np.sum(np.abs(y_true)))
    if denom == 0.0:
        return 0.0
    return round(float(np.sum(np.abs(y_true - y_pred)) / denom), 4)


def prepare_video_ml_dataset(videos_df: pd.DataFrame) -> pd.DataFrame:
    """Menyiapkan fitur numerik bebas data-leakage dari snapshot video publik."""
    if videos_df.empty:
        return pd.DataFrame()

    df = videos_df.copy()
    df["duration_seconds"] = df["duration_seconds"].fillna(600).astype(float)
    df["age_days"] = df["age_days"].fillna(30.0).astype(float)
    df["title_length"] = df["title"].fillna("").astype(str).str.len().astype(float)
    df["has_question_mark"] = df["title"].fillna("").astype(str).str.contains(r"\?").astype(float)
    df["log_views"] = np.log1p(df["view_count"].clip(lower=0).astype(float))

    # Label target berbasis kuantil historis aktual (bukan label buatan LLM)
    median_vpd = float(df["views_per_day_proxy"].median()) if len(df) > 0 else 0.0
    df["is_high_opportunity"] = (df["views_per_day_proxy"] >= median_vpd).astype(int)

    q75 = float(df["views_per_day_proxy"].quantile(0.75)) if len(df) > 0 else 0.0
    q25 = float(df["views_per_day_proxy"].quantile(0.25)) if len(df) > 0 else 0.0

    def _perf_band(vpd: float) -> str:
        if vpd >= q75:
            return "above_baseline"
        if vpd <= q25:
            return "below_baseline"
        return "near_baseline"

    df["performance_band"] = df["views_per_day_proxy"].apply(_perf_band)
    return df.sort_values("published_at").reset_index(drop=True)


class VideoIntelligenceMLSuite:
    """Melatih, mengevaluasi secara kronologis, dan menjalankan inferensi model ML."""

    def __init__(self, random_seed: int = 42) -> None:
        self.random_seed = random_seed

    def train_and_evaluate_opportunity_classifier(
        self,
        videos_df: pd.DataFrame,
    ) -> dict[str, Any]:
        """Model 3: Klasifikasi probabilitas peluang tinggi (LightGBM vs Dummy Baseline)."""
        dataset = prepare_video_ml_dataset(videos_df)
        if len(dataset) < MIN_TRAIN_SAMPLES or dataset["is_high_opportunity"].nunique() < 2:
            return {
                "status": "insufficient_samples",
                "sample_size": len(dataset),
                "beats_baseline": False,
                "model_type": "rule_based_cold_start_proxy",
            }

        # Chronological split: 80% data terlama untuk train, 20% terbaru untuk validasi
        split_idx = int(len(dataset) * 0.8)
        train_df = dataset.iloc[:split_idx]
        test_df = dataset.iloc[split_idx:]

        if len(test_df) < 3 or test_df["is_high_opportunity"].nunique() < 2:
            return {
                "status": "insufficient_holdout_diversity",
                "sample_size": len(dataset),
                "beats_baseline": False,
                "model_type": "rule_based_cold_start_proxy",
            }

        X_train, y_train = train_df[VIDEO_FEATURE_COLS], train_df["is_high_opportunity"]
        X_test, y_test = test_df[VIDEO_FEATURE_COLS], test_df["is_high_opportunity"]

        baseline = DummyClassifier(strategy="most_frequent", random_state=self.random_seed)
        baseline.fit(X_train, y_train)
        base_preds = baseline.predict(X_test)
        base_f1 = float(f1_score(y_test, base_preds, zero_division=0))

        clf = LGBMClassifier(
            n_estimators=50,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=3,
            random_state=self.random_seed,
            verbose=-1,
        )
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        probs = clf.predict_proba(X_test)[:, 1]

        prec = round(float(precision_score(y_test, preds, zero_division=0)), 4)
        rec = round(float(recall_score(y_test, preds, zero_division=0)), 4)
        f1 = round(float(f1_score(y_test, preds, zero_division=0)), 4)
        pr_auc = round(float(average_precision_score(y_test, probs)), 4)
        brier = round(float(brier_score_loss(y_test, probs)), 4)
        beats = bool(f1 >= base_f1)

        importances = dict(
            zip(VIDEO_FEATURE_COLS, [round(float(x), 4) for x in clf.feature_importances_], strict=True)
        )

        artifact_rel = str(Path("models") / "opportunity_lgbm_clf_v1.joblib")
        artifact_full = PROJECT_ROOT / artifact_rel
        artifact_full.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": clf,
                "baseline": baseline,
                "feature_cols": VIDEO_FEATURE_COLS,
                "use_lgbm": beats,
            },
            artifact_full,
        )

        return {
            "status": "trained",
            "model_name": "topic_opportunity_lgbm_clf",
            "algorithm": "LGBMClassifier" if beats else "DummyClassifierBaseline",
            "version": "v1.0",
            "artifact_path": artifact_rel,
            "sample_size": len(dataset),
            "holdout_size": len(test_df),
            "precision_score": prec,
            "recall_score": rec,
            "f1_score": f1,
            "pr_auc": pr_auc,
            "brier_calibration_score": brier,
            "baseline_f1": round(base_f1, 4),
            "beats_baseline": beats,
            "feature_importance": importances,
        }

    def train_and_evaluate_views_regressor(
        self,
        videos_df: pd.DataFrame,
    ) -> dict[str, Any]:
        """Model 4: Prediksi log-views video publik dengan validasi kronologis."""
        dataset = prepare_video_ml_dataset(videos_df)
        if len(dataset) < MIN_TRAIN_SAMPLES:
            return {
                "status": "insufficient_samples",
                "sample_size": len(dataset),
                "beats_baseline": False,
                "model_type": "median_proxy_baseline",
            }

        split_idx = int(len(dataset) * 0.8)
        train_df = dataset.iloc[:split_idx]
        test_df = dataset.iloc[split_idx:]
        if len(test_df) < 3:
            return {
                "status": "insufficient_holdout",
                "sample_size": len(dataset),
                "beats_baseline": False,
                "model_type": "median_proxy_baseline",
            }

        X_train, y_train = train_df[VIDEO_FEATURE_COLS], train_df["log_views"]
        X_test, y_test = test_df[VIDEO_FEATURE_COLS], test_df["log_views"]

        baseline = DummyRegressor(strategy="median")
        baseline.fit(X_train, y_train)
        base_preds = baseline.predict(X_test)
        base_mae = float(mean_absolute_error(y_test, base_preds))

        reg = LGBMRegressor(
            n_estimators=50,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=3,
            random_state=self.random_seed,
            verbose=-1,
        )
        reg.fit(X_train, y_train)
        preds = reg.predict(X_test)

        mae = round(float(mean_absolute_error(y_test, preds)), 4)
        rmse = round(float(root_mean_squared_error(y_test, preds)), 4)
        wape = compute_wape(y_test.to_numpy(), preds)
        beats = bool(mae < base_mae)

        importances = dict(
            zip(VIDEO_FEATURE_COLS, [round(float(x), 4) for x in reg.feature_importances_], strict=True)
        )

        artifact_rel = str(Path("models") / "video_views_lgbm_reg_v1.joblib")
        artifact_full = PROJECT_ROOT / artifact_rel
        artifact_full.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": reg,
                "baseline": baseline,
                "feature_cols": VIDEO_FEATURE_COLS,
                "use_lgbm": beats,
            },
            artifact_full,
        )

        return {
            "status": "trained",
            "model_name": "video_views_lgbm_reg",
            "algorithm": "LGBMRegressor" if beats else "DummyMedianBaseline",
            "version": "v1.0",
            "artifact_path": artifact_rel,
            "sample_size": len(dataset),
            "holdout_size": len(test_df),
            "mae": mae,
            "rmse": rmse,
            "wape": wape,
            "baseline_mae": round(base_mae, 4),
            "beats_baseline": beats,
            "feature_importance": importances,
        }

    @staticmethod
    def classify_performance_band(
        topic_median_vpd: float | None,
        global_q25_vpd: float,
        global_q75_vpd: float,
    ) -> str:
        """Model 5: Klasifikasi kelas performa topik terhadap baseline domain."""
        if topic_median_vpd is None:
            return "unverified_cold_start"
        if topic_median_vpd >= global_q75_vpd:
            return "above_baseline"
        if topic_median_vpd <= global_q25_vpd:
            return "below_baseline"
        return "near_baseline"
