"""Model 2: Analisis tren deret waktu & deteksi momentum dengan penjagaan jumlah sampel."""

from typing import Any

import numpy as np
import pandas as pd

from fizzletheory_intel.features.engineering import compute_linear_slope

MIN_OBSERVATIONS_FOR_FORECAST = 8


class TrendMomentumAnalyzer:
    """Menganalisis arah tren dan momentum jangka pendek secara statistik tanpa overclaiming."""

    MODEL_NAME = "trend_momentum_statistical_ols"
    VERSION = "v1.0"

    def analyze_keyword_series(self, series_df: pd.DataFrame) -> dict[str, Any]:
        """Mengevaluasi satu deret waktu kata kunci dari Google Trends."""
        if series_df.empty:
            return {
                "direction": "insufficient_data",
                "slope": 0.0,
                "short_term_estimate": None,
                "confidence": "low",
                "sample_count": 0,
            }

        ordered = series_df.sort_values("trend_date")
        values = ordered["interest_score"].astype(float).tolist()
        n = len(values)
        slope = compute_linear_slope(values[-12:] if n >= 12 else values)
        mean_val = float(np.mean(values))

        if n < MIN_OBSERVATIONS_FOR_FORECAST:
            return {
                "direction": "insufficient_observations",
                "slope": slope,
                "short_term_estimate": round(mean_val, 2),
                "confidence": "low",
                "sample_count": n,
            }

        if slope >= 0.75:
            direction = "rising"
        elif slope <= -0.75:
            direction = "declining"
        else:
            direction = "stable"

        # Estimasi momentum 1 langkah ke depan (dibatasi 0-100)
        next_step_est = round(min(100.0, max(0.0, values[-1] + slope)), 2)
        confidence = "high" if n >= 24 else "medium"

        return {
            "direction": direction,
            "slope": slope,
            "short_term_estimate": next_step_est,
            "confidence": confidence,
            "sample_count": n,
        }

    def evaluate_baseline_mae(self, trends_df: pd.DataFrame) -> dict[str, Any]:
        """Mengukur akurasi one-step-ahead OLS trend vs naive last-value baseline."""
        if trends_df.empty:
            return {"sample_size": 0, "mae": None, "baseline_mae": None, "beats_baseline": False}

        ols_errors: list[float] = []
        naive_errors: list[float] = []

        for _, group in trends_df.groupby("keyword_text"):
            vals = group.sort_values("trend_date")["interest_score"].astype(float).tolist()
            if len(vals) < MIN_OBSERVATIONS_FOR_FORECAST:
                continue
            train_vals = vals[:-1]
            actual_last = vals[-1]

            naive_pred = train_vals[-1]
            slope = compute_linear_slope(train_vals[-8:])
            ols_pred = min(100.0, max(0.0, train_vals[-1] + slope))

            naive_errors.append(abs(actual_last - naive_pred))
            ols_errors.append(abs(actual_last - ols_pred))

        if not ols_errors:
            return {"sample_size": 0, "mae": None, "baseline_mae": None, "beats_baseline": False}

        mae = round(float(np.mean(ols_errors)), 4)
        base_mae = round(float(np.mean(naive_errors)), 4)
        return {
            "sample_size": len(ols_errors),
            "mae": mae,
            "baseline_mae": base_mae,
            "beats_baseline": bool(mae <= base_mae),
        }
