"""Model 1: Topic Clustering untuk mengelompokkan subtopik sains & mencegah duplikasi ide."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from fizzletheory_intel.core.config import PROJECT_ROOT
from fizzletheory_intel.core.logger import get_logger

logger = get_logger(__name__)


class TopicClusterer:
    """Mengelompokkan topik sains menggunakan TF-IDF + K-Means deterministik."""

    MODEL_NAME = "topic_clusterer_tfidf_kmeans"
    VERSION = "v1.0"

    def __init__(self, random_seed: int = 42) -> None:
        self.random_seed = random_seed
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=500)
        self.kmeans: KMeans | None = None
        self.cluster_labels_map: dict[int, str] = {}

    def fit_predict(self, topics_df: pd.DataFrame, max_clusters: int = 6) -> dict[str, Any]:
        """Melatih model clustering dan mengembalikan penugasan klaster serta metrik."""
        if topics_df.empty:
            return {"assignments": [], "n_clusters": 0, "silhouette": None}

        texts = (
            topics_df["title"].fillna("") + " " + topics_df["niche_category"].fillna("")
        ).tolist()
        n_samples = len(texts)

        if n_samples < 3:
            assignments = [
                {
                    "topic_id": int(row["topic_id"]),
                    "cluster_id": 0,
                    "cluster_label": str(row["niche_category"]),
                }
                for _, row in topics_df.iterrows()
            ]
            return {"assignments": assignments, "n_clusters": 1, "silhouette": None}

        tfidf_matrix = self.vectorizer.fit_transform(texts)
        n_clusters = min(max_clusters, max(2, n_samples // 2))
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_seed, n_init=10)
        cluster_ids = self.kmeans.fit_predict(tfidf_matrix)

        feature_names = np.array(self.vectorizer.get_feature_names_out())
        for cid in range(n_clusters):
            center = self.kmeans.cluster_centers_[cid]
            top_indices = center.argsort()[::-1][:3]
            top_terms = [feature_names[i] for i in top_indices if center[i] > 0]
            self.cluster_labels_map[cid] = " / ".join(top_terms) if top_terms else f"Cluster {cid}"

        sil_score: float | None = None
        if len(set(cluster_ids)) > 1 and n_samples > len(set(cluster_ids)):
            sil_score = round(float(silhouette_score(tfidf_matrix, cluster_ids)), 4)

        assignments = []
        for idx, (_, row) in enumerate(topics_df.iterrows()):
            cid = int(cluster_ids[idx])
            assignments.append(
                {
                    "topic_id": int(row["topic_id"]),
                    "cluster_id": cid,
                    "cluster_label": self.cluster_labels_map[cid],
                }
            )

        return {
            "assignments": assignments,
            "n_clusters": n_clusters,
            "silhouette": sil_score,
        }

    def save_artifact(self, filename: str = "topic_clusterer_v1.joblib") -> str:
        """Menyimpan artefak vectorizer dan model KMeans ke folder models/."""
        out_path = PROJECT_ROOT / "models" / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "kmeans": self.kmeans,
                "cluster_labels_map": self.cluster_labels_map,
                "random_seed": self.random_seed,
            },
            out_path,
        )
        return str(Path("models") / filename)
