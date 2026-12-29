"""Pengekspor Laporan Eksekutif (Markdown/JSON) & Paket Handoff untuk fun_science_studio."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from fizzletheory_intel.core.config import PROJECT_ROOT, AppSettings, get_settings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.models import (
    ContentBrief,
    GeneratedTitle,
    ModelEvaluation,
    ModelRegistry,
    Topic,
    TopicFeature,
)
from fizzletheory_intel.learning.post_publish import PostPublicationLearningEngine

logger = get_logger(__name__)


class IntelligenceReportExporter:
    """Menyusun laporan terukur dan paket JSON siap produksi untuk fun_science_studio."""

    def __init__(self, session: Session, settings: AppSettings | None = None) -> None:
        self.session = session
        self.settings = settings or get_settings()
        self.learning_engine = PostPublicationLearningEngine(session, self.settings)

    def _collect_top_topics_data(self, limit: int = 10) -> list[dict[str, Any]]:
        features = self.session.scalars(
            select(TopicFeature).order_by(TopicFeature.overall_opportunity_score.desc())
        ).all()
        seen: set[int] = set()
        rows: list[dict[str, Any]] = []

        for feat in features:
            if feat.topic_id in seen:
                continue
            seen.add(feat.topic_id)
            topic = self.session.get(Topic, feat.topic_id)
            if topic is None:
                continue

            brief = self.session.scalar(
                select(ContentBrief)
                .where(ContentBrief.topic_id == topic.id)
                .order_by(ContentBrief.created_at.desc())
            )
            top_title = None
            if brief is not None:
                gt = self.session.scalar(
                    select(GeneratedTitle)
                    .where(GeneratedTitle.brief_id == brief.id)
                    .order_by(GeneratedTitle.rank_order.asc())
                )
                top_title = gt.title_text if gt else None

            rows.append(
                {
                    "topic_id": topic.id,
                    "slug": topic.slug,
                    "title": topic.title,
                    "niche_category": topic.niche_category,
                    "cluster_label": topic.subtopic_cluster_label,
                    "overall_opportunity_score": feat.overall_opportunity_score,
                    "confidence_level": feat.confidence_level,
                    "demand_score": feat.demand_potential_score,
                    "momentum_score": feat.trend_momentum_score,
                    "relevance_score": feat.content_relevance_score,
                    "competitive_attractiveness_score": feat.competitive_attractiveness_score,
                    "data_reliability_score": feat.data_reliability_score,
                    "data_limitations": feat.data_limitations_notes,
                    "has_content_brief": brief is not None,
                    "brief_id": brief.id if brief else None,
                    "recommended_top_title": top_title,
                }
            )
            if len(rows) >= limit:
                break
        return rows

    def export_studio_handoff_package(
        self,
        topic_id: int,
        output_dir: Path | None = None,
    ) -> Path:
        """Mengekspor JSON terstandar untuk langsung dikonsumsi oleh fun_science_studio."""
        topic = self.session.get(Topic, topic_id)
        if topic is None:
            raise ValueError(f"Topic ID {topic_id} tidak ditemukan.")

        brief = self.session.scalar(
            select(ContentBrief)
            .where(ContentBrief.topic_id == topic.id)
            .order_by(ContentBrief.created_at.desc())
        )
        if brief is None:
            raise ValueError(f"Topic '{topic.title}' belum memiliki ContentBrief.")

        titles = self.session.scalars(
            select(GeneratedTitle)
            .where(GeneratedTitle.brief_id == brief.id)
            .order_by(GeneratedTitle.rank_order.asc())
        ).all()

        latest_feat = self.session.scalar(
            select(TopicFeature)
            .where(TopicFeature.topic_id == topic.id)
            .order_by(TopicFeature.computed_at.desc())
        )

        selected_title = titles[0].title_text if titles else topic.title
        now_iso = datetime.now(timezone.utc).isoformat()
        last_model = getattr(self.settings, "gemini_primary_model", "gemini-3.5-flash")
        story_struct = brief.storytelling_structure_json if isinstance(brief.storytelling_structure_json, dict) else {}
        payload = {
            "schema_version": "2.0",
            "handoff_id": f"{topic.slug}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
            "generated_at": now_iso,
            "exported_at_utc": now_iso,
            "source": "intelligence",
            "source_platform": "fizzletheory-intelligence",
            "target_pipeline": "fun_science_studio",
            "model_metadata": {
                "provider": "google",
                "model": last_model,
                "model_version": last_model,
                "generated_at": now_iso,
            },
            "topic": {
                "topic_id": topic.id,
                "topic_slug": topic.slug,
                "topic_name": topic.title,
                "niche_category": topic.niche_category,
                "selected_title": selected_title,
                "alternative_titles": [
                    {
                        "rank": t.rank_order,
                        "title": t.title_text,
                        "angle": t.psychological_angle,
                        "chars": t.character_count,
                    }
                    for t in titles
                ],
            },
            "opportunity": {
                "opportunity_score": latest_feat.overall_opportunity_score if latest_feat else None,
                "confidence_level": latest_feat.confidence_level if latest_feat else "low",
                "scoring_method": "weighted_demand_momentum_relevance_competition",
                "score_explanation": latest_feat.data_limitations_notes if latest_feat else "",
            },
            "audience": {
                "target_country": "US",
                "target_language": getattr(self.settings.domain.channel_profile, "primary_language", "en-US"),
                "target_audience": getattr(self.settings.domain.channel_profile, "target_audience", "US English curious learners"),
                "audience_pain_points": [],
                "audience_interests": [],
            },
            "content_strategy": {
                "content_brief_summary": brief.content_brief_text,
                "opening_hook": brief.opening_hook,
                "storytelling_structure": brief.storytelling_structure_json,
                "differentiation_strategy": brief.differentiation_strategy,
                "visual_metaphors": story_struct.get("visual_metaphors", []),
                "target_duration_minutes": story_struct.get("target_duration_minutes", 9.5),
            },
            "research": {
                "key_findings": [],
                "research_evidence": [],
                "scientific_verification_notes": brief.scientific_sources_json or [],
                "data_limitations": [latest_feat.data_limitations_notes] if (latest_feat and latest_feat.data_limitations_notes) else [],
                "unverified_claims": [],
                "source_references": brief.scientific_sources_json or [],
            },
            "seo": {
                "primary_keyword": brief.primary_keyword,
                "secondary_keywords": brief.secondary_keywords_json or [],
                "description": brief.seo_description,
                "tags": brief.tags_json or [],
                "chapters": brief.video_chapters_json or [],
            },
            "thumbnail": {
                "concepts": brief.thumbnail_concepts_json or [],
                "recommended_concept": (brief.thumbnail_concepts_json[0] if brief.thumbnail_concepts_json else None),
            },
            "quality_metadata": {
                "operation_mode": self.settings.operation_mode,
                "completeness": "full" if brief.scientific_sources_json else "partial",
                "confidence_notes": [],
                "warnings": [],
            },
            "channel_profile": {
                "channel_name": getattr(self.settings.domain.channel_profile, "name", "FizzleTheory"),
                "language": getattr(self.settings.domain.channel_profile, "primary_language", "en-US"),
                "target_audience": getattr(self.settings.domain.channel_profile, "target_audience", "US English curious learners"),
                "format": getattr(self.settings.domain.channel_profile, "format", "8-12 min 2D animated science explainers"),
            },
            "production_metadata": {
                "topic_id": topic.id,
                "topic_slug": topic.slug,
                "niche_category": topic.niche_category,
                "selected_title": selected_title,
                "alternative_titles": [
                    {
                        "rank": t.rank_order,
                        "title": t.title_text,
                        "angle": t.psychological_angle,
                        "chars": t.character_count,
                    }
                    for t in titles
                ],
                "primary_keyword": brief.primary_keyword,
                "secondary_keywords": brief.secondary_keywords_json,
                "seo_description": brief.seo_description,
                "tags": brief.tags_json,
                "video_chapters": brief.video_chapters_json,
            },
            "script_blueprint": {
                "opening_hook_15s": brief.opening_hook,
                "content_brief_summary": brief.content_brief_text,
                "storytelling_structure": brief.storytelling_structure_json,
                "differentiation_strategy": brief.differentiation_strategy,
                "thumbnail_concepts": brief.thumbnail_concepts_json,
                "scientific_verification_notes": brief.scientific_sources_json,
            },
            "intelligence_evidence": {
                "operation_mode": self.settings.operation_mode,
                "opportunity_score": latest_feat.overall_opportunity_score if latest_feat else None,
                "confidence_level": latest_feat.confidence_level if latest_feat else "low",
                "data_limitations": latest_feat.data_limitations_notes if latest_feat else "",
            },
        }

        target_dir = output_dir or (PROJECT_ROOT / "reports" / "studio_handoff")
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / f"{topic.slug}.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path

    def generate_executive_report(self, output_dir: Path | None = None) -> dict[str, Any]:
        """Menghasilkan laporan eksekutif Markdown & JSON serta ekspor studio handoff teratas."""
        target_dir = output_dir or (PROJECT_ROOT / "reports")
        target_dir.mkdir(parents=True, exist_ok=True)

        top_topics = self._collect_top_topics_data(limit=10)
        feedback = self.learning_engine.generate_post_publish_feedback_summary()
        active_models = self.session.scalars(
            select(ModelRegistry).where(ModelRegistry.is_active_production.is_(True))
        ).all()

        model_summaries = []
        for m in active_models:
            latest_eval = self.session.scalar(
                select(ModelEvaluation)
                .where(ModelEvaluation.model_id == m.id)
                .order_by(ModelEvaluation.evaluated_at.desc())
            )
            model_summaries.append(
                {
                    "model_name": m.model_name,
                    "algorithm": m.algorithm,
                    "version": m.version,
                    "training_samples": m.training_sample_count,
                    "beats_baseline": latest_eval.beats_baseline if latest_eval else None,
                    "f1_score": latest_eval.f1_score if latest_eval else None,
                    "mae": latest_eval.mae if latest_eval else None,
                }
            )

        handoff_files: list[str] = []
        for item in top_topics:
            if item["has_content_brief"]:
                p = self.export_studio_handoff_package(
                    topic_id=item["topic_id"], output_dir=target_dir / "studio_handoff"
                )
                handoff_files.append(str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else str(p))

        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        report_payload = {
            "generated_at_utc": generated_at,
            "operation_mode": self.settings.operation_mode,
            "top_topics": top_topics,
            "active_models": model_summaries,
            "post_publish_learning": feedback,
            "studio_handoff_files": handoff_files,
        }

        json_path = target_dir / "latest_intelligence_report.json"
        json_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        md_lines = [
            "# FizzleTheory Intelligence — Executive Content & SEO Report",
            f"- **Generated At:** {generated_at}",
            f"- **Operation Mode:** `{self.settings.operation_mode}` (`FREE_ONLY_MODE={self.settings.free_only_mode}`)",
            f"- **Channel Learning Readiness:** `{feedback['readiness']['recommended_mode']}` "
            f"({feedback['readiness']['videos_with_analytics_snapshots']}/{feedback['readiness']['required_minimum_videos']} published videos tracked)",
            "",
            "## Top Ranked Science Content Opportunities",
            "| Rank | Topic | Niche | Opportunity Score | Confidence | Top Recommended Title |",
            "|---:|---|---|---:|---|---|",
        ]
        for idx, row in enumerate(top_topics, start=1):
            rec_title = row["recommended_top_title"] or "_Run AI Strategist to generate_"
            md_lines.append(
                f"| {idx} | {row['title']} | {row['niche_category']} | "
                f"**{row['overall_opportunity_score']:.2f}** | `{row['confidence_level']}` | {rec_title} |"
            )

        md_lines.extend(
            [
                "",
                "## Data Limitations & Governance Notes",
                "- In `COLD_START` mode, scores rely strictly on public search demand, trends, and competitor proxies without fabricated channel CTR/retention.",
                "- Complex ML models (`LightGBM`) are activated only when chronological holdout evaluation beats simple baselines.",
                "",
                "## Studio Production Handoff Exports",
            ]
        )
        if handoff_files:
            for hf in handoff_files:
                md_lines.append(f"- `{hf}`")
        else:
            md_lines.append("- No content briefs exported yet.")

        md_path = target_dir / "latest_intelligence_report.md"
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return {
            "markdown_report": str(md_path),
            "json_report": str(json_path),
            "top_topics_count": len(top_topics),
            "studio_handoffs_exported": len(handoff_files),
        }
