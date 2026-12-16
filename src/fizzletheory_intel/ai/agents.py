"""Empat Agen AI Independen dan AI Content Strategist terikat pada data ML/DB."""

import json
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from fizzletheory_intel.ai.gemini_client import FreeTierGeminiClient
from fizzletheory_intel.core.config import AppSettings, get_settings
from fizzletheory_intel.core.logger import get_logger
from fizzletheory_intel.database.models import (
    CompetitorVideo,
    ContentBrief,
    GeneratedTitle,
    Topic,
    TopicFeature,
)
from fizzletheory_intel.intelligence.seo_engine import SEOOptimizationEngine

logger = get_logger(__name__)


class TopicDiscoveryOutput(BaseModel):
    """Output terstruktur dari Agent 1: Topic Discovery & Curiosity Evaluation."""

    curiosity_angle: str
    target_audience_hook: str
    suggested_sub_questions: list[str] = Field(min_length=2, max_length=6)
    evergreen_potential_rating: str


class TrendIntelligenceOutput(BaseModel):
    """Output terstruktur dari Agent 2: Trend & Momentum Interpretation."""

    trend_classification: str
    timing_recommendation: str
    evidence_interpretation: str


class CompetitionGapOutput(BaseModel):
    """Output terstruktur dari Agent 3: Competition & Content Gap Analysis."""

    unanswered_questions: list[str] = Field(min_length=2, max_length=5)
    differentiation_strategy: str
    recommended_visual_metaphors: list[str] = Field(min_length=2, max_length=5)


class SEOOptimizationOutput(BaseModel):
    """Output terstruktur dari Agent 4: SEO, Title, Thumbnail & Hook Optimization."""

    title_candidates: list[str] = Field(min_length=3, max_length=5)
    thumbnail_concept: str
    opening_15s_hook: str
    description_lead: str
    suggested_duration_minutes: float = Field(ge=6.0, le=15.0)


class TopicDiscoveryAgent:
    """Agent 1: Mengevaluasi sudut pandang rasa ingin tahu & pertanyaan turunan topik."""

    AGENT_NAME = "TopicDiscoveryAgent"

    def __init__(self, gemini_client: FreeTierGeminiClient) -> None:
        self.gemini = gemini_client

    def evaluate(self, topic_context: dict[str, Any]) -> tuple[TopicDiscoveryOutput, str]:
        system_prompt = (
            "You are Agent 1 (TopicDiscoveryAgent) for FizzleTheory, an English 2D animated "
            "popular science YouTube channel (Kurzgesagt/TED-Ed style) targeting US audiences. "
            "Use ONLY the provided quantitative metrics. Never invent view counts or CTRs. "
            "Return strictly a JSON object with keys: curiosity_angle (string), "
            "target_audience_hook (string), suggested_sub_questions (list of 3-5 strings), "
            "evergreen_potential_rating ('high'|'medium'|'low')."
        )
        user_prompt = f"Evaluate this science topic:\n{json.dumps(topic_context, indent=2)}"

        def _fallback() -> TopicDiscoveryOutput:
            title = topic_context["title"]
            return TopicDiscoveryOutput(
                curiosity_angle=f"Uncover the surprising everyday mechanism behind {title}.",
                target_audience_hook=(
                    f"Most people experience or hear about {title}, yet the real science is counterintuitive."
                ),
                suggested_sub_questions=[
                    f"What actually triggers {title} at the microscopic or physical level?",
                    f"What is the biggest misconception about {title}?",
                    f"How does {title} affect human survival or modern technology?",
                ],
                evergreen_potential_rating="high",
            )

        return self.gemini.generate_structured(
            agent_name=self.AGENT_NAME,
            system_instruction=system_prompt,
            user_prompt=user_prompt,
            response_model=TopicDiscoveryOutput,
            fallback_factory=_fallback,
        )


class TrendIntelligenceAgent:
    """Agent 2: Menginterpretasikan momentum pencarian dan ketepatan waktu rilis."""

    AGENT_NAME = "TrendIntelligenceAgent"

    def __init__(self, gemini_client: FreeTierGeminiClient) -> None:
        self.gemini = gemini_client

    def analyze(self, topic_context: dict[str, Any]) -> tuple[TrendIntelligenceOutput, str]:
        system_prompt = (
            "You are Agent 2 (TrendIntelligenceAgent) for FizzleTheory. Interpret search trend "
            "slope, acceleration, and data completeness without fabricating missing numbers. "
            "Return strictly a JSON object with keys: trend_classification "
            "('evergreen_steady'|'rising_wave'|'seasonal_spike'|'early_signal'), "
            "timing_recommendation (string), evidence_interpretation (string)."
        )
        user_prompt = f"Interpret trend metrics:\n{json.dumps(topic_context, indent=2)}"

        def _fallback() -> TrendIntelligenceOutput:
            slope = topic_context.get("trend_slope_30d")
            if slope is None:
                cls_name = "early_signal"
                interp = (
                    "Google Trends series not yet populated; relying on YouTube autocomplete demand proxy."
                )
                timing = "Validate with Google Trends before committing full animation budget."
            elif slope >= 0.75:
                cls_name = "rising_wave"
                interp = f"Positive 30-day search slope ({slope}) indicates growing audience curiosity."
                timing = "Prioritize production within the next 2-3 weeks to capture upward momentum."
            else:
                cls_name = "evergreen_steady"
                interp = f"Stable search trajectory (slope={slope}) suitable for long-term evergreen discovery."
                timing = "Ideal for evergreen library scheduling."
            return TrendIntelligenceOutput(
                trend_classification=cls_name,
                timing_recommendation=timing,
                evidence_interpretation=interp,
            )

        return self.gemini.generate_structured(
            agent_name=self.AGENT_NAME,
            system_instruction=system_prompt,
            user_prompt=user_prompt,
            response_model=TrendIntelligenceOutput,
            fallback_factory=_fallback,
        )


class CompetitionGapAgent:
    """Agent 3: Menganalisis celah konten kompetitor dan metafora visual 2D."""

    AGENT_NAME = "CompetitionGapAgent"

    def __init__(self, gemini_client: FreeTierGeminiClient) -> None:
        self.gemini = gemini_client

    def analyze(self, topic_context: dict[str, Any]) -> tuple[CompetitionGapOutput, str]:
        system_prompt = (
            "You are Agent 3 (CompetitionGapAgent) for FizzleTheory. Identify educational gaps "
            "in existing YouTube science videos and propose clean flat-vector 2D visual metaphors. "
            "Return strictly a JSON object with keys: unanswered_questions (list of 2-4 strings), "
            "differentiation_strategy (string), recommended_visual_metaphors (list of 2-4 strings)."
        )
        user_prompt = f"Analyze competitive landscape:\n{json.dumps(topic_context, indent=2)}"

        def _fallback() -> CompetitionGapOutput:
            title = topic_context["title"]
            return CompetitionGapOutput(
                unanswered_questions=[
                    f"Step-by-step causal chain of {title} visualized clearly without heavy jargon.",
                    f"Quantitative scale comparison showing why {title} behaves differently at extremes.",
                ],
                differentiation_strategy=(
                    "Deliver a crisp 9-10 minute narrative arc combining intuitive flat-vector "
                    "analogies with accurate scientific mechanisms."
                ),
                recommended_visual_metaphors=[
                    "Cross-section cutaway diagram with color-coded cause-and-effect arrows.",
                    "Side-by-side scale comparison chart contrasting everyday intuition vs. physical reality.",
                    "Recurring curious mascot character testing the phenomenon in a controlled lab scene.",
                ],
            )

        return self.gemini.generate_structured(
            agent_name=self.AGENT_NAME,
            system_instruction=system_prompt,
            user_prompt=user_prompt,
            response_model=CompetitionGapOutput,
            fallback_factory=_fallback,
        )


class SEOOptimizationAgent:
    """Agent 4: Menghasilkan 5 kandidat judul, konsep thumbnail, dan hook pembuka."""

    AGENT_NAME = "SEOOptimizationAgent"

    def __init__(self, gemini_client: FreeTierGeminiClient) -> None:
        self.gemini = gemini_client

    def optimize(self, topic_context: dict[str, Any]) -> tuple[SEOOptimizationOutput, str]:
        system_prompt = (
            "You are Agent 4 (SEOOptimizationAgent) for FizzleTheory (US English audience, "
            "8-12 min animated science explainers). Craft high-CTR, non-clickbait titles (52-68 chars), "
            "a high-contrast 2D thumbnail concept, and a compelling 15-second opening hook. "
            "Return strictly a JSON object with keys: title_candidates (list of 5 strings), "
            "thumbnail_concept (string), opening_15s_hook (string), description_lead (string), "
            "suggested_duration_minutes (float between 8.0 and 12.0)."
        )
        user_prompt = f"Generate SEO & packaging brief:\n{json.dumps(topic_context, indent=2)}"

        def _fallback() -> SEOOptimizationOutput:
            clean = topic_context["title"].strip().rstrip("?")
            return SEOOptimizationOutput(
                title_candidates=[
                    f"{clean}? The Surprising Science Explained",
                    f"Why {clean} Actually Happens Inside Your World",
                    f"The Hidden Physics & Biology Behind {clean}",
                    f"What Really Causes {clean}? (Animated Explainer)",
                    f"{clean}: Why Your Intuition Is Completely Wrong",
                ],
                thumbnail_concept=(
                    f"Bold flat-vector split visual illustrating '{clean}' with high-contrast "
                    "teal/amber palette, clean focal subject, and 3-word curiosity overlay: 'WAIT... HOW?'"
                ),
                opening_15s_hook=(
                    f"Right now, without you noticing, {clean.lower()} is following a hidden set of rules. "
                    "And when you zoom in just a little closer, what you find completely flips common sense."
                ),
                description_lead=(
                    f"Why does {clean.lower()} happen? Explore the real science, visual breakdowns, "
                    "and surprising facts in this animated explainer from FizzleTheory."
                ),
                suggested_duration_minutes=9.5,
            )

        return self.gemini.generate_structured(
            agent_name=self.AGENT_NAME,
            system_instruction=system_prompt,
            user_prompt=user_prompt,
            response_model=SEOOptimizationOutput,
            fallback_factory=_fallback,
        )


class AIContentStrategist:
    """Mengorkestrasi 4 agen independen + mesin SEO menjadi Content Brief siap produksi."""

    def __init__(self, session: Session, settings: AppSettings | None = None) -> None:
        self.session = session
        self.settings = settings or get_settings()
        self.gemini = FreeTierGeminiClient(session, self.settings)
        self.discovery_agent = TopicDiscoveryAgent(self.gemini)
        self.trend_agent = TrendIntelligenceAgent(self.gemini)
        self.gap_agent = CompetitionGapAgent(self.gemini)
        self.seo_agent = SEOOptimizationAgent(self.gemini)
        self.seo_engine = SEOOptimizationEngine(session, self.settings)

    def _build_topic_context(self, topic: Topic, latest_feature: TopicFeature) -> dict[str, Any]:
        """Menyusun paket bukti kuantitatif dari database untuk dikonsumsi oleh agen AI."""
        comp_videos = self.session.scalars(
            select(CompetitorVideo)
            .where(CompetitorVideo.topic_id == topic.id)
            .order_by(CompetitorVideo.view_count.desc())
            .limit(5)
        ).all()

        return {
            "topic_id": topic.id,
            "title": topic.title,
            "niche_category": topic.niche_category,
            "subtopic_cluster": topic.subtopic_cluster_label,
            "operation_mode": self.settings.operation_mode,
            "overall_opportunity_score": latest_feature.overall_opportunity_score,
            "confidence_level": latest_feature.confidence_level,
            "demand_potential_score": latest_feature.demand_potential_score,
            "trend_momentum_score": latest_feature.trend_momentum_score,
            "content_relevance_score": latest_feature.content_relevance_score,
            "competitive_attractiveness_score": latest_feature.competitive_attractiveness_score,
            "search_interest_mean": latest_feature.search_interest_mean,
            "trend_slope_30d": latest_feature.trend_slope_30d,
            "competitor_median_views": latest_feature.competitor_median_views,
            "data_limitations": latest_feature.data_limitations_notes,
            "sample_competitor_titles": [v.title for v in comp_videos],
        }

    def generate_brief_for_topic(self, topic_id: int) -> dict[str, Any]:
        """Menghasilkan Content Brief lengkap + GeneratedTitle untuk satu topik spesifik."""
        topic = self.session.get(Topic, topic_id)
        if topic is None:
            raise ValueError(f"Topic ID {topic_id} tidak ditemukan.")

        latest_feature = self.session.scalar(
            select(TopicFeature)
            .where(TopicFeature.topic_id == topic.id)
            .order_by(TopicFeature.computed_at.desc())
        )
        if latest_feature is None:
            raise ValueError(
                f"Topic '{topic.title}' belum memiliki skor fitur. Jalankan run_ml_pipeline.py dulu."
            )

        context = self._build_topic_context(topic, latest_feature)

        # Jalankan 4 agen secara independen
        disc_out, disc_mode = self.discovery_agent.evaluate(context)
        trend_out, trend_mode = self.trend_agent.analyze(context)
        gap_out, gap_mode = self.gap_agent.analyze(context)
        seo_out, seo_mode = self.seo_agent.optimize(context)

        # Susun paket SEO terukur
        seo_pkg = self.seo_engine.build_seo_package(
            topic=topic,
            ai_titles=seo_out.title_candidates,
            ai_description_hook=seo_out.description_lead,
        )

        storytelling_structure = {
            "target_duration_minutes": seo_out.suggested_duration_minutes,
            "hook_0_to_15s": seo_out.opening_15s_hook,
            "act_1_mystery_setup": disc_out.curiosity_angle,
            "act_2_core_mechanism": disc_out.suggested_sub_questions,
            "act_3_gap_deep_dive": gap_out.unanswered_questions,
            "act_4_takeaway_and_cta": (
                f"Synthesize why {topic.title} reshapes everyday science understanding."
            ),
            "visual_metaphors": gap_out.recommended_visual_metaphors,
            "evidence_citations": {
                "opportunity_score": latest_feature.overall_opportunity_score,
                "confidence_level": latest_feature.confidence_level,
                "trend_interpretation": trend_out.evidence_interpretation,
                "seo_visibility_score": seo_pkg.seo_visibility_score,
                "seo_checklist": seo_pkg.improvement_checklist,
                "data_limitations": latest_feature.data_limitations_notes,
            },
        }

        video_chapters = [
            {"timestamp": "00:00", "title": f"The Mystery of {topic.title}"},
            {"timestamp": "01:45", "title": "What Happens Beneath the Surface"},
            {"timestamp": "05:10", "title": "Common Myths vs. Scientific Reality"},
            {"timestamp": "08:30", "title": "Why This Matters in Everyday Life"},
        ]

        modes_used = {disc_mode, trend_mode, gap_mode, seo_mode}
        model_label = (
            self.settings.gemini_primary_model
            if "gemini_live" in modes_used
            else "deterministic_fallback_engine"
        )

        brief_narrative = (
            f"Target Audience: US English curious learners (18-44) — {disc_out.target_audience_hook}\n"
            f"Core Curiosity Angle: {disc_out.curiosity_angle}\n"
            f"Trend Timing ({trend_out.trend_classification}): {trend_out.timing_recommendation}\n"
            f"Differentiation Strategy: {gap_out.differentiation_strategy}"
        )

        brief = ContentBrief(
            topic_id=topic.id,
            primary_keyword=seo_pkg.primary_keyword,
            secondary_keywords_json=seo_pkg.secondary_keywords + seo_pkg.long_tail_keywords,
            search_intent=seo_pkg.search_intent,
            seo_description=seo_pkg.description_structure_markdown,
            tags_json=seo_pkg.suggested_tags,
            content_brief_text=brief_narrative,
            opening_hook=seo_out.opening_15s_hook,
            storytelling_structure_json=storytelling_structure,
            thumbnail_concepts_json=[
                {
                    "concept_id": "primary_2d_concept",
                    "description": seo_out.thumbnail_concept,
                    "visual_metaphors": gap_out.recommended_visual_metaphors,
                }
            ],
            video_chapters_json=video_chapters,
            differentiation_strategy=gap_out.differentiation_strategy,
            scientific_sources_json=[
                {
                    "source_type": "peer_reviewed_verification_required",
                    "note": f"Verify primary scientific mechanism for '{topic.title}' prior to voiceover.",
                }
            ],
            model_used=model_label,
            human_approved=False,
        )
        self.session.add(brief)
        self.session.flush()

        angles = [
            "curiosity_gap",
            "mechanism_reveal",
            "counterintuitive_fact",
            "question_hook",
            "myth_busting",
        ]
        for idx, title_text in enumerate(seo_out.title_candidates[:5], start=1):
            self.session.add(
                GeneratedTitle(
                    brief_id=brief.id,
                    topic_id=topic.id,
                    rank_order=idx,
                    title_text=title_text,
                    psychological_angle=angles[(idx - 1) % len(angles)],
                    character_count=len(title_text),
                    is_selected_for_production=(idx == 1),
                )
            )

        topic.status = "approved"
        self.session.flush()

        return {
            "brief_id": brief.id,
            "topic_id": topic.id,
            "topic_title": topic.title,
            "opportunity_score": latest_feature.overall_opportunity_score,
            "confidence_level": latest_feature.confidence_level,
            "generated_by": model_label,
            "top_title_candidate": seo_out.title_candidates[0],
            "seo_visibility_score": seo_pkg.seo_visibility_score,
        }

    def generate_top_briefs(self, top_n: int = 3) -> list[dict[str, Any]]:
        """Membuat Content Brief untuk N topik dengan skor peluang tertinggi."""
        latest_features = self.session.scalars(
            select(TopicFeature).order_by(TopicFeature.overall_opportunity_score.desc())
        ).all()

        seen_topics: set[int] = set()
        selected_topic_ids: list[int] = []
        for feat in latest_features:
            if feat.topic_id not in seen_topics:
                seen_topics.add(feat.topic_id)
                selected_topic_ids.append(feat.topic_id)
            if len(selected_topic_ids) >= top_n:
                break

        return [self.generate_brief_for_topic(tid) for tid in selected_topic_ids]
