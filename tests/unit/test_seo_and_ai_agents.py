"""Pengujian unit untuk FreeTierGeminiClient, SEO Engine, dan 4 Agen AI Independen."""

import json
from unittest.mock import MagicMock

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from fizzletheory_intel.ai.agents import AIContentStrategist
from fizzletheory_intel.ai.gemini_client import FreeTierGeminiClient, extract_json_object
from fizzletheory_intel.core.config import AppSettings, load_yaml_settings
from fizzletheory_intel.database.models import (
    AIUsageLog,
    ContentBrief,
    DataSource,
    GeneratedTitle,
    Keyword,
    Topic,
    TopicFeature,
)
from fizzletheory_intel.database.session import create_db_engine, get_db_session, init_database


def _seed_scored_topic(tmp_path):
    db_file = tmp_path / "test_ai_seo.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_database(test_engine)
    factory = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)

    with get_db_session(factory) as session:
        src = session.scalar(
            select(DataSource).where(DataSource.source_code == "youtube_autocomplete")
        )
        assert src is not None
        topic = Topic(
            slug="why-do-we-get-brain-freeze",
            title="Why Do We Get Brain Freeze?",
            niche_category="Human Biology",
            subtopic_cluster_label="brain / freeze / nerves",
            source_id=src.id,
        )
        session.add(topic)
        session.flush()

        for kw in [
            "why do we get brain freeze",
            "brain freeze science",
            "how to stop brain freeze fast",
            "trigeminal nerve brain freeze explained",
        ]:
            session.add(
                Keyword(
                    topic_id=topic.id,
                    keyword_text=kw,
                    keyword_type="long_tail",
                    search_interest_index=80.0,
                    source_id=src.id,
                )
            )

        session.add(
            TopicFeature(
                topic_id=topic.id,
                feature_set_version="v1.0",
                operation_mode="COLD_START",
                search_interest_mean=68.0,
                trend_slope_30d=1.2,
                demand_potential_score=72.0,
                trend_momentum_score=62.0,
                content_relevance_score=85.0,
                competitive_attractiveness_score=65.0,
                data_reliability_score=66.7,
                overall_opportunity_score=70.8,
                confidence_level="medium",
                data_limitations_notes="COLD_START MODE",
            )
        )
        topic_id = topic.id
    return factory, topic_id


def test_extract_json_object_handles_markdown_fences() -> None:
    """Memastikan parser JSON bersih menangani markdown fences dari LLM."""
    raw = '```json\n{"curiosity_angle": "Nerve reflex", "evergreen_potential_rating": "high"}\n```'
    parsed = extract_json_object(raw)
    assert parsed["curiosity_angle"] == "Nerve reflex"


def test_ai_strategist_deterministic_fallback_without_key(tmp_path) -> None:
    """Memastikan 4 agen + SEO engine menghasilkan Content Brief & GeneratedTitle tanpa API key."""
    factory, topic_id = _seed_scored_topic(tmp_path)
    settings = AppSettings(gemini_api_key="", domain=load_yaml_settings())

    with get_db_session(factory) as session:
        strategist = AIContentStrategist(session=session, settings=settings)
        brief_summary = strategist.generate_brief_for_topic(topic_id)
        assert brief_summary["generated_by"] == "deterministic_fallback_engine"
        assert brief_summary["seo_visibility_score"] >= 70.0

    with get_db_session(factory) as session:
        brief = session.scalar(select(ContentBrief))
        titles = session.scalars(select(GeneratedTitle)).all()
        logs = session.scalars(select(AIUsageLog)).all()

        assert brief is not None
        assert len(titles) == 5
        assert len(logs) == 4
        assert all(log.status == "fallback_no_key" for log in logs)


def test_ai_strategist_with_mocked_gemini_live_and_cache(tmp_path) -> None:
    """Memastikan integrasi Gemini live mencatat token, latensi, dan cache hit."""
    factory, topic_id = _seed_scored_topic(tmp_path)
    settings = AppSettings(gemini_api_key="DUMMY_GEMINI_KEY", domain=load_yaml_settings())

    def fake_generate_content(model, contents, config):
        resp = MagicMock()
        resp.usage_metadata.prompt_token_count = 120
        resp.usage_metadata.candidates_token_count = 85
        if "TopicDiscoveryAgent" in config.system_instruction:
            resp.text = json.dumps(
                {
                    "curiosity_angle": "Trigeminal nerve false-alarm reflex",
                    "target_audience_hook": "Everyone feels it, few know the vascular reflex",
                    "suggested_sub_questions": ["Why roof of mouth?", "Why forehead pain?"],
                    "evergreen_potential_rating": "high",
                }
            )
        elif "TrendIntelligenceAgent" in config.system_instruction:
            resp.text = json.dumps(
                {
                    "trend_classification": "rising_wave",
                    "timing_recommendation": "Publish within 14 days",
                    "evidence_interpretation": "Positive slope 1.2 indicates rising interest.",
                }
            )
        elif "CompetitionGapAgent" in config.system_instruction:
            resp.text = json.dumps(
                {
                    "unanswered_questions": ["Exact neural pathway diagram", "Fastest relief mechanism"],
                    "differentiation_strategy": "2D anatomical nerve map animation",
                    "recommended_visual_metaphors": ["Ice cream cold shock wave", "Nerve highway"],
                }
            )
        else:
            resp.text = json.dumps(
                {
                    "title_candidates": [
                        "Why Brain Freeze Actually Happens (Nerve Reflex Explained)",
                        "The Weird Nerve Glitch Behind Brain Freeze",
                        "What Happens Inside Your Head During Brain Freeze?",
                        "Brain Freeze Explained: Why Cold Hurts Your Forehead",
                        "The Real Reason Ice Cream Triggers Brain Freeze",
                    ],
                    "thumbnail_concept": "2D cross-section head with glowing blue nerve pathway",
                    "opening_15s_hook": "Take one bite of ice cream too fast and your brain panics.",
                    "description_lead": "Discover the real neuroscience behind brain freeze.",
                    "suggested_duration_minutes": 9.0,
                }
            )
        return resp

    mock_genai = MagicMock()
    mock_genai.models.generate_content.side_effect = fake_generate_content

    with get_db_session(factory) as session:
        strategist = AIContentStrategist(session=session, settings=settings)
        strategist.gemini = FreeTierGeminiClient(session, settings, genai_client=mock_genai)
        strategist.discovery_agent.gemini = strategist.gemini
        strategist.trend_agent.gemini = strategist.gemini
        strategist.gap_agent.gemini = strategist.gemini
        strategist.seo_agent.gemini = strategist.gemini

        res = strategist.generate_brief_for_topic(topic_id)
        assert res["generated_by"] == settings.gemini_primary_model
        assert "Nerve Reflex" in res["top_title_candidate"]

        # Panggil ulang untuk memastikan cache_hit bekerja tanpa memanggil API lagi
        strategist.generate_brief_for_topic(topic_id)
        assert mock_genai.models.generate_content.call_count == 4
