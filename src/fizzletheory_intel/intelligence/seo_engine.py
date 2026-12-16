"""Mesin analisis SEO & metadata deterministik untuk video edukasi sains YouTube."""

from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from fizzletheory_intel.core.config import AppSettings, get_settings
from fizzletheory_intel.database.models import Keyword, Topic


class SEOPackage(BaseModel):
    """Paket rekomendasi SEO terukur untuk satu topik video."""

    topic_id: int
    primary_keyword: str
    secondary_keywords: list[str]
    long_tail_keywords: list[str]
    search_intent: str
    recommended_title_patterns: list[str]
    description_structure_markdown: str
    suggested_tags: list[str]
    seo_visibility_score: float = Field(ge=0.0, le=100.0)
    improvement_checklist: list[str]


class SEOOptimizationEngine:
    """Menyusun klaster kata kunci, pola judul, dan kerangka metadata berbasis data."""

    def __init__(self, session: Session, settings: AppSettings | None = None) -> None:
        self.session = session
        self.settings = settings or get_settings()

    def build_seo_package(
        self,
        topic: Topic,
        ai_titles: list[str] | None = None,
        ai_description_hook: str | None = None,
    ) -> SEOPackage:
        """Membangun paket rekomendasi SEO terukur untuk sebuah topik."""
        keywords = self.session.scalars(
            select(Keyword)
            .where(Keyword.topic_id == topic.id)
            .order_by(Keyword.search_interest_index.desc().nullslast())
        ).all()

        primary_kw = topic.title.lower().strip()
        detected_intent = keywords[0].search_intent if keywords else "how_why"
        secondary_kws: list[str] = []
        long_tail_kws: list[str] = []

        for kw in keywords:
            text = kw.keyword_text.strip().lower()
            if text == primary_kw:
                continue
            if len(text.split()) >= 4:
                long_tail_kws.append(text)
            else:
                secondary_kws.append(text)

        secondary_kws = list(dict.fromkeys(secondary_kws))[:6]
        long_tail_kws = list(dict.fromkeys(long_tail_kws))[:8]

        clean_title = topic.title.strip().rstrip("?")
        default_patterns = [
            f"{clean_title}? The Hidden Science Explained",
            f"Why {clean_title} Actually Happens (Animated Science)",
            f"The Real Reason {clean_title} — Explained in 10 Minutes",
            f"What Really Happens Inside Your Body During {clean_title}?",
            f"{clean_title}: The Science Nobody Explains Clearly",
        ]
        title_candidates = ai_titles if ai_titles and len(ai_titles) >= 3 else default_patterns

        hook_text = ai_description_hook or (
            f"Have you ever wondered {primary_kw}? In this animated science explainer, "
            f"we break down the real biology, physics, and everyday mechanisms behind {clean_title}."
        )
        desc_template = (
            f"{hook_text}\n\n"
            f"In this video from FizzleTheory, we explore:\n"
            f"00:00 - The everyday mystery of {clean_title}\n"
            f"01:45 - What happens beneath the surface\n"
            f"05:10 - Common myths vs. actual scientific evidence\n"
            f"08:30 - Why this matters in daily life\n\n"
            f"Related topics: {', '.join([primary_kw] + secondary_kws[:4])}"
        )

        base_tags = [
            primary_kw,
            "fun science",
            "science explained",
            "animated science",
            "how things work",
            topic.niche_category.lower(),
        ]
        suggested_tags = list(dict.fromkeys(base_tags + secondary_kws + long_tail_kws))[:15]

        score = 45.0
        if len(secondary_kws) >= 2:
            score += 15.0
        if len(long_tail_kws) >= 3:
            score += 20.0
        if any(50 <= len(t) <= 68 for t in title_candidates):
            score += 10.0
        if len(suggested_tags) >= 8:
            score += 10.0
        seo_score = round(min(100.0, score), 2)

        checklist = [
            f"Sertakan frasa kunci utama '{primary_kw}' dalam 60 karakter pertama judul.",
            "Pastikan panjang judul utama berada di rentang 52-68 karakter agar tidak terpotong di mobile.",
            "Letakkan 2 kata kunci sekunder secara alami di 150 karakter pertama deskripsi.",
            "Tambahkan 4-6 chapter timestamp berbasis pertanyaan audiens.",
            "Gunakan maksimal 3-4 kata di thumbnail yang melengkapi (bukan mengulang) teks judul.",
        ]

        return SEOPackage(
            topic_id=topic.id,
            primary_keyword=primary_kw,
            secondary_keywords=secondary_kws,
            long_tail_keywords=long_tail_kws,
            search_intent=detected_intent,
            recommended_title_patterns=title_candidates[:5],
            description_structure_markdown=desc_template,
            suggested_tags=suggested_tags,
            seo_visibility_score=seo_score,
            improvement_checklist=checklist,
        )

    def to_summary_dict(self, pkg: SEOPackage) -> dict[str, Any]:
        """Mengubah paket SEO menjadi dictionary ringkas."""
        return pkg.model_dump()
