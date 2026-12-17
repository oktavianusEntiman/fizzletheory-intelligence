"""Streamlit Dashboard untuk FizzleTheory Intelligence (10 Halaman Analitik - Polished Dark Charts)."""

import json

import pandas as pd
import plotly.express as px
import streamlit as st
from data_loader import (
    DB_PATH,
    load_latest_report,
    load_studio_handoffs,
    load_table_df,
)

st.set_page_config(
    page_title="FizzleTheory Intelligence Dashboard",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

CONFIDENCE_COLORS = {
    "high": "#10b981",
    "medium": "#f59e0b",
    "low": "#ef4444",
}

PAGES = [
    "1. Executive Overview",
    "2. Opportunity Leaderboard",
    "3. Topic Clustering",
    "4. Search & Trend Momentum",
    "5. Competitor Landscape",
    "6. Keyword & Semantic Clusters",
    "7. AI Content Briefs",
    "8. Studio Handoff Inspector",
    "9. API Quota & Usage Monitor",
    "10. Post-Publish Tracking",
]


def style_fig(fig):
    """Menerapkan tema gelap konsisten yang menyatu dengan latar dashboard."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.55)",
        font=dict(color="#e5e7eb", size=12),
        title_font=dict(size=16, color="#f9fafb"),
        margin=dict(l=20, r=20, t=50, b=25),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    return fig


def pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Memilih kolom pertama yang cocok dari daftar kandidat."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


with st.sidebar:
    st.title("🧪 FizzleTheory Intel")
    st.caption("Content & SEO Intelligence Engine")
    selected_page = st.radio("Navigasi Halaman", PAGES)
    st.divider()
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"DB Status: {'✅ Tersedia' if DB_PATH.exists() else '⚠️ Belum Ada'}")

report = load_latest_report()
handoffs = load_studio_handoffs()
top_topics = report.get("top_topics", [])
topics_df = pd.DataFrame(top_topics) if top_topics else pd.DataFrame()

if selected_page == PAGES[0]:
    st.header("Executive Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Operation Mode", report.get("operation_mode", "COLD_START"))
    c2.metric("Topik Dianalisis", len(top_topics))
    c3.metric("Studio Handoffs", len(handoffs))
    top_score = (
        f"{topics_df['opportunity_score'].max():.1f}/100"
        if not topics_df.empty and "opportunity_score" in topics_df
        else "-"
    )
    c4.metric("Skor Peluang Tertinggi", top_score)

    if not topics_df.empty and "opportunity_score" in topics_df:
        name_col = pick_col(topics_df, ["topic_name", "title", "topic_slug"]) or topics_df.columns[0]
        conf_col = pick_col(topics_df, ["confidence_level", "confidence"])

        left_col, right_col = st.columns([2, 1])
        with left_col:
            chart_df = topics_df.head(10).copy()
            fig = px.bar(
                chart_df,
                x="opportunity_score",
                y=name_col,
                orientation="h",
                text="opportunity_score",
                color=conf_col if conf_col else None,
                color_discrete_map=CONFIDENCE_COLORS,
                title="Top 10 Peluang Konten Sains",
                labels={"opportunity_score": "Skor Peluang", name_col: "Topik"},
            )
            fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            fig.update_xaxes(range=[0, min(105, float(chart_df["opportunity_score"].max()) + 15)])
            st.plotly_chart(style_fig(fig), use_container_width=True)

        with right_col:
            if conf_col:
                conf_counts = topics_df[conf_col].value_counts().reset_index()
                conf_counts.columns = ["confidence", "count"]
                fig_pie = px.pie(
                    conf_counts,
                    names="confidence",
                    values="count",
                    hole=0.58,
                    color="confidence",
                    color_discrete_map=CONFIDENCE_COLORS,
                    title="Distribusi Confidence Level",
                )
                fig_pie.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(style_fig(fig_pie), use_container_width=True)
            else:
                st.info("Kolom `confidence_level` belum tersedia di laporan.")
    else:
        st.info("Belum ada data laporan. Jalankan pipeline terlebih dahulu untuk mengisi dashboard.")

elif selected_page == PAGES[1]:
    st.header("Opportunity Leaderboard")
    if not topics_df.empty:
        score_col = pick_col(topics_df, ["opportunity_score", "score"])
        conf_col = pick_col(topics_df, ["confidence_level", "confidence"])
        name_col = pick_col(topics_df, ["topic_name", "title", "topic_slug"]) or topics_df.columns[0]

        filtered_df = topics_df.copy()
        f1, f2 = st.columns([1, 2])
        if conf_col:
            all_confs = sorted(filtered_df[conf_col].dropna().astype(str).unique().tolist())
            selected_confs = f1.multiselect("Filter Confidence", all_confs, default=all_confs)
            if selected_confs:
                filtered_df = filtered_df[filtered_df[conf_col].astype(str).isin(selected_confs)]
        if score_col:
            min_val = float(topics_df[score_col].min())
            max_val = float(topics_df[score_col].max())
            if min_val < max_val:
                min_score = f2.slider("Minimum Opportunity Score", min_val, max_val, min_val)
                filtered_df = filtered_df[filtered_df[score_col] >= min_score]

        if score_col and not filtered_df.empty:
            fig_lb = px.scatter(
                filtered_df,
                x=score_col,
                y=name_col,
                size=score_col,
                color=conf_col if conf_col else None,
                color_discrete_map=CONFIDENCE_COLORS,
                title="Perbandingan Skor Peluang (Terfilter)",
                labels={score_col: "Skor Peluang", name_col: "Topik"},
            )
            fig_lb.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(style_fig(fig_lb), use_container_width=True)

        st.dataframe(filtered_df, use_container_width=True)
        col1, col2 = st.columns(2)
        col1.download_button(
            "⬇️ Ekspor CSV",
            filtered_df.to_csv(index=False).encode("utf-8"),
            "opportunity_leaderboard.csv",
            "text/csv",
        )
        col2.download_button(
            "⬇️ Ekspor JSON",
            json.dumps(filtered_df.to_dict(orient="records"), indent=2, ensure_ascii=False).encode("utf-8"),
            "opportunity_leaderboard.json",
            "application/json",
        )
    else:
        st.warning("Data Opportunity Leaderboard belum tersedia.")

elif selected_page == PAGES[2]:
    st.header("Topic Clustering")
    df_t = load_table_df("topics")
    if not df_t.empty:
        cluster_col = pick_col(df_t, ["cluster_id", "cluster", "niche_category", "category", "niche"])
        if cluster_col:
            c_counts = df_t[cluster_col].astype(str).value_counts().reset_index()
            c_counts.columns = [cluster_col, "jumlah_topik"]
            col_a, col_b = st.columns(2)
            with col_a:
                fig_bar = px.bar(
                    c_counts,
                    x=cluster_col,
                    y="jumlah_topik",
                    text="jumlah_topik",
                    color=cluster_col,
                    title=f"Distribusi Topik per {cluster_col}",
                )
                fig_bar.update_traces(textposition="outside")
                st.plotly_chart(style_fig(fig_bar), use_container_width=True)
            with col_b:
                fig_donut = px.pie(
                    c_counts,
                    names=cluster_col,
                    values="jumlah_topik",
                    hole=0.55,
                    title=f"Proporsi {cluster_col}",
                )
                fig_donut.update_traces(textposition="inside", textinfo="percent+label")
                st.plotly_chart(style_fig(fig_donut), use_container_width=True)
        st.dataframe(df_t, use_container_width=True)
    else:
        st.info("Tabel `topics` belum memiliki data di database lokal.")

elif selected_page == PAGES[3]:
    st.header("Search & Trend Momentum")
    df_tr = load_table_df("search_trends", limit=1000)
    if not df_tr.empty:
        date_col = pick_col(df_tr, ["recorded_at", "date", "trend_date", "timestamp", "created_at"])
        val_col = pick_col(df_tr, ["interest_score", "interest", "value", "score", "trend_score"])
        kw_col = pick_col(df_tr, ["keyword", "query", "topic_slug", "term", "topic"])

        if date_col and val_col:
            plot_df = df_tr.copy()
            plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
            plot_df = plot_df.dropna(subset=[date_col]).sort_values(date_col)
            if kw_col:
                unique_kws = sorted(plot_df[kw_col].dropna().astype(str).unique().tolist())
                picked = st.multiselect("Pilih Kata Kunci / Topik", unique_kws, default=unique_kws[:5])
                if picked:
                    plot_df = plot_df[plot_df[kw_col].astype(str).isin(picked)]
            fig_tr = px.line(
                plot_df,
                x=date_col,
                y=val_col,
                color=kw_col if kw_col else None,
                markers=True,
                title="Momentum Tren Pencarian (Google Trends)",
                labels={date_col: "Waktu", val_col: "Interest Score"},
            )
            st.plotly_chart(style_fig(fig_tr), use_container_width=True)

        st.dataframe(df_tr.head(100), use_container_width=True)
    else:
        st.info("Belum ada data Google Trends (`search_trends`) di database lokal.")

elif selected_page == PAGES[4]:
    st.header("Competitor Landscape")
    df_comp = load_table_df("competitor_videos")
    if not df_comp.empty:
        views_col = pick_col(df_comp, ["view_count", "views"])
        likes_col = pick_col(df_comp, ["like_count", "likes"])
        title_col = pick_col(df_comp, ["title", "video_title", "video_id"]) or df_comp.columns[0]

        if views_col:
            col_1, col_2 = st.columns(2)
            with col_1:
                top_v = df_comp.sort_values(views_col, ascending=False).head(12).copy()
                top_v["short_title"] = top_v[title_col].astype(str).str.slice(0, 42)
                fig_v = px.bar(
                    top_v,
                    x=views_col,
                    y="short_title",
                    orientation="h",
                    title="Top Video Kompetitor Berdasarkan Views",
                    color=views_col,
                    color_continuous_scale="Tealgrn",
                    labels={views_col: "Views", "short_title": "Video"},
                )
                fig_v.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
                st.plotly_chart(style_fig(fig_v), use_container_width=True)

            with col_2:
                if likes_col:
                    fig_sc = px.scatter(
                        df_comp,
                        x=views_col,
                        y=likes_col,
                        hover_name=title_col,
                        size=views_col,
                        title="Views vs Likes Kompetitor",
                        labels={views_col: "Views", likes_col: "Likes"},
                        color_discrete_sequence=["#38bdf8"],
                    )
                    st.plotly_chart(style_fig(fig_sc), use_container_width=True)

        st.dataframe(df_comp, use_container_width=True)
        st.download_button(
            "⬇️ Ekspor Kompetitor CSV",
            df_comp.to_csv(index=False).encode("utf-8"),
            "competitor_videos.csv",
            "text/csv",
        )
    else:
        st.info("Belum ada data video kompetitor di database lokal.")

elif selected_page == PAGES[5]:
    st.header("Keyword & Semantic Clusters")
    df_kw = load_table_df("keywords")
    if not df_kw.empty:
        grp_col = pick_col(df_kw, ["intent", "source", "cluster_name", "cluster_id", "category"])
        if grp_col:
            k_counts = df_kw[grp_col].astype(str).value_counts().head(12).reset_index()
            k_counts.columns = [grp_col, "jumlah_keyword"]
            fig_kw = px.bar(
                k_counts,
                x=grp_col,
                y="jumlah_keyword",
                text="jumlah_keyword",
                color="jumlah_keyword",
                color_continuous_scale="Blues",
                title=f"Distribusi Kata Kunci per {grp_col}",
            )
            fig_kw.update_traces(textposition="outside")
            fig_kw.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig_kw), use_container_width=True)

        search_q = st.text_input("🔎 Cari kata kunci:")
        view_kw = (
            df_kw[df_kw.astype(str).apply(lambda r: search_q.lower() in " ".join(r).lower(), axis=1)]
            if search_q
            else df_kw
        )
        st.dataframe(view_kw, use_container_width=True)
    else:
        st.info("Belum ada data kata kunci (`keywords`) di database lokal.")

elif selected_page == PAGES[6]:
    st.header("AI Content Briefs")
    if handoffs:
        titles = [h["production_metadata"]["selected_title"] for h in handoffs]
        choice = st.selectbox("Pilih Content Brief", titles)
        chosen = next(h for h in handoffs if h["production_metadata"]["selected_title"] == choice)
        bp = chosen.get("script_blueprint", {})
        st.subheader(choice)
        st.markdown(f"**Opening 15s Hook:** {bp.get('opening_hook_15s', '-')}")
        st.markdown(f"**Differentiation Strategy:** {bp.get('differentiation_strategy', '-')}")
        st.json(bp.get("storytelling_structure", {}))
    else:
        st.info("Belum ada AI Content Briefs di `reports/studio_handoff/`.")

elif selected_page == PAGES[7]:
    st.header("Studio Handoff Inspector")
    if handoffs:
        names = [h["_filename"] for h in handoffs]
        pick = st.selectbox("Pilih File JSON Handoff", names)
        payload = next(h for h in handoffs if h["_filename"] == pick)
        st.download_button(
            f"⬇️ Unduh {pick}",
            json.dumps({k: v for k, v in payload.items() if k != "_filename"}, indent=2, ensure_ascii=False).encode("utf-8"),
            pick,
            "application/json",
        )
        st.json({k: v for k, v in payload.items() if k != "_filename"})
    else:
        st.info("Belum ada file JSON di `reports/studio_handoff/`.")

elif selected_page == PAGES[8]:
    st.header("API Quota & Usage Monitor")
    df_ing = load_table_df("ingestion_runs")
    df_ai = load_table_df("ai_usage_logs")

    if not df_ai.empty:
        model_col = pick_col(df_ai, ["model_name", "model", "agent_name", "agent"])
        tok_col = pick_col(df_ai, ["total_tokens", "tokens", "output_tokens"])
        if model_col:
            if tok_col:
                agg = df_ai.groupby(model_col, as_index=False)[tok_col].sum()
                fig_ai = px.bar(
                    agg,
                    x=model_col,
                    y=tok_col,
                    text=tok_col,
                    color=model_col,
                    title=f"Total Penggunaan Token per {model_col}",
                )
            else:
                agg = df_ai[model_col].value_counts().reset_index()
                agg.columns = [model_col, "requests"]
                fig_ai = px.bar(
                    agg,
                    x=model_col,
                    y="requests",
                    text="requests",
                    color=model_col,
                    title=f"Jumlah Request AI per {model_col}",
                )
            fig_ai.update_traces(textposition="outside")
            st.plotly_chart(style_fig(fig_ai), use_container_width=True)

    st.subheader("Riwayat Ingestion Runs")
    st.dataframe(df_ing if not df_ing.empty else pd.DataFrame(), use_container_width=True)
    st.subheader("Log Penggunaan Gemini AI")
    st.dataframe(df_ai if not df_ai.empty else pd.DataFrame(), use_container_width=True)

elif selected_page == PAGES[9]:
    st.header("Post-Publish Tracking")
    st.info(
        "Mode saat ini adalah `COLD_START`. Setelah video pertama Anda diunggah ke YouTube, "
        "metrik aktual (views, CTR, retensi) akan masuk ke halaman ini untuk transisi ke `CHANNEL_LEARNING`."
    )
