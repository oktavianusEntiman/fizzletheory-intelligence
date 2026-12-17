"""Loader data read-only dari SQLite & artefak JSON untuk Streamlit Dashboard."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "fizzletheory.db"
REPORT_JSON_PATH = ROOT_DIR / "reports" / "latest_intelligence_report.json"
HANDOFF_DIR = ROOT_DIR / "reports" / "studio_handoff"


def _query_df(sql: str) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
            return pd.read_sql_query(sql, conn)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60)
def load_latest_report() -> dict[str, Any]:
    if not REPORT_JSON_PATH.exists():
        return {}
    try:
        return json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_data(ttl=60)
def load_studio_handoffs() -> list[dict[str, Any]]:
    if not HANDOFF_DIR.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(HANDOFF_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["_filename"] = path.name
            items.append(data)
        except Exception:
            continue
    return items


@st.cache_data(ttl=60)
def load_table_df(table_name: str, limit: int = 500) -> pd.DataFrame:
    allowed_tables = {
        "topics",
        "keywords",
        "search_trends",
        "competitor_videos",
        "opportunity_scores",
        "ingestion_runs",
        "ai_usage_logs",
        "content_briefs",
    }
    if table_name not in allowed_tables:
        return pd.DataFrame()
    return _query_df(f"SELECT * FROM {table_name} LIMIT {int(limit)}")
