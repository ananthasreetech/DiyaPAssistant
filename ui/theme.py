from __future__ import annotations

import streamlit as st


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stHeader"], [data-testid="stToolbar"],
        [data-testid="stDecoration"], footer { display: none !important; }
        .main .block-container {
            padding: 0.4rem 0.7rem !important;
            max-width: 460px !important;
            margin: 0 auto !important;
        }
        [data-testid="stImage"] img {
            width: 100% !important;
            max-height: 30vh !important;
            object-fit: cover !important;
            border-radius: 16px !important;
            display: block !important;
        }
        [data-testid="caption"] { display: none !important; }
        .diya-label {
            text-align: center; font-size: 1rem; font-weight: 700;
            color: #2c3e50; margin: 0; line-height: 1.2;
        }
        .diya-sub {
            text-align: center; font-size: 0.72rem; color: #888;
            margin: 0 0 3px 0;
        }
        .status-container {
            font-size: 0.82rem; margin-bottom: 3px;
            display: flex; align-items: center; gap: 6px;
        }
        .status-dot {
            height: 9px; width: 9px; border-radius: 50%;
            display: inline-block; flex-shrink: 0;
        }
        .message-box {
            background: #f8f9fa; border: 1.5px solid #dee2e6;
            border-radius: 10px; padding: 7px 12px;
            min-height: 38px; max-height: 52px; overflow: hidden;
            font-size: 0.85rem; color: #2c3e50; line-height: 1.35;
            margin-bottom: 4px;
        }
        [data-testid="stAudio"] audio { height: 32px !important; width: 100% !important; }
        .stButton > button {
            font-size: 0.78rem !important;
            padding: 0.28rem 0.4rem !important;
            border-radius: 8px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )