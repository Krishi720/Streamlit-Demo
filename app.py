"""
TextLens — Single Text Analysis
Combines LRC (long-range) and SRC (short-range) analysis into one interface.

Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import sys
import os
import pandas as pd
import io
from datetime import datetime

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TextLens",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Session state for benchmarking ────────────────────────────────────────────
if 'benchmark_log' not in st.session_state:
    st.session_state.benchmark_log = []

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Background */
.stApp {
    background-color: #0e0e0f;
    color: #e8e4dc;
}

/* Hide default Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }

/* Title area */
.tl-header {
    padding: 3rem 0 1.5rem 0;
    border-bottom: 1px solid #2a2a2e;
    margin-bottom: 2rem;
}
.tl-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3.2rem;
    color: #e8e4dc;
    letter-spacing: -0.02em;
    line-height: 1;
    margin: 0;
}
.tl-subtitle {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: #5a5a65;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}

/* Metric cards */
.metric-card {
    background: #16161a;
    border: 1px solid #2a2a2e;
    border-radius: 8px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.75rem;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #3a3a45; }
.metric-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #5a5a65;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.4rem;
}
.metric-value {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem;
    color: #e8e4dc;
    line-height: 1;
}
.metric-sub {
    font-size: 0.75rem;
    color: #5a5a65;
    margin-top: 0.3rem;
}

/* Verdict banner */
.verdict-banner {
    background: #16161a;
    border: 1px solid #2a2a2e;
    border-left: 3px solid #c8b89a;
    border-radius: 8px;
    padding: 1.2rem 1.6rem;
    margin: 1.5rem 0;
}
.verdict-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #5a5a65;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.4rem;
}
.verdict-text {
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    color: #c8b89a;
    font-weight: 500;
}

/* Section headers */
.section-header {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #5a5a65;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    padding: 0.6rem 0;
    border-bottom: 1px solid #2a2a2e;
    margin: 1.5rem 0 1rem 0;
}

/* Score bar */
.score-bar-container {
    background: #16161a;
    border: 1px solid #2a2a2e;
    border-radius: 8px;
    padding: 1rem 1.4rem;
    margin-bottom: 0.5rem;
}
.score-bar-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    color: #8a8a95;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    display: flex;
    justify-content: space-between;
    margin-bottom: 0.5rem;
}
.score-bar-track {
    height: 3px;
    background: #2a2a2e;
    border-radius: 2px;
    overflow: hidden;
}
.score-bar-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 0.6s ease;
}

/* Text area styling */
.stTextArea textarea {
    background: #16161a !important;
    border: 1px solid #2a2a2e !important;
    border-radius: 8px !important;
    color: #e8e4dc !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.9rem !important;
    line-height: 1.7 !important;
    padding: 1rem !important;
}
.stTextArea textarea:focus {
    border-color: #3a3a45 !important;
    box-shadow: none !important;
}

/* Button */
.stButton > button {
    background: #e8e4dc !important;
    color: #0e0e0f !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    padding: 0.6rem 2rem !important;
    font-weight: 500 !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* Word count indicator */
.wc-indicator {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    padding: 0.3rem 0.7rem;
    border-radius: 4px;
    display: inline-block;
    margin-top: 0.4rem;
}
.wc-ok { background: #1a2a1a; color: #4a8a4a; border: 1px solid #2a4a2a; }
.wc-warn { background: #2a2a1a; color: #8a8a4a; border: 1px solid #4a4a2a; }
.wc-short { background: #2a1a1a; color: #8a4a4a; border: 1px solid #4a2a2a; }

/* Divider */
.tl-divider {
    border: none;
    border-top: 1px solid #2a2a2e;
    margin: 2rem 0;
}

/* Interpretation box */
.interp-box {
    background: #16161a;
    border: 1px solid #2a2a2e;
    border-radius: 8px;
    padding: 1.2rem 1.4rem;
    margin-top: 1.5rem;
}
.interp-title {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #5a5a65;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.8rem;
}
.interp-item {
    font-size: 0.85rem;
    color: #8a8a95;
    line-height: 1.6;
    margin-bottom: 0.4rem;
    padding-left: 0.8rem;
    border-left: 2px solid #2a2a2e;
}
.interp-item.positive { border-left-color: #4a8a4a; color: #a8c8a8; }
.interp-item.negative { border-left-color: #8a4a4a; color: #c8a8a8; }
.interp-item.neutral { border-left-color: #5a5a65; }

/* Error box */
.error-box {
    background: #1a1212;
    border: 1px solid #4a2a2a;
    border-radius: 8px;
    padding: 1rem 1.4rem;
    color: #c8a8a8;
    font-size: 0.85rem;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)


# ── Model loading (cached) ─────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_lrc_dependencies():
    """Load heavy LRC models once and cache."""
    errors = {}
    sem_model = None
    mask_pipeline = None

    try:
        from sentence_transformers import SentenceTransformer
        sem_model = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as e:
        errors['semantic'] = str(e)

    # Context-fit is optional and slow — only load if available
    try:
        from transformers import pipeline as hf_pipeline
        mask_pipeline = hf_pipeline("fill-mask", model="roberta-base", device=-1)
    except Exception as e:
        errors['context_fit'] = str(e)

    return sem_model, mask_pipeline, errors


@st.cache_resource(show_spinner=False)
def load_src_analyzer():
    try:
        from src_tool import analyze_text_quality
        return analyze_text_quality, None
    except Exception as e:
        return None, str(e)


# ── Helper functions ───────────────────────────────────────────────────────────

def word_count(text: str) -> int:
    return len(text.split())


def wc_badge(count: int) -> str:
    if count < 200:
        cls, label = "wc-short", f"⚠ {count} words — too short for reliable LRC"
    elif count < 500:
        cls, label = "wc-warn", f"△ {count} words — SRC reliable, LRC marginal"
    else:
        cls, label = "wc-ok", f"✓ {count} words — both analyses reliable"
    return f'<span class="wc-indicator {cls}">{label}</span>'


def hurst_interpretation(h: float) -> tuple:
    """Return (label, css_class, explanation) for a Hurst value."""
    if h >= 0.6:
        return "Persistent", "positive", "Strong long-range memory — characteristic of natural human writing"
    elif h >= 0.52:
        return "Mildly Persistent", "positive", "Moderate long-range memory — leans human"
    elif h >= 0.45:
        return "Random", "neutral", "Near-random structure — ambiguous signal"
    else:
        return "Anti-persistent", "negative", "Mean-reverting structure — more consistent with AI output"


def score_color(value: float, low_is_good: bool = False) -> str:
    """Return a hex colour on a green-amber-red scale."""
    if low_is_good:
        value = 1 - value
    if value >= 0.65:
        return "#4a8a4a"
    elif value >= 0.4:
        return "#8a8a4a"
    else:
        return "#8a4a4a"


def render_score_bar(label: str, value: float, min_val: float, max_val: float,
                     low_is_good: bool = False, fmt: str = ".3f"):
    norm = np.clip((value - min_val) / (max_val - min_val + 1e-9), 0, 1)
    color = score_color(norm, low_is_good)
    pct = norm * 100
    st.markdown(f"""
    <div class="score-bar-container">
        <div class="score-bar-label">
            <span>{label}</span>
            <span style="color:#e8e4dc">{value:{fmt}}</span>
        </div>
        <div class="score-bar-track">
            <div class="score-bar-fill" style="width:{pct:.1f}%; background:{color}"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def run_lrc_analysis(text: str, sem_model, mask_pipeline,
                     targets=None, presence_mode="or"):
    """Run LRC analysis, injecting pre-loaded models."""
    try:
        import lrc_tool as lrc

        if sem_model is not None:
            lrc._sem_model = sem_model
        if mask_pipeline is not None:
            lrc._mask = mask_pipeline

        kwargs = dict(
            target_word="was",
            dfa_only=False,
            use_surrogates=False,
            max_sents=500,
            presence_mode=presence_mode,
        )
        if targets:
            kwargs["targets"] = targets

        result = lrc.analyze_text(text, **kwargs)
        return result, None
    except Exception as e:
        return None, str(e)


def run_src_analysis(text: str, analyze_fn):
    """Run SRC feature analysis using analyze_text_quality."""
    try:
        return analyze_fn(text), None
    except Exception as e:
        return None, str(e)


# ── UI ─────────────────────────────────────────────────────────────────────────

# Header with tabs
st.markdown("""
<div class="tl-header">
    <p class="tl-title">TextLens</p>
    <p class="tl-subtitle">Long-range & short-range textual analysis</p>
</div>
""", unsafe_allow_html=True)

tab_analyse, tab_about = st.tabs(["Analyse", "About"])

with tab_about:
    st.markdown("""
    <div style="max-width:680px; padding:2rem 0;">
        <div style="font-family:'DM Serif Display',serif; font-size:1.6rem; color:#e8e4dc;
                    margin-bottom:1.2rem; letter-spacing:-0.01em;">
            About TextLens
        </div>
        <div style="font-family:'DM Sans',sans-serif; font-size:0.95rem; color:#8a8a95;
                    line-height:1.85;">
            <p>Welcome. I am Krishi, a literature graduate with a knack for building
            research-driven, business-oriented products. TextLens, which has solely been
            my undertaking, is something I have been working on to target better training
            data curation, content writing auditing, and user knowledge persistence —
            for example, a dialogic agent that tracks the persistence of a student's
            writings across various assessments.</p>
            <p>What started as a project to bridge the gap between my BA (Hons.) study
            in literature and my work experience as an early career business analyst has
            now become a potential business case I am currently exploring. I would be
            happy to hear from you — whether it is feedback, to discuss an idea, or to
            collaborate on something specific.</p>
            <p>Thank you.</p>
        </div>
        <div style="margin-top:1.6rem; padding:1rem 1.4rem;
                    background:#16161a; border:1px solid #2a2a2e; border-radius:8px;
                    display:inline-block;">
            <span style="font-family:'DM Mono',monospace; font-size:0.7rem;
                         color:#5a5a65; text-transform:uppercase; letter-spacing:0.1em;">
                Contact
            </span><br>
            <a href="mailto:krishisaran07@gmail.com"
               style="font-family:'DM Mono',monospace; font-size:0.85rem;
                      color:#c8b89a; text-decoration:none;">
                krishisaran07@gmail.com
            </a>
        </div>
    </div>
    """, unsafe_allow_html=True)

with tab_analyse:

    # Input area
    text_input = st.text_area(
        label="",
        placeholder="Paste your text here. Minimum 200 words for meaningful results; 500+ recommended.",
        height=240,
        key="text_input",
        label_visibility="collapsed"
    )

    # ── Optional keyword targeting ────────────────────────────────────────────
    with st.expander("⌥  Keyword targeting (optional — LRC only)", expanded=False):
        st.markdown("""
        <div style="font-family:'DM Mono',monospace; font-size:0.7rem; color:#5a5a65;
                    margin-bottom:0.8rem;">
            Enter target words to measure their long-range clustering or gap patterns.
            Leave blank to use the default word presence channel.
        </div>
        """, unsafe_allow_html=True)
        col_kw, col_mode = st.columns([2, 1])
        with col_kw:
            keyword_input = st.text_input(
                label="",
                placeholder="e.g. memory, time, loss  (comma-separated)",
                key="keyword_input",
                label_visibility="collapsed"
            )
        with col_mode:
            presence_mode = st.selectbox(
                label="",
                options=["or", "gap", "density"],
                format_func=lambda x: {
                    "or":      "Presence (0/1)",
                    "gap":     "Inter-arrival gaps",
                    "density": "Windowed density"
                }[x],
                key="presence_mode",
                label_visibility="collapsed"
            )
        st.markdown("""
        <div style="font-family:'DM Mono',monospace; font-size:0.65rem; color:#3a3a45; margin-top:0.4rem;">
            Presence: binary signal per token · Gaps: log-distance between hits ·
            Density: rolling frequency window
        </div>
        """, unsafe_allow_html=True)

    col_wc, col_btn = st.columns([3, 1])

    with col_wc:
        if text_input.strip():
            wc = word_count(text_input)
            st.markdown(wc_badge(wc), unsafe_allow_html=True)

    with col_btn:
        analyse = st.button("Analyse →", use_container_width=True)

# ── Analysis ───────────────────────────────────────────────────────────────────

if analyse:
    if not text_input.strip():
        st.markdown('<div class="error-box">Please paste some text before running analysis.</div>',
                    unsafe_allow_html=True)
    elif word_count(text_input) < 100:
        st.markdown('<div class="error-box">Text is too short. Please provide at least 100 words.</div>',
                    unsafe_allow_html=True)
    else:
        # Load models
        with st.spinner("Loading models on first run — this takes ~30 seconds once…"):
            sem_model, mask_pipeline, model_errors = load_lrc_dependencies()
            src_detector, src_error = load_src_analyzer()

        # Run analyses in parallel-ish
        lrc_result, lrc_error = None, None
        src_features, src_error_msg = None, None

        # Parse optional keyword targets
        user_targets = None
        user_presence_mode = st.session_state.get("presence_mode", "or")
        raw_kw = st.session_state.get("keyword_input", "").strip()
        if raw_kw:
            user_targets = [t.strip().lower() for t in raw_kw.split(",") if t.strip()]

        with st.spinner("Analysing…"):
            lrc_result, lrc_error = run_lrc_analysis(
                text_input, sem_model, mask_pipeline,
                targets=user_targets,
                presence_mode=user_presence_mode
            )
            if src_detector:
                src_features, src_error_msg = run_src_analysis(text_input, src_detector)

        st.markdown('<hr class="tl-divider">', unsafe_allow_html=True)

        # ── LRC Results ──────────────────────────────────────────────────────
        st.markdown('<div class="section-header">Long-Range Correlations (LRC)</div>',
                    unsafe_allow_html=True)

        if lrc_error:
            st.markdown(f'<div class="error-box">LRC analysis unavailable: {lrc_error}<br>'
                        f'Make sure lrc_tool.py is in the same directory as app.py.</div>',
                        unsafe_allow_html=True)
        elif lrc_result:
            # Aggregate score + verdict
            agg = lrc_result.aggregate_score
            st.markdown(f"""
            <div class="verdict-banner">
                <div class="verdict-label">Aggregate Score</div>
                <div class="verdict-text">{agg:.3f} — {lrc_result.verdict}</div>
            </div>
            """, unsafe_allow_html=True)

            # Individual encodings
            enc = lrc_result.encoding_values

            # Detect the actual word channel key (varies by presence_mode)
            word_key = next((k for k in enc if k.startswith("word_")), None)
            word_mode_label = "Word Presence"
            if word_key:
                if "interarrival" in word_key:
                    word_mode_label = "Word Inter-arrival Gaps"
                elif "density" in word_key:
                    word_mode_label = "Word Density"

            enc_display = {
                word_mode_label:        (word_key,            0.3, 0.9, False),
                "Sentence Lengths":     ("sentence_lengths",  0.3, 0.9, False),
                "Function Words":       ("function_words",    0.3, 0.9, False),
                "Punctuation Cadence":  ("punctuation_cadence", 0.3, 0.9, False),
                "Semantic Drift":       ("semantic_drift",    0.3, 0.9, False),
            }

            cols = st.columns(2)
            for i, (display_name, (key, lo, hi, lig)) in enumerate(enc_display.items()):
                if not key:
                    continue
                # For non-word channels, match by prefix; word channel already resolved
                if display_name == word_mode_label:
                    matched_key = key
                else:
                    matched_key = next((k for k in enc if k.startswith(key.split("_any")[0])), None)
                if matched_key and matched_key in enc:
                    stat = enc[matched_key]
                    label, css_cls, explanation = hurst_interpretation(stat.value)
                    with cols[i % 2]:
                        render_score_bar(display_name, stat.value, lo, hi, lig)

            # Interpretations
            interp_items = []
            for display_name, (key, lo, hi, lig) in enc_display.items():
                if not key:
                    continue
                if display_name == word_mode_label:
                    matched_key = key
                else:
                    matched_key = next((k for k in enc if k.startswith(key.split("_any")[0])), None)
                if matched_key and matched_key in enc:
                    stat = enc[matched_key]
                    label, css_cls, explanation = hurst_interpretation(stat.value)
                    interp_items.append((display_name, label, css_cls, explanation, stat.method, stat.n))

            if interp_items:
                items_html = ""
                for name, label, css_cls, explanation, method, n in interp_items:
                    items_html += f'<div class="interp-item {css_cls}"><strong>{name}</strong> ({label}, n={n}, {method}) — {explanation}</div>'
                st.markdown(f"""
                <div class="interp-box">
                    <div class="interp-title">Interpretation</div>
                    {items_html}
                </div>
                """, unsafe_allow_html=True)

            # Punctuation Fano factor
            if lrc_result.punc_fano is not None:
                st.markdown(f"""
                <div class="metric-card" style="margin-top:0.75rem">
                    <div class="metric-label">Punctuation Burstiness (Fano Factor)</div>
                    <div class="metric-value">{lrc_result.punc_fano:.3f}</div>
                    <div class="metric-sub">Higher = more irregular punctuation rhythm (human-like)</div>
                </div>
                """, unsafe_allow_html=True)

        # ── SRC Results ──────────────────────────────────────────────────────
        st.markdown('<hr class="tl-divider">', unsafe_allow_html=True)
        st.markdown('<div class="section-header">Short-Range Features (SRC)</div>',
                    unsafe_allow_html=True)

        if src_error:
            st.markdown(f'<div class="error-box">SRC analysis unavailable: {src_error}<br>'
                        f'Make sure src_tool.py is in the same directory as app.py.</div>',
                        unsafe_allow_html=True)
        elif src_features and 'error' not in src_features:
            auth      = src_features['authenticity_score']
            qual      = src_features['quality_score']
            cls_label = src_features['classification']
            balance   = float(src_features.get('balance_index', 0.0))
            qb        = src_features.get('quality_breakdown', {})
            dm        = src_features['detailed_metrics']

            # ── Top score cards ───────────────────────────────────────────────
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Authenticity Score</div>
                    <div class="metric-value">{auth:.0f}<span style="font-size:1rem;color:#5a5a65">/100</span></div>
                    <div class="metric-sub">{cls_label} · confidence {src_features.get("confidence", 0):.0%}</div>
                </div>""", unsafe_allow_html=True)
            with col_b:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Quality Score</div>
                    <div class="metric-value">{qual:.0f}<span style="font-size:1rem;color:#5a5a65">/100</span></div>
                    <div class="metric-sub">Structural quality</div>
                </div>""", unsafe_allow_html=True)
            with col_c:
                ab = abs(balance)
                sev = "Slight" if ab < 0.15 else ("Moderate" if ab < 0.35 else "Strong")
                if balance > 0.02:   bal_label = f"{sev} Overwritten"
                elif balance < -0.02: bal_label = f"{sev} Underwritten"
                else:                bal_label = "Human-like"
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Balance Index</div>
                    <div class="metric-value">{balance:+.2f}</div>
                    <div class="metric-sub">{bal_label}</div>
                </div>""", unsafe_allow_html=True)

            # ── Balance bar ───────────────────────────────────────────────────
            # b in [-1,1]: left = underwritten, right = overwritten, centre = human
            pct_left  = max(0.0, -balance) * 50   # fills left half
            pct_right = max(0.0,  balance) * 50   # fills right half
            left_fill_w  = f"{pct_left:.1f}%"
            right_fill_w = f"{pct_right:.1f}%"
            left_bg   = "#5a3a3a" if pct_left  > 0 else "transparent"
            right_bg  = "#3a4a5a" if pct_right > 0 else "transparent"

            st.markdown(f"""
            <div class="score-bar-container" style="margin-top:1rem">
                <div class="metric-label" style="margin-bottom:0.6rem">Authenticity Balance</div>
                <div style="display:flex; align-items:center; gap:0; height:12px; border-radius:6px; overflow:hidden; background:#1e1e22;">
                    <!-- left background -->
                    <div style="flex:1; height:100%; display:flex; justify-content:flex-end;">
                        <div style="width:{left_fill_w}; background:{left_bg}; height:100%; border-radius:4px 0 0 4px;"></div>
                    </div>
                    <!-- centre tick -->
                    <div style="width:2px; height:100%; background:#5a5a65; flex-shrink:0;"></div>
                    <!-- right background -->
                    <div style="flex:1; height:100%; display:flex; justify-content:flex-start;">
                        <div style="width:{right_fill_w}; background:{right_bg}; height:100%; border-radius:0 4px 4px 0;"></div>
                    </div>
                </div>
                <div style="display:flex; justify-content:space-between; margin-top:0.4rem;">
                    <span style="font-family:'DM Mono',monospace; font-size:0.62rem; color:#5a5a65;">← Underwritten</span>
                    <span style="font-family:'DM Mono',monospace; font-size:0.62rem; color:#5a5a65;">Human-like</span>
                    <span style="font-family:'DM Mono',monospace; font-size:0.62rem; color:#5a5a65;">Overwritten →</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Quality breakdown bars ─────────────────────────────────────────
            if qb:
                st.markdown('<div class="section-header">Quality Breakdown</div>', unsafe_allow_html=True)
                for dim, val in [("Clarity", qb.get("clarity",0)), ("Coherence", qb.get("coherence",0)),
                                 ("Readability", qb.get("readability",0)), ("Specificity", qb.get("specificity",0)),
                                 ("Voice", qb.get("voice",0))]:
                    color = "#4a8a4a" if val >= 65 else ("#8a8a4a" if val >= 40 else "#8a4a4a")
                    st.markdown(f"""
                    <div class="score-bar-container" style="padding:0.7rem 1.4rem; margin-bottom:0.4rem;">
                        <div class="score-bar-label">
                            <span>{dim}</span>
                            <span style="color:#e8e4dc">{val:.0f}</span>
                        </div>
                        <div class="score-bar-track">
                            <div class="score-bar-fill" style="width:{val}%; background:{color}"></div>
                        </div>
                    </div>""", unsafe_allow_html=True)

            # ── Detailed metrics ──────────────────────────────────────────────
            st.markdown('<div class="section-header">Detailed Metrics</div>', unsafe_allow_html=True)
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown('<div class="section-header" style="font-size:0.65rem">Rhythm</div>',
                            unsafe_allow_html=True)
                rhy = dm['rhythm']
                render_score_bar("Rhythm Variety",       rhy['rhythm_variety'],      0, 1.2)
                render_score_bar("Avg Sentence Length",  rhy['avg_sentence_length'], 0, 40, fmt=".1f")
                render_score_bar("Short Sentence Ratio", rhy['short_sentence_ratio'],0, 0.5)

            with col2:
                st.markdown('<div class="section-header" style="font-size:0.65rem">Lexical & Transitions</div>',
                            unsafe_allow_html=True)
                mtld_val = float(dm['mtld']) if dm.get('mtld') else 0.0
                render_score_bar("MTLD", mtld_val, 0, 150, fmt=".1f")
                trans = dm['transitions']
                render_score_bar("Transition Quality", trans['transition_quality'], 0, 1)
                render_score_bar("Mechanical Ratio",   trans['mechanical_ratio'],   0, 0.5, low_is_good=True)

            with col3:
                st.markdown('<div class="section-header" style="font-size:0.65rem">Authenticity Signals</div>',
                            unsafe_allow_html=True)
                render_score_bar("Em-dash Density",       dm['em_dash']['em_dash_density'],             0, 5, low_is_good=True)
                render_score_bar("Register Stability",    dm['register']['register_stability'],          0, 1)
                render_score_bar("Parenthetical Density", dm['parentheticals']['parenthetical_density'], 0, 6, low_is_good=True)

            # ── AoA metrics ───────────────────────────────────────────────────
            aoa = dm.get('aoa', {})
            if aoa:
                aoa_density = aoa.get('abstract_metaphor_density', 0)
                abstract_share = aoa.get('abstract_density', 0)
                aoa_level = "Minimal" if aoa_density < 0.1 else ("Moderate" if aoa_density < 0.3 else "High")
                examples  = aoa.get('examples', [])
                ex_html   = ('<span style="color:#5a5a65"> — e.g. ' +
                             ', '.join(f'<em>{e}</em>' for e in examples[:3]) + '</span>') if examples else ''
                st.markdown(f"""
                <div class="metric-card" style="margin-top:0.75rem">
                    <div class="metric-label">Abstract Language & Metaphor (AoA)</div>
                    <div style="font-size:0.85rem; color:#8a8a95; line-height:1.7">
                        Metaphor density: <strong style="color:#e8e4dc">{aoa_level}</strong>
                        ({aoa_density:.2f}/sentence){ex_html}<br>
                        Abstract word share: <strong style="color:#e8e4dc">{abstract_share*100:.1f}%</strong>
                    </div>
                </div>""", unsafe_allow_html=True)

            # ── CIL offenders ─────────────────────────────────────────────────
            offenders = dm.get('context', {}).get('offender_examples', [])
            if offenders:
                rows = ""
                for o in offenders[:4]:
                    preview = o['sentence'][:130] + ("…" if len(o['sentence']) > 130 else "")
                    rows += f'<div class="interp-item negative" style="margin-bottom:0.5rem"><span style="color:#5a5a65; font-family:DM Mono,monospace; font-size:0.68rem;">sent #{o["index"]+1} · CIL {o["cil"]} · {o["reason"]}</span><br>{preview}</div>'
                st.markdown(f"""
                <div class="interp-box" style="margin-top:0.75rem">
                    <div class="interp-title">Context-Inappropriate Diversity (CIL) Examples</div>
                    {rows}
                </div>""", unsafe_allow_html=True)

            # ── Strengths & Concerns ──────────────────────────────────────────
            strengths = src_features.get('strengths', [])
            concerns  = src_features.get('concerns', [])
            s_html = "".join(f'<div class="interp-item positive">✓ {s}</div>' for s in strengths) or '<div class="interp-item neutral">No notable strengths flagged</div>'
            c_html = "".join(f'<div class="interp-item negative">⚠ {c}</div>' for c in concerns)  or '<div class="interp-item neutral">No concerns flagged</div>'
            st.markdown(f"""
            <div class="interp-box">
                <div class="interp-title">Strengths</div>{s_html}
            </div>
            <div class="interp-box" style="margin-top:0.75rem">
                <div class="interp-title">Concerns</div>{c_html}
            </div>""", unsafe_allow_html=True)

        elif src_features and 'error' in src_features:
            st.markdown(f'<div class="error-box">{src_features["error"]}</div>', unsafe_allow_html=True)

        # ── Save to benchmark log ─────────────────────────────────────────────
        log_entry = {
            'timestamp':        datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'word_count':       word_count(text_input),
            'keywords':         raw_kw if raw_kw else 'default',
            'presence_mode':    user_presence_mode,
            'text_preview':     text_input.strip()[:80].replace('\n', ' ') + '…',
        }
        if lrc_result:
            log_entry['lrc_aggregate']  = round(lrc_result.aggregate_score, 3)
            log_entry['lrc_verdict']    = lrc_result.verdict
            log_entry['punc_fano']      = round(lrc_result.punc_fano, 3) if lrc_result.punc_fano else None
            enc = lrc_result.encoding_values
            for ch in ['sentence_lengths', 'function_words', 'punctuation_cadence', 'semantic_drift']:
                if ch in enc:
                    log_entry[f'lrc_{ch}'] = round(enc[ch].value, 3)
            # word presence channel (name varies)
            wp_key = next((k for k in enc if k.startswith('word_')), None)
            if wp_key:
                log_entry['lrc_word_presence'] = round(enc[wp_key].value, 3)
        if src_features and 'error' not in src_features:
            log_entry['src_authenticity']  = src_features.get('authenticity_score')
            log_entry['src_quality']        = src_features.get('quality_score')
            log_entry['src_classification'] = src_features.get('classification')
            log_entry['src_balance']        = round(float(src_features.get('balance_index', 0)), 3)
            dm = src_features.get('detailed_metrics', {})
            log_entry['src_mtld']           = round(float(dm.get('mtld', 0)), 1)
            log_entry['src_rhythm_variety'] = round(float(dm.get('rhythm', {}).get('rhythm_variety', 0)), 3)
            log_entry['src_transition_q']   = round(float(dm.get('transitions', {}).get('transition_quality', 0)), 3)
            log_entry['src_em_dash']        = dm.get('em_dash', {}).get('em_dash_present', False)
        st.session_state.benchmark_log.append(log_entry)

        # ── Footer note ──────────────────────────────────────────────────────
        st.markdown('<hr class="tl-divider">', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-family:'DM Mono',monospace; font-size:0.65rem; color:#3a3a45; text-align:center; padding-bottom:2rem;">
            TextLens — LRC + SRC analysis engine · Results are probabilistic, not definitive
        </div>
        """, unsafe_allow_html=True)

# ── Benchmark log (always visible if entries exist) ────────────────────────────
if st.session_state.benchmark_log:
    st.markdown('<hr class="tl-divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Benchmarking Log — This Session</div>', unsafe_allow_html=True)

    df = pd.DataFrame(st.session_state.benchmark_log)

    # Display table
    st.dataframe(
        df[[c for c in [
            'timestamp', 'word_count',
            'lrc_aggregate', 'lrc_verdict',
            'src_authenticity', 'src_quality', 'src_classification', 'src_balance',
            'src_mtld', 'src_rhythm_variety',
            'text_preview'
        ] if c in df.columns]],
        use_container_width=True,
        hide_index=True
    )

    col_clear, col_download = st.columns([1, 2])

    with col_download:
        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="⬇ Download full benchmark CSV",
            data=csv_buffer.getvalue(),
            file_name=f"textlens_benchmark_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col_clear:
        if st.button("Clear log", use_container_width=True):
            st.session_state.benchmark_log = []
            st.rerun()
