# ==========================================
# PHASE 4 — AI Semantic Media Search Engine
# ==========================================
# NOTE: Critical Windows stability fixes (WINHTTP.dll crash, asyncio,
# proxy patching, env vars) are applied BEFORE this file runs via the
# _winhttp_fix.pth site hook in the conda environment's site-packages.
# See: <conda_env>/lib/site-packages/_winhttp_fix.py

import os
import sys
import html as html_module
import faulthandler

faulthandler.enable()

# Additional env guards (safe to re-set; these supplement the site hook)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TQDM_MONITOR_INTERVAL"] = "0"

import streamlit as st
import torch

# Workaround for Streamlit rerun crash scanning torch.classes
try:
    torch.classes.__path__ = []
except Exception:
    pass

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range

torch.set_num_threads(1)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="AI Semantic Media Search",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# 2. PREMIUM DESIGN SYSTEM — CSS
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');

/* ── Reset & Base ─────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

.stApp {
    background: #07080d;
    color: #e2e8f0;
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Remove default Streamlit header chrome */
header, [data-testid="stHeader"] {
    background-color: transparent !important;
}

/* Animated ambient glow behind the page */
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background:
        radial-gradient(ellipse 70% 50% at 20% 30%, rgba(99,102,241,.08), transparent),
        radial-gradient(ellipse 60% 45% at 80% 70%, rgba(168,85,247,.06), transparent);
    pointer-events: none;
    z-index: 0;
}

/* ── Sidebar ──────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c0e18 0%, #0f1120 100%) !important;
    border-right: 1px solid rgba(255,255,255,.04);
}

[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] label {
    color: #94a3b8;
}

.sidebar-brand {
    display: flex;
    align-items: center;
    gap: .6rem;
    margin-bottom: .25rem;
}

.sidebar-brand-icon {
    width: 36px;
    height: 36px;
    background: linear-gradient(135deg, #818cf8 0%, #c084fc 100%);
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.15rem;
}

.sidebar-brand-text {
    font-family: 'Outfit', sans-serif;
    font-weight: 700;
    font-size: 1.15rem;
    color: #fff;
}

.sidebar-section-title {
    font-family: 'Outfit', sans-serif;
    font-weight: 600;
    font-size: .78rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: .1em;
    margin: 1.5rem 0 .6rem;
}

.sidebar-footer {
    margin-top: 2rem;
    padding: .85rem;
    background: rgba(255,255,255,.02);
    border: 1px solid rgba(255,255,255,.04);
    border-radius: 10px;
    font-size: .72rem;
    color: #475569;
    line-height: 1.5;
}

.sidebar-footer span { color: #818cf8; font-weight: 600; }

/* ── Hero Section ────────────────────────────── */
.hero {
    position: relative;
    text-align: center;
    padding: 3rem 2rem 2.5rem;
    margin-bottom: 2.5rem;
    border-radius: 24px;
    background: linear-gradient(135deg, rgba(99,102,241,.06) 0%, rgba(168,85,247,.06) 50%, rgba(244,114,182,.04) 100%);
    border: 1px solid rgba(99,102,241,.12);
    overflow: hidden;
    box-shadow:
        0 0 60px rgba(99,102,241,.05),
        0 20px 50px rgba(0,0,0,.25);
}

.hero::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -30%;
    width: 160%;
    height: 200%;
    background: conic-gradient(
        from 220deg at 50% 50%,
        transparent 0deg,
        rgba(99,102,241,.04) 60deg,
        transparent 120deg,
        rgba(192,132,252,.04) 200deg,
        transparent 260deg,
        rgba(244,114,182,.03) 320deg,
        transparent 360deg
    );
    animation: heroSpin 20s linear infinite;
    pointer-events: none;
}

@keyframes heroSpin { to { transform: rotate(360deg); } }

.hero-title {
    position: relative;
    font-family: 'Outfit', sans-serif;
    font-size: 2.85rem;
    font-weight: 800;
    background: linear-gradient(95deg, #a5b4fc 0%, #c084fc 35%, #f9a8d4 70%, #fbbf24 100%);
    background-size: 200% 200%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: heroGradient 6s ease-in-out infinite;
    margin: 0 0 .7rem;
    letter-spacing: -.02em;
}

@keyframes heroGradient {
    0%, 100% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
}

.hero-tagline {
    position: relative;
    font-size: 1.1rem;
    color: #94a3b8;
    max-width: 620px;
    margin: 0 auto;
    font-weight: 300;
    line-height: 1.6;
}

.hero-tagline strong { color: #c4b5fd; font-weight: 500; }

/* ── Search input area ───────────────────────── */
[data-testid="stTextInput"] input {
    background: rgba(15,17,30,.7) !important;
    border: 1px solid rgba(99,102,241,.2) !important;
    border-radius: 14px !important;
    color: #e2e8f0 !important;
    padding: .85rem 1.1rem !important;
    font-size: 1.05rem !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    transition: all .3s ease !important;
}

[data-testid="stTextInput"] input:focus {
    border-color: rgba(129,140,248,.5) !important;
    box-shadow: 0 0 0 3px rgba(129,140,248,.12) !important;
}

[data-testid="stTextInput"] input::placeholder {
    color: #475569 !important;
    font-style: italic;
}

/* ── Results counter chip ────────────────────── */
.results-chip {
    display: inline-flex;
    align-items: center;
    gap: .45rem;
    background: rgba(99,102,241,.08);
    border: 1px solid rgba(99,102,241,.15);
    color: #a5b4fc;
    padding: .4rem .9rem;
    border-radius: 30px;
    font-size: .85rem;
    font-weight: 600;
    margin-bottom: 1.5rem;
}

/* ── Media Result Cards ──────────────────────── */
.media-card {
    position: relative;
    background: rgba(15,17,30,.65);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,.05);
    border-radius: 18px;
    padding: 1.75rem;
    margin-bottom: 1.3rem;
    transition: all .35s cubic-bezier(.4,0,.2,1);
    box-shadow: 0 4px 24px rgba(0,0,0,.2);
    overflow: hidden;
}

.media-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #818cf8, #c084fc, #f472b6);
    opacity: 0;
    transition: opacity .35s ease;
}

.media-card:hover {
    transform: translateY(-5px);
    border-color: rgba(129,140,248,.25);
    box-shadow: 0 20px 50px rgba(99,102,241,.1), 0 0 0 1px rgba(129,140,248,.1);
}

.media-card:hover::before { opacity: 1; }

/* Card rank number */
.card-rank {
    position: absolute;
    top: 1.1rem;
    right: 1.3rem;
    width: 34px;
    height: 34px;
    background: rgba(99,102,241,.1);
    border: 1px solid rgba(99,102,241,.2);
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Outfit', sans-serif;
    font-weight: 700;
    font-size: .9rem;
    color: #818cf8;
}

.card-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: #fff;
    margin: 0 0 .15rem;
    padding-right: 3rem;
}

.card-year-inline {
    font-size: .85rem;
    color: #64748b;
    font-weight: 500;
    margin-bottom: .85rem;
}

/* Badges */
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: .45rem;
    margin-bottom: 1rem;
}

.badge {
    font-size: .68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .06em;
    padding: .22rem .7rem;
    border-radius: 30px;
    display: inline-flex;
    align-items: center;
    gap: .25rem;
}

.badge-type {
    background: rgba(244,114,182,.08);
    color: #f9a8d4;
    border: 1px solid rgba(244,114,182,.15);
}

.badge-genre {
    background: rgba(129,140,248,.08);
    color: #a5b4fc;
    border: 1px solid rgba(129,140,248,.15);
}

.badge-match-high {
    background: rgba(52,211,153,.08);
    color: #6ee7b7;
    border: 1px solid rgba(52,211,153,.15);
}

.badge-match-mid {
    background: rgba(251,191,36,.08);
    color: #fcd34d;
    border: 1px solid rgba(251,191,36,.15);
}

.badge-match-low {
    background: rgba(248,113,113,.08);
    color: #fca5a5;
    border: 1px solid rgba(248,113,113,.15);
}

.badge-popularity {
    background: rgba(251,146,60,.08);
    color: #fdba74;
    border: 1px solid rgba(251,146,60,.15);
}

/* Overview text */
.card-overview {
    font-size: .92rem;
    line-height: 1.7;
    color: #b0bec5;
    margin: 0;
}

/* Match score bar */
.score-track {
    width: 100%;
    height: 4px;
    background: rgba(255,255,255,.04);
    border-radius: 10px;
    margin-top: 1.2rem;
    overflow: hidden;
}

.score-fill {
    height: 100%;
    border-radius: 10px;
    transition: width .6s cubic-bezier(.4,0,.2,1);
}

.score-fill-high { background: linear-gradient(90deg, #34d399, #6ee7b7); }
.score-fill-mid  { background: linear-gradient(90deg, #fbbf24, #fcd34d); }
.score-fill-low  { background: linear-gradient(90deg, #f87171, #fca5a5); }

/* ── Suggestion Landing ──────────────────────── */
.suggestions {
    background: rgba(15,17,30,.4);
    border: 1px dashed rgba(255,255,255,.06);
    border-radius: 16px;
    padding: 2rem;
    margin-top: 1rem;
}

.suggestions-heading {
    font-family: 'Outfit', sans-serif;
    font-weight: 600;
    font-size: 1rem;
    color: #64748b;
    margin-bottom: 1rem;
}

.suggestion-item {
    display: flex;
    align-items: center;
    gap: .6rem;
    padding: .6rem .85rem;
    margin-bottom: .5rem;
    background: rgba(255,255,255,.02);
    border: 1px solid rgba(255,255,255,.03);
    border-radius: 10px;
    color: #94a3b8;
    font-size: .9rem;
    transition: all .25s ease;
}

.suggestion-item:hover {
    background: rgba(99,102,241,.06);
    border-color: rgba(99,102,241,.15);
    color: #c4b5fd;
}

.suggestion-icon {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: .85rem;
    flex-shrink: 0;
}

/* ── Empty state ─────────────────────────────── */
.empty-state {
    text-align: center;
    padding: 3rem 1rem;
}

.empty-state-icon {
    font-size: 3rem;
    margin-bottom: .75rem;
}

.empty-state-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.2rem;
    font-weight: 600;
    color: #94a3b8;
}

.empty-state-text {
    font-size: .88rem;
    color: #64748b;
    max-width: 400px;
    margin: .5rem auto 0;
}

/* ── Divider override ────────────────────────── */
hr {
    border: none;
    border-top: 1px solid rgba(255,255,255,.04);
    margin: 1.5rem 0;
}

/* ── Spinner override ────────────────────────── */
.stSpinner > div {
    border-top-color: #818cf8 !important;
}

/* ── Scrollbar ───────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(99,102,241,.3); border-radius: 10px; }
::-webkit-scrollbar-thumb:hover { background: rgba(99,102,241,.5); }

/* ── Streamlit elements cleanup ──────────────── */
.stDeployButton, #MainMenu, footer { display: none !important; }

/* Selectbox, slider labels */
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label {
    color: #94a3b8 !important;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD MODEL (cached)
# ==========================================
@st.cache_resource
def load_model():
    return SentenceTransformer("BAAI/bge-base-en-v1.5", device="cpu", local_files_only=True)

with st.spinner("Initializing AI Engine…"):
    model = load_model()

COLLECTION_NAME = "media_catalog"


def execute_search(query_vector, query_filter, limit):
    """Open a short-lived Qdrant connection, run the query, and close."""
    absolute_db_path = os.path.abspath("./local_qdrant_db")
    lock_file = os.path.join(absolute_db_path, ".lock")
    if os.path.exists(lock_file):
        try:
            os.remove(lock_file)
        except Exception:
            pass

    client = QdrantClient(path=absolute_db_path)
    try:
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
        ).points
        return results
    finally:
        client.close()


# ==========================================
# 4. SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown('<div class="sidebar-brand"><div class="sidebar-brand-icon">🎬</div><div class="sidebar-brand-text">MediaSearch AI</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-title">Search Filters</div>', unsafe_allow_html=True)

    genre_options = ["Any", "Sci-Fi", "Action", "Drama", "Comedy", "Horror", "Thriller", "Romance", "Animation", "Adventure", "Fantasy", "Crime", "Mystery"]
    selected_genre = st.selectbox("Genre:", genre_options, index=0)

    min_year = st.slider("Minimum Release Year:", min_value=2000, max_value=2026, value=2000)
    top_k = st.slider("Results to Show:", min_value=1, max_value=10, value=4)

    st.markdown('<div class="sidebar-footer">Powered by <span>BGE-base-en-v1.5</span> embeddings<br/>Vector DB: <span>Qdrant</span> (local)</div>', unsafe_allow_html=True)

# ==========================================
# 5. HERO
# ==========================================
st.markdown("""
<div class="hero">
    <h1 class="hero-title">AI Semantic Media Search</h1>
    <p class="hero-tagline">
        Describe a <strong>mood</strong>, <strong>plot</strong>, or <strong>theme</strong> —
        the AI finds movies &amp; shows that match your imagination.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 6. SEARCH INPUT
# ==========================================
query_text = st.text_input(
    "What do you want to watch?",
    placeholder="e.g., A mind-bending time-travel thriller with a twist ending…",
    key="search_query",
    label_visibility="collapsed",
)

# ==========================================
# 7. SUGGESTION PANEL (landing state)
# ==========================================
if not query_text:
    suggestions = [
        ("🪐", "A mind-bending heist inside layered subconscious realities"),
        ("⚽", "A wholesome feel-good sports comedy show about soccer"),
        ("🚀", "A team of astronauts searching for a new planet through wormholes"),
        ("👻", "Classic haunted house jumpscares and demonic presence"),
        ("🤖", "AI gaining sentience and questioning what it means to be alive"),
        ("🗡️", "Medieval political intrigue with dragons and betrayal"),
    ]
    st.markdown('<div class="suggestions"><div class="suggestions-heading">💡 Try searching for concepts like:</div>', unsafe_allow_html=True)
    for icon, text in suggestions:
        st.markdown(f'<div class="suggestion-item"><div class="suggestion-icon">{icon}</div><span>{text}</span></div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ==========================================
# 8. SEARCH RESULTS
# ==========================================
if query_text:
    with st.spinner("Analyzing semantic vectors…"):
        try:
            query_vector = model.encode(query_text, convert_to_numpy=True).tolist()

            must_conditions = []
            if selected_genre != "Any":
                must_conditions.append(FieldCondition(key="genre", match=MatchValue(value=selected_genre)))
            if min_year > 2000:
                must_conditions.append(FieldCondition(key="release_year", range=Range(gte=min_year)))

            query_filter = Filter(must=must_conditions) if must_conditions else None

            search_results = execute_search(
                query_vector=query_vector,
                query_filter=query_filter,
                limit=top_k,
            )

            if not search_results:
                st.markdown('<div class="empty-state"><div class="empty-state-icon">🔍</div><div class="empty-state-title">No matches found</div><div class="empty-state-text">Try a broader description or loosen the genre / year filters in the sidebar.</div></div>', unsafe_allow_html=True)
            else:
                st.markdown(
                    f'<div class="results-chip">🎯 {len(search_results)} result{"s" if len(search_results) != 1 else ""} for your query</div>',
                    unsafe_allow_html=True,
                )

                for rank, hit in enumerate(search_results, 1):
                    title = html_module.escape(hit.payload.get("title", "Unknown Title"))
                    year = hit.payload.get("release_year", "N/A")
                    genre = html_module.escape(hit.payload.get("genre", "General"))
                    media_type = html_module.escape(hit.payload.get("type", "Movie"))

                    if "type" in hit.payload and "genre" not in hit.payload:
                        genre = "General"
                        media_type = html_module.escape(hit.payload.get("type", "Movie"))
                    elif "genre" in hit.payload and "type" not in hit.payload:
                        media_type = "Movie"

                    raw_overview = hit.payload.get(
                        "overview", hit.payload.get("description", "No description available.")
                    )
                    overview = html_module.escape(raw_overview)
                    popularity = hit.payload.get("popularity")

                    # Compute match percentage
                    match_pct = int(((hit.score + 1) / 2) * 100) if hit.score is not None else 0

                    # Determine colour tier
                    if match_pct >= 75:
                        tier_class = "high"
                    elif match_pct >= 50:
                        tier_class = "mid"
                    else:
                        tier_class = "low"

                    popularity_badge = ""
                    if popularity:
                        popularity_badge = f'<span class="badge badge-popularity">🔥 Pop: {popularity:.0f}</span>'

                    # Build card HTML WITHOUT leading whitespace to prevent
                    # Streamlit's markdown parser from treating it as a code block
                    card_html = (
                        f'<div class="media-card">'
                        f'<div class="card-rank">#{rank}</div>'
                        f'<h3 class="card-title">{title}</h3>'
                        f'<div class="card-year-inline">📅 {year}</div>'
                        f'<div class="badge-row">'
                        f'<span class="badge badge-type">🎬 {media_type}</span>'
                        f'<span class="badge badge-genre">🏷️ {genre}</span>'
                        f'<span class="badge badge-match-{tier_class}">🎯 {match_pct}% Match</span>'
                        f'{popularity_badge}'
                        f'</div>'
                        f'<p class="card-overview">{overview}</p>'
                        f'<div class="score-track">'
                        f'<div class="score-fill score-fill-{tier_class}" style="width:{match_pct}%"></div>'
                        f'</div>'
                        f'</div>'
                    )
                    st.markdown(card_html, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error querying database: {e}")