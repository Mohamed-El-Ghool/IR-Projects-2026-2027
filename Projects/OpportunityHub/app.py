import streamlit as st
import html
import numpy as np

from src.retrieval.search import (
    OpportunitySearch,
    detect_intent,
    translate_query,
    build_query_vector,
    cosine_scores,
    is_remote
)


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="OpportunityHub | AI Opportunity Search",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 0%, #20204b 0%, transparent 35%),
        linear-gradient(135deg, #080d1c, #10162b);
    color: #f8fafc;
}

header {
    background: transparent !important;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* HERO */

.hero {
    padding: 45px 35px;
    border-radius: 24px;
    background: linear-gradient(
        120deg,
        #171d3b,
        #30245b,
        #17294d
    );
    border: 1px solid rgba(255,255,255,0.1);
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 43px;
    font-weight: 800;
    color: white;
    margin-bottom: 15px;
}

.hero p {
    font-size: 16px;
    color: #c4c9e7;
    line-height: 1.8;
}

.badge {
    display: inline-block;
    background: rgba(139,92,246,0.2);
    color: #c4b5fd;
    border: 1px solid rgba(167,139,250,0.3);
    padding: 7px 15px;
    border-radius: 30px;
    font-size: 12px;
    margin-bottom: 15px;
}

/* SECTION TITLES */

.section-title {
    font-size: 23px;
    font-weight: 700;
    color: white;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* RESULT CARDS */

.result-card {
    background: linear-gradient(145deg, #171f36, #111a30);
    border: 1px solid #293653;
    border-radius: 18px;
    padding: 23px;
    margin-bottom: 17px;
    transition: 0.3s;
}

.result-card:hover {
    border-color: #8b5cf6;
    box-shadow: 0 8px 30px rgba(124,58,237,0.12);
}

.result-title {
    color: white;
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 12px;
}

.result-meta {
    color: #aab5cf;
    font-size: 13px;
    margin-bottom: 12px;
}

.result-description {
    color: #cbd5e1;
    font-size: 14px;
    line-height: 1.8;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.tag {
    display: inline-block;
    background: #252c4a;
    color: #c4b5fd;
    padding: 6px 11px;
    border-radius: 8px;
    margin: 4px;
    font-size: 11px;
}

/* METRICS */

.metric-box {
    background: #171f36;
    border: 1px solid #293653;
    padding: 18px;
    border-radius: 15px;
    text-align: center;
}

.metric-number {
    font-size: 27px;
    font-weight: 800;
    color: #a78bfa;
}

.metric-label {
    color: #aab5cf;
    font-size: 12px;
}

/* INPUTS */

.stTextInput input {
    background: #171f36 !important;
    color: white !important;
    border: 1px solid #394566 !important;
    border-radius: 12px !important;
}

.stSelectbox div[data-baseweb="select"] {
    background: #171f36;
    border-radius: 10px;
}

/* BUTTONS */

.stButton button,
.stFormSubmitButton button,
.stLinkButton a {
    background: linear-gradient(90deg, #7c3aed, #4f46e5);
    color: white !important;
    border: none;
    border-radius: 11px;
    padding: 10px 25px;
    font-weight: 700;
}

.stButton button:hover,
.stFormSubmitButton button:hover,
.stLinkButton a:hover {
    border: 1px solid #a78bfa;
    box-shadow: 0 5px 20px rgba(124,58,237,0.3);
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: #0c1327;
    border-right: 1px solid #293653;
}

/* FORM */

div[data-testid="stForm"] {
    background: rgba(23,31,54,0.55);
    border: 1px solid #293653;
    border-radius: 18px;
    padding: 22px;
}

/* FOOTER */

footer {
    visibility: hidden;
}

</style>
""")


# =====================================================
# LOAD SEARCH ENGINE
# =====================================================

@st.cache_resource
def load_search_engine():
    return OpportunitySearch()


try:
    with st.spinner("Initializing OpportunityHub AI Engine..."):
        engine = load_search_engine()

except Exception as e:
    st.error("Unable to load OpportunityHub Search Engine.")
    st.exception(e)
    st.stop()


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def safe_text(value, default="Not specified"):
    if value is None:
        return default

    value = str(value).strip()

    return value if value else default


def apply_filters(doc, country, opportunity_type, remote_only):

    if country and country.casefold() not in str(
        doc.get("country", "")
    ).casefold():
        return False

    if opportunity_type and str(
        doc.get("type", "")
    ).casefold() != opportunity_type.casefold():
        return False

    if remote_only and not is_remote(doc):
        return False

    return True


# =====================================================
# KEYWORD SEARCH
# =====================================================

def keyword_search(
    query,
    top_k,
    country,
    opportunity_type,
    remote_only
):

    intent = detect_intent(query, engine.vocabulary)

    translated = translate_query(query)

    translated_intent = detect_intent(
        translated,
        engine.vocabulary
    )

    terms = list(dict.fromkeys(
        intent["content_tokens"]
        + translated_intent["content_tokens"]
    ))

    if not terms:
        return []

    query_vector = build_query_vector(
        terms,
        engine.vocabulary,
        engine.idf
    )

    if query_vector.nnz == 0:
        return []

    scores = cosine_scores(
        query_vector,
        engine.tfidf_matrix
    )

    ranked_indices = np.argsort(-scores)

    results = []

    for index in ranked_indices:

        score = float(scores[index])

        if score <= 0:
            continue

        doc = engine.documents[int(index)]

        if not apply_filters(
            doc,
            country,
            opportunity_type,
            remote_only
        ):
            continue

        results.append({
            "score": score,
            "tfidf_score": score,
            "semantic_rank": None,
            "lexical_rank": len(results) + 1,
            "translated_query": translated,
            "document": doc
        })

        if len(results) >= top_k:
            break

    return results


# =====================================================
# SEMANTIC SEARCH
# =====================================================

def semantic_only_search(
    query,
    top_k,
    country,
    opportunity_type,
    remote_only
):

    semantic_rank, translated = engine.semantic_search(
        query,
        top_k=500
    )

    results = []

    for index, rank in sorted(
        semantic_rank.items(),
        key=lambda item: item[1]
    ):

        index = int(index)

        if index < 0 or index >= len(engine.documents):
            continue

        doc = engine.documents[index]

        if not apply_filters(
            doc,
            country,
            opportunity_type,
            remote_only
        ):
            continue

        results.append({
            "score": 1.0 / (60 + rank),
            "semantic_rank": rank,
            "lexical_rank": None,
            "tfidf_score": 0.0,
            "translated_query": translated,
            "document": doc
        })

        if len(results) >= top_k:
            break

    return results


# =====================================================
# HYBRID SEARCH
# =====================================================

def hybrid_search(
    query,
    top_k,
    country,
    opportunity_type,
    remote_only
):

    return engine.search(
        query=query,
        top_k=top_k,
        remote_only=True if remote_only else None,
        opportunity_type=opportunity_type,
        country=country
    )


# =====================================================
# FILTER OPTIONS
# =====================================================

documents = engine.documents


def get_options(field):

    values = set()

    for doc in documents:

        value = doc.get(field)

        if value:
            values.add(str(value).strip())

    return sorted(values, key=str.casefold)


countries = get_options("country")
types = get_options("type")


# =====================================================
# HERO SECTION
# =====================================================

st.html("""
<div class="hero">

    <div class="badge">
        ✦ AI POWERED OPPORTUNITY DISCOVERY
    </div>

    <h1>OpportunityHub</h1>

    <p>
        Discover opportunities that match your skills,
        ambitions, and career goals.
    </p>

    <p>
        Smarter Search. Better Opportunities.
    </p>

</div>
""")


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## OpportunityHub")

    st.caption("AI Opportunity Discovery Platform")

    st.markdown("---")

    st.markdown("### Search Filters")

    selected_country = st.selectbox(
        "🌍 Country",
        ["All Countries"] + countries
    )

    selected_type = st.selectbox(
        "💼 Opportunity Type",
        ["All Types"] + types
    )

    remote_option = st.selectbox(
        "🏠 Work Mode",
        ["All", "Remote Only"]
    )

    st.markdown("---")

    st.markdown("### About")

    st.caption(
        "OpportunityHub supports Keyword, Semantic "
        "and Hybrid Information Retrieval."
    )

    st.markdown("---")

    st.caption("Multilingual AI Search Engine")


# =====================================================
# SEARCH SECTION
# =====================================================

st.html("""
<div class="section-title">
    Find Your Next Opportunity
</div>
""")

search_modes = {
    "Keyword Search": "TF-IDF based keyword retrieval.",
    "Semantic Search": "Meaning-based multilingual retrieval.",
    "Hybrid Search": "Combines keyword and semantic retrieval using RRF."
}


with st.form("search_form"):

    query = st.text_input(
        "Search",
        placeholder="Try Python Developer, Data Analyst, مطور بايثون..."
    )

    selected_mode = st.selectbox(
        "Search Method",
        list(search_modes.keys()),
        index=2
    )

    st.caption(search_modes[selected_mode])

    search_button = st.form_submit_button(
        "🔍 Search Opportunities",
        use_container_width=True
    )


# =====================================================
# SEARCH EXECUTION
# =====================================================

if search_button:

    if not query.strip():

        st.warning("Please enter a search query.")

        st.session_state.pop("search_results", None)

    else:

        country_filter = (
            None if selected_country == "All Countries"
            else selected_country
        )

        type_filter = (
            None if selected_type == "All Types"
            else selected_type
        )

        remote_filter = remote_option == "Remote Only"

        try:

            with st.spinner(
                f"Running {selected_mode}..."
            ):

                if selected_mode == "Keyword Search":

                    results = keyword_search(
                        query,
                        10,
                        country_filter,
                        type_filter,
                        remote_filter
                    )

                elif selected_mode == "Semantic Search":

                    results = semantic_only_search(
                        query,
                        10,
                        country_filter,
                        type_filter,
                        remote_filter
                    )

                else:

                    results = hybrid_search(
                        query,
                        10,
                        country_filter,
                        type_filter,
                        remote_filter
                    )

            st.session_state["search_results"] = results
            st.session_state["last_query"] = query
            st.session_state["last_mode"] = selected_mode

        except Exception as e:

            st.error("Search failed.")
            st.exception(e)


# =====================================================
# DISPLAY RESULTS
# =====================================================

if "search_results" in st.session_state:

    results = st.session_state["search_results"]

    last_query = st.session_state.get(
        "last_query", ""
    )

    last_mode = st.session_state.get(
        "last_mode", "Hybrid Search"
    )

    st.divider()

    st.html("""
    <div class="section-title">
        Search Results
    </div>
    """)

    st.write(f"Results for: **{last_query}**")

    col1, col2 = st.columns(2)

    with col1:

        st.html(f"""
        <div class="metric-box">
            <div class="metric-number">{len(results)}</div>
            <div class="metric-label">Opportunities Found</div>
        </div>
        """)

    with col2:

        st.html(f"""
        <div class="metric-box">
            <div class="metric-number">AI</div>
            <div class="metric-label">{html.escape(last_mode)}</div>
        </div>
        """)

    st.write("")

    if not results:

        st.info(
            "No matching opportunities found. "
            "Try another query or adjust the filters."
        )

    for index, item in enumerate(results, 1):

        doc = item["document"]

        title = html.escape(
            safe_text(
                doc.get("title"),
                "Untitled Opportunity"
            )
        )

        description = html.escape(
            safe_text(doc.get("description"), "")
        )

        country = html.escape(
            safe_text(doc.get("country"))
        )

        field = html.escape(
            safe_text(doc.get("field"))
        )

        level = html.escape(
            safe_text(doc.get("level"))
        )

        opportunity_type = html.escape(
            safe_text(doc.get("type"))
        )

        remote = html.escape(
            safe_text(doc.get("remote"))
        )

        tags = doc.get("tags", [])

        if isinstance(tags, str):

            tags = [
                tag.strip()
                for tag in tags.split(",")
                if tag.strip()
            ]

        elif not isinstance(tags, (list, tuple)):
            tags = []

        tags_html = "".join(
            f'<span class="tag">{html.escape(str(tag))}</span>'
            for tag in tags[:8]
        )

        score = float(item.get("score", 0) or 0)

        if last_mode == "Keyword Search":
            score_label = "TF-IDF Score"

        elif last_mode == "Semantic Search":
            score_label = "Semantic Reciprocal Rank Score"

        else:
            score_label = "Hybrid RRF Score"

        st.html(f"""
        <div class="result-card">

            <div style="color:#a78bfa;font-size:12px;">
                MATCH #{index}
            </div>

            <div class="result-title">
                {title}
            </div>

            <div class="result-meta">
                🌍 {country}
                &nbsp; | &nbsp;
                💼 {opportunity_type}
                &nbsp; | &nbsp;
                🎯 {level}
            </div>

            <div class="result-meta">
                📂 {field}
                &nbsp; | &nbsp;
                🏠 {remote}
            </div>

            <div class="result-description">
                {description[:550]}
            </div>

            <br>

            {tags_html}

            <br><br>

            <div style="color:#a78bfa;font-size:12px;">
                {score_label}: {score:.5f}
            </div>

        </div>
        """)

        url = str(doc.get("url", "")).strip()

        if url.startswith(("https://", "http://")):

            st.link_button(
                "Apply Now ↗",
                url,
                key=f"apply_{index}"
            )

        translated_query = item.get(
            "translated_query", ""
        )

        if translated_query:

            with st.expander("Search Information"):

                st.write("Search Method:", last_mode)

                st.write(
                    "Translated Query:",
                    translated_query
                )

        st.write("")


# =====================================================
# FOOTER
# =====================================================

st.html("""
<div style="
    text-align:center;
    color:#77839e;
    padding:25px;
    border-top:1px solid #293653;
    margin-top:40px;
">

    <h4 style="color:#a78bfa;">
        OpportunityHub 
    </h4>

    <p>Smarter Search. Better Opportunities.</p>

    <p style="font-size:12px;">
        AI-Powered Information Retrieval System
    </p>

</div>
""")