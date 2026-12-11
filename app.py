"""
Brand Pulse: ask questions about sales data and customer reviews.
Run:  streamlit run app.py

Pages (left sidebar):
  1. Ask        - chat with the AI agent (picks SQL, reviews or both, and shows its evidence)
  2. Overview   - sales dashboard with filters (exact numbers, no AI)
  3. Reviews    - ratings, AI-extracted complaint/praise themes, latest negative reviews
  4. Data       - browse and download the raw tables
"""

import html
import re
import time
from datetime import timedelta

import pandas as pd
import streamlit as st

from src import charts, config, metrics, sql_tool
from src.agent import CATEGORIES, REGIONS, ask
from src.llm import chat_model_candidates, get_embeddings, get_llm
from src.review_rag import extract_themes, load_index, load_reviews

st.set_page_config(page_title="Brand Pulse", page_icon=":material/monitoring:", layout="wide")

# ---------------------------------------------------------------------------
# Look and feel
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Instrument+Sans:wght@400;500;600&display=swap');

/* set the font once at the top; icons keep their own icon font */
html, body, .stApp { font-family: 'Instrument Sans', system-ui, sans-serif; }
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button p, .stApp td, .stApp th {
  font-family: 'Instrument Sans', system-ui, sans-serif;
}
h1, h2, h3, .bp-title { font-family: 'Bricolage Grotesque', 'Instrument Sans', sans-serif !important; letter-spacing: -0.01em; }
.block-container { padding-top: 4.5rem; max-width: 1200px; }

/* page header */
.bp-title { font-size: 2.1rem; font-weight: 700; color: #17211D; margin: 0; line-height: 1.15; }
.bp-sub { color: #5B6B63; font-size: 1rem; margin: .35rem 0 1.4rem; max-width: 70ch; }

/* sidebar brand */
.bp-brand { display:flex; align-items:center; gap:.6rem; margin:.2rem 0 1rem; }
.bp-mark { width:34px; height:34px; border-radius:10px; background:#0F5C4C; display:grid; place-items:center; }
.bp-mark span { width:12px; height:12px; border-radius:50% 50% 50% 0; background:#DDF0E6; transform:rotate(-45deg); }
.bp-name { font-family:'Bricolage Grotesque', sans-serif; font-weight:700; font-size:1.25rem; color:#17211D; }
.bp-note { font-size:.82rem; color:#5B6B63; line-height:1.45; }

/* KPI tiles */
[data-testid="stMetric"] { background:#FFFFFF; border:1px solid #DDE5DF; border-radius:14px; padding:14px 16px; }
[data-testid="stMetricLabel"] p { color:#5B6B63; font-size:.85rem; }
[data-testid="stMetricValue"] { font-family:'Bricolage Grotesque', sans-serif; font-size:1.65rem; color:#17211D; }

/* panels */
[data-testid="stVerticalBlockBorderWrapper"] { background:#FFFFFF; border-radius:16px; }
.bp-panel-title { font-weight:600; color:#17211D; margin:0 0 .15rem; font-size:1rem; }
.bp-panel-sub { color:#5B6B63; font-size:.85rem; margin:0 0 .4rem; }

/* evidence trail: what the AI did and what was checked */
.bp-trail { display:flex; flex-wrap:wrap; gap:6px; margin:.15rem 0 .75rem; }
.bp-chip { display:inline-flex; align-items:center; gap:5px; font-size:.78rem; font-weight:500; padding:3px 10px;
           border-radius:999px; border:1px solid #DDE5DF; background:#F6F9F7; color:#33443C; }
.bp-chip.ok { background:#E5F4EA; border-color:#BFE3CB; color:#0D5A2A; }
.bp-chip.warn { background:#FDF3DF; border-color:#F2D9A2; color:#7A4E00; }
.bp-chip.bad { background:#FBE6E6; border-color:#F0C2C2; color:#8F1F1F; }
.bp-cite { font-size:.72rem; font-weight:600; padding:1px 6px; border-radius:6px; background:#E7EEE9; color:#0F5C4C;
           white-space:nowrap; }

/* theme cards */
.bp-theme { border:1px solid #DDE5DF; border-left:4px solid var(--c); border-radius:12px; padding:12px 14px; background:#fff; margin-bottom:10px; }
.bp-theme h4 { margin:0 0 4px; font-size:.98rem; font-family:'Instrument Sans', sans-serif !important; color:#17211D; }
.bp-theme p { margin:0; font-size:.86rem; color:#5B6B63; }
.bp-theme b { color:#17211D; font-weight:600; }

[data-testid="stChatMessage"] { background:transparent; }
@media (prefers-reduced-motion: reduce) { * { animation:none !important; transition:none !important; } }
</style>
""",
    unsafe_allow_html=True,
)


def page_header(title: str, subtitle: str):
    st.markdown(f'<div class="bp-title">{title}</div><div class="bp-sub">{subtitle}</div>', unsafe_allow_html=True)


def panel_title(title: str, subtitle: str = ""):
    sub = f'<p class="bp-panel-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(f'<p class="bp-panel-title">{title}</p>{sub}', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Shared resources (created once, then cached)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Connecting to Gemini...")
def _ai(fast: bool):
    return get_llm(fast=fast), load_index(get_embeddings())


def get_ai():
    return _ai(st.session_state.get("fast_mode", True))


@st.cache_data
def facts():
    return metrics.load_facts()


@st.cache_data
def reviews_df():
    df = load_reviews()
    df["review_date"] = pd.to_datetime(df["review_date"])
    return df


# ---------------------------------------------------------------------------
# Page 1: Ask
# ---------------------------------------------------------------------------
SUGGESTIONS = [
    "Which 5 products made the most revenue?",
    "Show monthly sunscreen revenue",
    "Which channel has the highest average order value?",
    "What are customers complaining about in sunscreen reviews from the South?",
    "Why are people unhappy with the niacinamide serum?",
    "Onion hair oil sales dropped in July in Delhi. Why?",
]

ROUTE_LABEL = {"sql": "Sales data", "reviews": "Customer reviews", "both": "Sales data + reviews"}


def cite(text: str) -> str:
    """Turns [R0123] into a small tag so citations are easy to spot."""
    return re.sub(r"\[(R\d{4})\]", r'<span class="bp-cite">\1</span>', text)


def evidence_trail(res: dict) -> str:
    chips = [f'<span class="bp-chip">Source: {ROUTE_LABEL[res["route"]["route"]]}</span>']
    f = [v for v in (res["route"].get("category"), res["route"].get("region")) if v]
    if f:
        chips.append(f'<span class="bp-chip">Filtered to {html.escape(" · ".join(f))}</span>')
    s = res.get("sql")
    if s:
        fixes = len(s["attempts"]) - 1
        if not s["ok"]:
            chips.append('<span class="bp-chip bad">✕ SQL could not run</span>')
        elif fixes:
            chips.append(f'<span class="bp-chip warn">↻ SQL fixed itself after {fixes} error{"s" if fixes > 1 else ""}</span>')
        else:
            chips.append(f'<span class="bp-chip ok">✓ SQL ran · {len(s["df"])} rows</span>')
        g = s.get("grounding") or {}
        if g.get("score") is not None:
            if g["ungrounded"]:
                chips.append(f'<span class="bp-chip warn">! {len(g["ungrounded"])} figure(s) not found in the data</span>')
            else:
                chips.append('<span class="bp-chip ok">✓ Every figure matches the data</span>')
    r = res.get("reviews")
    if r and r.get("check"):
        if r["check"]["passed"]:
            chips.append(f'<span class="bp-chip ok">✓ {len(r["check"]["cited"])} citations verified</span>')
        else:
            chips.append('<span class="bp-chip bad">✕ Citation check failed · showing raw reviews</span>')
    if res.get("cached"):
        chips.append('<span class="bp-chip">↻ answered from cache</span>')
    elif res.get("seconds"):
        chips.append(f'<span class="bp-chip">{res["seconds"]:.1f}s{" · fast mode" if res.get("fast") else ""}</span>')
    return '<div class="bp-trail">' + "".join(chips) + "</div>"


def render_answer(res: dict):
    st.markdown(evidence_trail(res), unsafe_allow_html=True)
    st.markdown(cite(res["answer"]), unsafe_allow_html=True)

    tabs, s, r = [], res.get("sql"), res.get("reviews")
    fig = charts.auto_chart(s["df"]) if s and s["ok"] else None
    if fig:
        tabs.append("Chart")
    if s:
        tabs.append("Data & SQL")
    if r and r.get("docs"):
        tabs.append(f"Source reviews ({len(r['docs'])})")
    if not tabs:
        return
    for name, tab in zip(tabs, st.tabs(tabs)):
        with tab:
            if name == "Chart":
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=f"c{id(res)}")
            elif name == "Data & SQL":
                if not s["df"].empty:
                    st.dataframe(s["df"], width="stretch", hide_index=True)
                st.code(s["sql"], language="sql")
                for a in s["attempts"][:-1] if s["ok"] else s["attempts"]:
                    st.caption(f"Rejected attempt: {a['error']}")
            else:
                cited = set(r["check"]["cited"]) if r.get("check") else set()
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Cited": "✓" if d.metadata["review_id"] in cited else "",
                                "ID": d.metadata["review_id"],
                                "Rating": "★" * d.metadata["rating"],
                                "Product": d.metadata["product_name"],
                                "City": d.metadata["city"],
                                "Channel": d.metadata["channel"],
                                "Review": d.page_content.split(": ", 1)[-1],
                            }
                            for d in r["docs"]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                    column_config={"Review": st.column_config.TextColumn(width="large")},
                )


def queue_suggestion():
    st.session_state.pending = st.session_state.suggestion
    st.session_state.suggestion = None


def page_ask():
    page_header(
        "Ask about your brand",
        "Ask in plain English. The assistant decides whether to query sales data, read customer reviews, "
        "or both, and shows exactly what it checked.",
    )
    try:
        llm, index = get_ai()
    except Exception as e:
        st.error(f"Couldn't connect to Gemini: {e}")
        st.info("Check that the .env file has your GOOGLE_API_KEY and that you ran `python build_index.py`.")
        return

    st.session_state.setdefault("history", [])
    if not st.session_state.history:
        st.pills("Try one of these", SUGGESTIONS, key="suggestion", on_change=queue_suggestion)

    for res in st.session_state.history:
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(res["question"])
        with st.chat_message("assistant", avatar=":material/insights:"):
            render_answer(res)

    typed = st.chat_input("Ask about sales, products, regions or what customers say...")
    question = typed or st.session_state.pop("pending", None)
    if not question:
        return

    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)
    with st.chat_message("assistant", avatar=":material/insights:"):
        with st.status("Working on it...", expanded=True) as status:
            start = time.time()
            try:
                res = ask(question, llm, index, on_step=lambda t: status.update(label=t + "..."))
            except Exception as e:
                from src.llm import log

                log(f"ask failed: {type(e).__name__}: {str(e)[:800]}")
                status.update(label="Something went wrong", state="error")
                msg = str(e)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    st.warning("Gemini's free tier allows only a few requests per minute. Wait about a minute, then ask again.")
                elif any(code in msg for code in ("503", "504", "UNAVAILABLE", "DEADLINE")):
                    st.warning("Google's Gemini servers are overloaded right now (not a problem with the app). Try again in a minute.")
                else:
                    st.error(f"{type(e).__name__}: {msg[:600]}")
                return
            res["seconds"] = time.time() - start
            res["fast"] = st.session_state.get("fast_mode", True)
            status.update(label=f"Answered from {ROUTE_LABEL[res['route']['route']].lower()}", state="complete", expanded=False)
        render_answer(res)
    st.session_state.history.append(res)


# ---------------------------------------------------------------------------
# Page 2: Overview dashboard
# ---------------------------------------------------------------------------
def page_overview():
    page_header("Sales overview", "Exact numbers straight from the sales database. Filter by period, channel and region.")
    df = facts()
    last_day = df["order_date"].max().normalize()

    f1, f2 = st.columns([1, 1.4])
    period = f1.segmented_control("Period", ["3 months", "6 months", "12 months"], default="3 months")
    regions = f2.pills("Region", REGIONS, selection_mode="multi")
    channels = st.pills("Channel", sorted(df["channel"].unique()), selection_mode="multi")
    months = int((period or "12 months").split()[0])
    start = (last_day - pd.DateOffset(months=months)) + timedelta(days=1)

    scoped = metrics.filter_facts(df, df["order_date"].min(), last_day, channels, regions)
    current = metrics.filter_facts(df, start, last_day, channels, regions)
    k = metrics.kpis(current)
    prev = metrics.compare_periods(scoped, start, last_day)

    def delta(key, pct=False):
        if not prev or not prev[key]:
            return None
        if pct:
            return f"{k[key] - prev[key]:+.1f} pts"
        return f"{100 * (k[key] - prev[key]) / prev[key]:+.1f}%"

    st.caption(f"{start:%d %b %Y} to {last_day:%d %b %Y}" + (" · compared with the previous period" if prev else ""))
    c = st.columns(3) + st.columns(3)
    c[0].metric("Revenue", metrics.inr(k["revenue"]), delta("revenue"))
    c[1].metric("Orders", f"{k['orders']:,}", delta("orders"))
    c[2].metric("Avg order value", f"₹{k['aov']:,.0f}", delta("aov"))
    c[3].metric("Repeat customers", f"{k['repeat_rate']:.1f}%", delta("repeat_rate", True))
    c[4].metric("Return rate", f"{k['return_rate']:.1f}%", delta("return_rate", True), delta_color="inverse")
    c[5].metric("Gross margin", f"{k['gross_margin']:.1f}%", delta("gross_margin", True))

    with st.container(border=True):
        panel_title("Revenue by month", "Delivered orders, all 12 months, with your channel and region filters")
        st.plotly_chart(charts.revenue_trend(metrics.by(scoped, "month")), width="stretch", config={"displayModeBar": False})

    left, right = st.columns(2)
    with left, st.container(border=True):
        panel_title("Revenue by channel")
        st.plotly_chart(charts.ranked_bars(metrics.by(current, "channel"), "channel"), width="stretch", config={"displayModeBar": False})
    with right, st.container(border=True):
        panel_title("Revenue by category")
        st.plotly_chart(charts.ranked_bars(metrics.by(current, "category"), "category"), width="stretch", config={"displayModeBar": False})

    left, right = st.columns([1.6, 1])
    with left, st.container(border=True):
        panel_title("Top products", "Revenue in the selected period, with the monthly trend")
        top = metrics.top_products(current)
        st.dataframe(
            top,
            width="stretch",
            hide_index=True,
            column_config={
                "product_name": st.column_config.TextColumn("Product", width="medium"),
                "category": "Category",
                "revenue": st.column_config.NumberColumn("Revenue", format="₹%,.0f"),
                "units": st.column_config.NumberColumn("Units", format="%,d"),
                "trend": st.column_config.LineChartColumn("Monthly trend", color="#0F5C4C"),
            },
        )
    with right, st.container(border=True):
        low = metrics.low_stock()
        panel_title("Stock alerts", f"{len(low)} product–warehouse pairs below reorder level")
        st.dataframe(
            low,
            width="stretch",
            hide_index=True,
            column_config={
                "product": st.column_config.TextColumn("Product", width="medium"),
                "warehouse": "Warehouse",
                "stock": st.column_config.ProgressColumn("Stock vs reorder", format="%d units", min_value=0, max_value=int(low["reorder_at"].max()) if len(low) else 1),
                "reorder_at": None,
            },
        )


# ---------------------------------------------------------------------------
# Page 3: Reviews
# ---------------------------------------------------------------------------
def page_reviews():
    page_header("What customers are saying", "Ratings and themes from customer reviews across every channel.")
    df = reviews_df()

    f1, f2 = st.columns([2.2, 1.4])
    category = f1.pills("Category", CATEGORIES, default="Sunscreen")
    region = f2.pills("Region", REGIONS)
    sub = df[df["category"] == category] if category else df
    if region:
        sub = sub[sub["region"] == region]
    if sub.empty:
        st.info("No reviews match these filters. Clear a filter to see more.")
        return

    c = st.columns(4)
    c[0].metric("Reviews", f"{len(sub):,}")
    c[1].metric("Average rating", f"{sub['rating'].mean():.2f} ★", f"{sub['rating'].mean() - df['rating'].mean():+.2f} vs all products")
    c[2].metric("Negative (1–3★)", f"{100 * (sub['rating'] <= 3).mean():.0f}%")
    c[3].metric("Top channel", sub["channel"].mode().iat[0])

    left, right = st.columns([1, 1.3])
    with left, st.container(border=True):
        panel_title("Rating distribution")
        st.plotly_chart(charts.rating_distribution(sub["rating"]), width="stretch", config={"displayModeBar": False})
    with right, st.container(border=True):
        panel_title("Themes in these reviews", "AI groups the reviews; counts are calculated from the real review IDs")
        key = f"themes::{category}::{region}"
        if st.button("Find themes with AI", type="primary", icon=":material/auto_awesome:", disabled=not category):
            try:
                llm, _ = get_ai()
                with st.spinner("Reading every review in this group..."):
                    st.session_state[key] = extract_themes(llm, category, region)
            except Exception as e:
                msg = str(e)
                st.warning("Gemini's free tier is busy. Wait a minute and try again." if "429" in msg else msg[:400])
        themes = st.session_state.get(key)
        if themes is not None and not themes.empty:
            st.plotly_chart(charts.theme_chart(themes), width="stretch", config={"displayModeBar": False})
        elif not category:
            st.caption("Pick a category to find themes.")
        else:
            st.caption("Click the button to group these reviews into complaints and praise.")

    themes = st.session_state.get(f"themes::{category}::{region}")
    if themes is not None and not themes.empty:
        st.markdown("#### What to do about it")
        cols = st.columns(2)
        for i, t in enumerate(themes.to_dict("records")):
            negative = t["sentiment"] == "negative"
            color = "#d03b3b" if negative else "#0ca30c"
            label = "Complaint" if negative else "Praise"
            cols[i % 2].markdown(
                f'<div class="bp-theme" style="--c:{color}"><h4>{html.escape(str(t["theme"]))}</h4>'
                f"<p>{label} · <b>{t['reviews']} reviews</b> ({t['share_%']}%) · avg {t['avg_rating']}★</p>"
                f"<p style='margin-top:6px'>Next step: {html.escape(str(t['suggested_action']))}</p></div>",
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        panel_title("Latest critical reviews", "1–3 star reviews, newest first")
        neg = sub[sub["rating"] <= 3].sort_values("review_date", ascending=False).head(25)
        st.dataframe(
            neg[["review_date", "rating", "product_name", "city", "channel", "review_text"]],
            width="stretch",
            hide_index=True,
            column_config={
                "review_date": st.column_config.DateColumn("Date", format="D MMM YYYY"),
                "rating": st.column_config.NumberColumn("★", format="%d"),
                "product_name": "Product",
                "city": "City",
                "channel": "Channel",
                "review_text": st.column_config.TextColumn("Review", width="large"),
            },
        )


# ---------------------------------------------------------------------------
# Page 4: Data
# ---------------------------------------------------------------------------
def page_data():
    page_header("Data", "The sample data behind the assistant: a beauty & personal care store, Oct 2025 to Sep 2026.")
    table = st.segmented_control("Table", ["orders", "order_items", "products", "customers", "inventory", "reviews"], default="orders")
    table = table or "orders"
    data = reviews_df() if table == "reviews" else sql_tool.run_sql(f"SELECT * FROM {table}")
    st.caption(f"{len(data):,} rows · {len(data.columns)} columns")
    st.dataframe(data.head(1000), width="stretch", hide_index=True)
    st.download_button(f"Download {table}.csv", data.to_csv(index=False), f"{table}.csv", "text/csv", icon=":material/download:")


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
PAGES = [
    st.Page(page_ask, title="Ask", icon=":material/forum:", url_path="ask", default=True),
    st.Page(page_overview, title="Overview", icon=":material/monitoring:", url_path="overview"),
    st.Page(page_reviews, title="Reviews", icon=":material/reviews:", url_path="reviews"),
    st.Page(page_data, title="Data", icon=":material/table_view:", url_path="data"),
]
nav = st.navigation(PAGES, position="hidden")

with st.sidebar:
    st.markdown(
        '<div class="bp-brand"><div class="bp-mark"><span></span></div><div class="bp-name">Brand Pulse</div></div>',
        unsafe_allow_html=True,
    )
    for page in PAGES:
        st.page_link(page)
    st.divider()
    st.session_state.setdefault("fast_mode", True)
    st.toggle(
        "Fast mode",
        key="fast_mode",
        help="Uses Gemini's lighter model first. Answers come back faster; complex questions may be less precise.",
    )
    try:
        found = chat_model_candidates() if config.GOOGLE_API_KEY else ("no API key",)
        model = found[0] + (f" (backups: {', '.join(found[1:])})" if len(found) > 1 else "")
    except Exception:
        model = config.CHAT_MODEL
    st.markdown(
        f'<p class="bp-note">Answers come from SQL on the sales database and from search over 900 customer reviews. '
        f"Every answer shows its sources and checks.<br><br>Model: {html.escape(model)}<br>"
        "Data: synthetic sample, 15 products, ~10k orders.</p>",
        unsafe_allow_html=True,
    )
    if st.session_state.get("history"):
        if st.button("Clear conversation", icon=":material/delete_sweep:"):
            st.session_state.history = []
            st.rerun()

nav.run()
