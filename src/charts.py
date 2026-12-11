"""
All charts share one look: thin marks, rounded bar ends, quiet grid, readable labels.
Colors follow a colorblind-safe categorical order; a single series uses the brand green.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

INK = "#17211D"
MUTED = "#5B6B63"
GRID = "#E3EAE5"
BRAND = "#0F5C4C"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GOOD, CRITICAL = "#0ca30c", "#d03b3b"
FONT = "Instrument Sans, system-ui, sans-serif"


def style(fig, height=320, legend=False):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=MUTED, size=13),
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(family=FONT, color=INK, size=13)),
        showlegend=legend,
        legend=dict(orientation="h", y=1.08, x=0, title=None, font=dict(color=INK)),
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickcolor=GRID, title=None)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="rgba(0,0,0,0)", title=None)
    return fig


def revenue_trend(df: pd.DataFrame):
    fig = go.Figure(
        go.Scatter(
            x=df["month"], y=df["revenue"], mode="lines+markers",
            line=dict(color=BRAND, width=2.5), marker=dict(size=8, color=BRAND, line=dict(color="white", width=2)),
            fill="tozeroy", fillcolor="rgba(15,92,76,0.08)",
            hovertemplate="%{x|%b %Y}<br><b>₹%{y:,.0f}</b><extra></extra>",
        )
    )
    fig.update_xaxes(tickformat="%b '%y", dtick="M1")
    fig.update_yaxes(tickprefix="₹", tickformat="~s")
    return style(fig, 300)


def ranked_bars(df: pd.DataFrame, label: str, value: str = "revenue", height=None):
    data = df.sort_values(value)
    fig = go.Figure(
        go.Bar(
            x=data[value], y=data[label], orientation="h",
            marker=dict(color=BRAND, cornerradius=4),
            text=[f"₹{v / 1e5:.1f}L" for v in data[value]], textposition="outside",
            textfont=dict(color=INK, size=12), cliponaxis=False,
            hovertemplate="%{y}<br><b>₹%{x:,.0f}</b><extra></extra>",
        )
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=INK))
    return style(fig, height or 60 + 38 * len(data))


def rating_distribution(ratings: pd.Series):
    counts = ratings.value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    colors = [CRITICAL, CRITICAL, "#9AA79F", GOOD, GOOD]
    fig = go.Figure(
        go.Bar(
            x=[f"{i}★" for i in counts.index], y=counts.values,
            marker=dict(color=colors, cornerradius=4),
            text=counts.values, textposition="outside", textfont=dict(color=INK), cliponaxis=False,
            hovertemplate="%{x}: <b>%{y} reviews</b><extra></extra>",
        )
    )
    fig.update_yaxes(visible=False)
    return style(fig, 260)


def auto_chart(df: pd.DataFrame):
    """Chart for an AI query result: line for months, ranked bars for categories."""
    if df is None or df.empty or len(df) < 2 or len(df.columns) < 2:
        return None
    numeric = df.select_dtypes("number").columns.tolist()
    text = [c for c in df.columns if c not in numeric]
    if not numeric or not text:
        return None
    x, y = text[0], numeric[0]
    looks_like_time = df[x].astype(str).str.match(r"^\d{4}-\d{2}").all()
    color = text[1] if len(text) > 1 and df[text[1]].nunique() <= 8 else None

    if looks_like_time:
        fig = px.line(df, x=x, y=y, color=color, markers=True, color_discrete_sequence=SERIES if color else [BRAND])
        fig.update_traces(line=dict(width=2.5), marker=dict(size=8, line=dict(color="white", width=2)))
        return style(fig, 320, legend=bool(color))
    if color:
        fig = px.bar(df.head(40), x=x, y=y, color=color, barmode="group", color_discrete_sequence=SERIES)
        fig.update_traces(marker_cornerradius=4)
        return style(fig, 320, legend=True)
    return _plain_bars(df.head(15), x, y)


def _fmt(v, money):
    if money:
        return f"₹{v / 1e5:.1f}L" if v >= 1e5 else f"₹{v:,.0f}"
    return f"{v:,.1f}" if float(v) % 1 else f"{v:,.0f}"


def _plain_bars(df, x, y):
    data = df.sort_values(y)
    money = any(w in y.lower() for w in ("revenue", "sales", "value", "aov", "price", "cost", "margin_rs"))
    fig = go.Figure(
        go.Bar(
            x=data[y], y=data[x].astype(str), orientation="h", marker=dict(color=BRAND, cornerradius=4),
            text=[_fmt(v, money) for v in data[y]],
            textposition="outside", textfont=dict(color=INK), cliponaxis=False,
            hovertemplate="%{y}<br><b>%{x:,}</b><extra></extra>",
        )
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(tickfont=dict(color=INK))
    return style(fig, 60 + 38 * len(data))


def theme_chart(themes: pd.DataFrame):
    if themes is None or themes.empty:
        return None
    data = themes.sort_values("reviews")
    colors = [GOOD if s == "positive" else CRITICAL for s in data["sentiment"]]
    fig = go.Figure(
        go.Bar(
            x=data["reviews"], y=data["theme"], orientation="h", marker=dict(color=colors, cornerradius=4),
            text=[f"{r} · {s}%" for r, s in zip(data["reviews"], data["share_%"])], textposition="outside",
            textfont=dict(color=INK), cliponaxis=False,
            customdata=data[["avg_rating", "sentiment"]],
            hovertemplate="%{y}<br><b>%{x} reviews</b> (%{customdata[1]})<br>avg rating %{customdata[0]}<extra></extra>",
        )
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(tickfont=dict(color=INK))
    return style(fig, 60 + 44 * len(data))
