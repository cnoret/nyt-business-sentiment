"""NYT Business Sentiment dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from data_source import load_dashboard

import streamlit as st

LABELS = ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"]
MIN_WEEKLY_ARTICLES = 20  # below this, a weekly share says more about the gap than the news

# As in a ledger: red ink for negative, black ink for positive.
INK = {
    "light": dict(positive="#171717", negative="#c4202e", band="rgba(23,23,23,0.12)"),
    "dark": dict(positive="#ededed", negative="#f0616b", band="rgba(237,237,237,0.18)"),
}

st.set_page_config(page_title="NYT Business Sentiment", layout="wide")

TEXT_WIDTH = 720  # pixels, keeps paragraphs under about 80 characters a line
PAGE_STYLE = """<style>
[data-testid="stMainBlockContainer"] { max-width: 1184px; padding-top: 4rem; }
</style>"""


@st.cache_data(show_spinner="Loading data…")
def get_data():
    return load_dashboard()


def _ink() -> dict:
    return INK["dark" if st.context.theme.type == "dark" else "light"]


def _long_date(day) -> str:
    return f"{day:%B} {day.day}, {day.year}"


def _layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
        hovermode="x unified",
        showlegend=False,
    )
    fig.update_yaxes(
        gridcolor="rgba(128,128,128,0.15)", zeroline=True, zerolinecolor="rgba(128,128,128,0.6)"
    )
    fig.update_xaxes(showgrid=False)
    return fig


def _weekly_shares(daily: pd.DataFrame) -> pd.DataFrame:
    """Share of positive and negative articles per week, indexed by its Monday."""
    frame = daily.set_index("date")
    counts = frame[["share_positive", "share_negative"]].mul(frame["n_articles"], axis=0)
    weekly = (
        counts.assign(n=frame["n_articles"]).resample("W-MON", closed="left", label="left").sum()
    )
    weekly = weekly.loc[weekly["n"] >= MIN_WEEKLY_ARTICLES]
    return weekly[["share_positive", "share_negative"]].div(weekly["n"], axis=0)


def share_chart(daily: pd.DataFrame) -> go.Figure:
    weekly = _weekly_shares(daily)
    ink = _ink()
    fig = go.Figure()
    for name, sign in (("positive", 1), ("negative", -1)):
        share = weekly[f"share_{name}"]
        fig.add_trace(
            go.Bar(
                x=weekly.index,
                y=sign * share,
                name=name.capitalize(),
                marker_color=ink[name],
                customdata=share,
                hovertemplate="%{customdata:.0%}",
            )
        )
        fig.add_annotation(
            text=name.capitalize(),
            font=dict(color=ink[name], size=14),
            showarrow=False,
            xref="paper",
            x=0,
            xanchor="left",
            yref="paper",
            y=1 if sign > 0 else 0,
        )
    fig.update_layout(barmode="relative", bargap=0.2)
    fig.update_xaxes(hoverformat="Week of %b %-d, %Y")
    # Both directions are shares, so neither side of the axis carries a minus sign.
    limit = max(weekly.max().max(), 0.1) if len(weekly) else 0.1
    step = 0.1 if limit <= 0.5 else 0.25
    ticks = [i * step for i in range(-int(limit / step) - 1, int(limit / step) + 2)]
    room = 0.04  # keeps the "Positive" and "Negative" labels clear of the bars
    top, bottom = (weekly.max() if len(weekly) else pd.Series([limit, limit])).tolist()
    fig.update_yaxes(
        tickvals=ticks,
        ticktext=[f"{abs(t):.0%}" for t in ticks],
        range=[-bottom - room, top + room],
    )
    return _layout(fig, 360)


def index_chart(daily: pd.DataFrame, forecast: pd.DataFrame) -> go.Figure:
    # Reindex on calendar days so that gaps in the data break the line
    # instead of being bridged by a straight segment.
    calendar = daily.set_index("date")["sentiment_index"].asfreq("D")
    smooth = calendar.rolling(7, min_periods=3).mean()
    future = forecast.loc[forecast["is_forecast"]]
    ink = _ink()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["sentiment_index"],
            mode="markers",
            name="Day",
            marker=dict(size=5, color=ink["positive"], opacity=0.2),
            hovertemplate="%{y:+.2f}",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=smooth.index,
            y=smooth.values,
            mode="lines",
            name="7-day average",
            line=dict(width=2, color=ink["positive"]),
            hovertemplate="%{y:+.2f}",
        )
    )
    if len(future):
        fig.add_trace(
            go.Scatter(
                x=pd.concat([future["ds"], future["ds"][::-1]]),
                y=pd.concat([future["yhat_upper"], future["yhat_lower"][::-1]]),
                fill="toself",
                fillcolor=ink["band"],
                line=dict(width=0),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=future["ds"],
                y=future["yhat"],
                mode="lines",
                name="Forecast",
                line=dict(width=2, color=ink["positive"], dash="dot"),
                hovertemplate="%{y:+.2f}",
            )
        )
        fig.add_annotation(
            text="Forecast",
            font=dict(color=ink["positive"], size=14),
            showarrow=False,
            x=future["ds"].iloc[-1],
            xanchor="right",
            y=future["yhat_upper"].max(),
            yanchor="bottom",
        )
    fig.update_yaxes(tickformat="+.1f", labelalias={"+0.0": "0"})
    return _layout(fig, 260)


def intro(articles: pd.DataFrame) -> str:
    """Opening paragraph; every figure comes from the loaded articles."""
    negative = int(articles["label"].isin(LABELS[:2]).sum())
    positive = int(articles["label"].isin(LABELS[3:]).sum())
    first, last = articles["pub_date"].min(), articles["pub_date"].max()
    return (
        f"This page covers {len(articles):,} New York Times business articles published "
        f"between {_long_date(first)} and {_long_date(last)}. A language model rated "
        f"**{negative:,} of them negative** and **{positive:,} positive**. "
        f"The other {len(articles) - negative - positive:,} came out neutral."
    )


def forecast_text(daily: pd.DataFrame, forecast: pd.DataFrame) -> str:
    text = (
        "Each article scores from −1 (very negative) to +1 (very positive). Dots are the "
        "average for one day, the line is the average over 7 days."
    )
    future = forecast.loc[forecast["is_forecast"]]
    if len(future):
        text += (
            f" Prophet puts the {len(future)} days after the data ends at "
            f"{future['yhat'].mean():+.2f} on average, against "
            f"{daily['sentiment_index'].mean():+.2f} for the days observed. The shaded band "
            "is its 80% interval."
        )
    return text.replace("-0.", "−0.")


def headlines(articles: pd.DataFrame) -> None:
    first, last = articles["pub_date"].min().date(), articles["pub_date"].max().date()
    left, mid, right = st.columns([3, 3, 4])
    query = left.text_input("Word in headline", placeholder="tariffs")
    labels = mid.multiselect("Rating", LABELS, placeholder="Any")
    dates = right.date_input("Published", (first, last), min_value=first, max_value=last)

    view = articles
    if query:
        view = view.loc[view["headline"].fillna("").str.contains(query, case=False, regex=False)]
    if labels:
        view = view.loc[view["label"].isin(labels)]
    # The picker returns a single date until the end of the range is chosen.
    if len(dates) == 2:
        view = view.loc[view["pub_date"].dt.date.between(*dates)]

    if view.empty:
        st.write("No headline matches. Try another word or a wider date range.")
        return
    st.caption(f"{len(view):,} {'article' if len(view) == 1 else 'articles'}")
    view = view.assign(confidence=view["confidence"].round(2))
    st.dataframe(
        view.sort_values("pub_date", ascending=False)[
            ["pub_date", "headline", "label", "confidence", "web_url"]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "pub_date": st.column_config.DatetimeColumn(
                "Published", format="MMM D, YYYY", width=105
            ),
            "headline": st.column_config.TextColumn("Headline", width=640),
            "label": st.column_config.TextColumn("Rating", width=120),
            "confidence": st.column_config.NumberColumn(
                "Confidence",
                format="percent",
                width=95,
                help="Probability the model gave to this rating.",
            ),
            "web_url": st.column_config.LinkColumn("Article", display_text="Open", width=60),
        },
    )


def main() -> None:
    st.html(PAGE_STYLE)
    st.title("NYT Business Sentiment")

    try:
        board = get_data()
    except Exception as exc:  # noqa: BLE001 - show a readable message instead of a trace
        st.error(f"Could not load the data ({exc}).")
        st.stop()

    daily, forecast, articles = board.daily, board.forecast, board.articles
    st.markdown(intro(articles), width=TEXT_WIDTH)
    if board.metadata.get("frozen"):
        st.caption(
            "The Times is closing its public APIs in January 2027, so these figures are final"
        )

    st.header("Negative and positive news by week")
    st.markdown("Share of each week's articles. Neutral articles make up the rest.")
    st.plotly_chart(share_chart(daily), width="stretch", config={"displayModeBar": False})
    note = f"Weeks with fewer than {MIN_WEEKLY_ARTICLES} articles are left out."
    if board.metadata.get("frozen"):
        note += " The NYT archive returned almost none for the second half of January 2026."
    st.caption(note)

    st.header("Average score and 30-day forecast")
    st.markdown(forecast_text(daily, forecast), width=TEXT_WIDTH)
    st.plotly_chart(index_chart(daily, forecast), width="stretch", config={"displayModeBar": False})

    st.header("Headlines")
    headlines(articles)

    st.header("Method")
    st.markdown(
        """
The articles come from the Business section of the NYT Archive API. A multilingual DistilBERT
model
([tabularisai/multilingual-sentiment-analysis](https://huggingface.co/tabularisai/multilingual-sentiment-analysis))
read each headline and abstract and picked one of five ratings, scored −1, −0.5, 0, +0.5 and +1.
Prophet then fitted the daily averages, with a weekly cycle, to produce the forecast.

The ratings have not been checked by hand. Most business headlines state facts, so the model
calls most of them neutral and the average moves within a narrow range. The forecast has not
been compared with what happened next.

The code is on [GitHub](https://github.com/cnoret/nyt-business-sentiment). Headlines belong to
The New York Times.
""",
        width=TEXT_WIDTH,
    )


main()
