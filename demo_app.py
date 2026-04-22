from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


@dataclass(frozen=True)
class Insights:
    total_rows: int
    sentiment_counts: dict[str, int]
    by_file_counts: dict[str, dict[str, int]]
    hist_edges: list[float]
    hist_counts: list[int]
    top_positive: list[dict[str, object]]
    top_negative: list[dict[str, object]]


DEFAULT_PREDICTIONS_CSV = Path("tweets/sentiment_predictions.csv")
USECOLS = ["source_file", "tweet", "sentiment_compound", "sentiment"]


@st.cache_resource
def get_analyzer() -> SentimentIntensityAnalyzer:
    return SentimentIntensityAnalyzer()


def label_from_compound(compound: float, positive_threshold: float) -> str:
    return "positive" if compound >= positive_threshold else "negative"


def _safe_text(x: object) -> str:
    if x is None:
        return ""
    return str(x)


@st.cache_data(show_spinner=True)
def compute_insights(
    predictions_csv: str,
    chunksize: int = 200_000,
    examples_k: int = 5,
    hist_bins: int = 20,
    max_rows_scan: int | None = None,
) -> Insights:
    path = Path(predictions_csv)
    if not path.exists():
        raise FileNotFoundError(str(path))

    sentiment_counts: Counter[str] = Counter()
    by_file_counts: dict[str, Counter[str]] = defaultdict(Counter)

    edges = np.linspace(-1.0, 1.0, hist_bins + 1)
    hist = np.zeros(hist_bins, dtype=np.int64)

    top_pos: list[tuple[float, str, str]] = []
    top_neg: list[tuple[float, str, str]] = []  # stores (-compound, file, tweet)

    total_rows = 0

    reader = pd.read_csv(
        path,
        usecols=USECOLS,
        chunksize=chunksize,
        encoding="utf-8",
        on_bad_lines="skip",
        low_memory=False,
    )

    for chunk in reader:
        if max_rows_scan is not None and total_rows >= max_rows_scan:
            break

        if max_rows_scan is not None and total_rows + len(chunk) > max_rows_scan:
            chunk = chunk.iloc[: max_rows_scan - total_rows].copy()

        total_rows += len(chunk)

        # counts
        for sentiment, n in chunk["sentiment"].value_counts(dropna=False).items():
            sentiment_counts[_safe_text(sentiment)] += int(n)

        for source_file, group in chunk.groupby("source_file"):
            for sentiment, n in group["sentiment"].value_counts(dropna=False).items():
                by_file_counts[_safe_text(source_file)][_safe_text(sentiment)] += int(n)

        # histogram
        compounds = pd.to_numeric(chunk["sentiment_compound"], errors="coerce").fillna(0.0).to_numpy()
        hist += np.histogram(compounds, bins=edges)[0]

        # examples
        for row in chunk.itertuples(index=False):
            try:
                compound = float(row.sentiment_compound)
            except Exception:
                compound = 0.0
            source_file = _safe_text(row.source_file)
            tweet = _safe_text(row.tweet)

            heapq.heappush(top_pos, (compound, source_file, tweet))
            if len(top_pos) > examples_k:
                heapq.heappop(top_pos)

            heapq.heappush(top_neg, (-compound, source_file, tweet))
            if len(top_neg) > examples_k:
                heapq.heappop(top_neg)

    top_positive = [
        {"sentiment_compound": c, "source_file": sf, "tweet": t}
        for c, sf, t in sorted(top_pos, reverse=True)
    ]
    top_negative = [
        {"sentiment_compound": c, "source_file": sf, "tweet": t}
        for c, sf, t in sorted([(-c, sf, t) for c, sf, t in top_neg])
    ]

    by_file_counts_dict = {k: dict(v) for k, v in by_file_counts.items()}

    return Insights(
        total_rows=int(total_rows),
        sentiment_counts=dict(sentiment_counts),
        by_file_counts=by_file_counts_dict,
        hist_edges=[float(x) for x in edges.tolist()],
        hist_counts=[int(x) for x in hist.tolist()],
        top_positive=top_positive,
        top_negative=top_negative,
    )


def main() -> None:
    st.set_page_config(page_title="Tweet Sentiment Demo", layout="wide")

    st.title("Tweet Sentiment (Positive/Negative) Demo")
    st.caption("Live prediction + basic insights over your sentiment output CSV")

    with st.sidebar:
        st.subheader("Data")
        predictions_csv = st.text_input("Predictions CSV", value=str(DEFAULT_PREDICTIONS_CSV))
        chunksize = st.number_input("Read chunksize", min_value=10_000, max_value=1_000_000, value=200_000, step=10_000)
        max_rows_scan = st.number_input(
            "Max rows to scan (0 = all)",
            min_value=0,
            value=0,
            step=50_000,
            help="Use this if you want faster insights by scanning only the first N rows.",
        )
        examples_k = st.slider("Examples to show", min_value=3, max_value=10, value=5)
        hist_bins = st.slider("Histogram bins", min_value=10, max_value=50, value=20)

        st.subheader("Live Prediction")
        positive_threshold = st.slider(
            "Positive threshold (compound)",
            min_value=-1.0,
            max_value=1.0,
            value=0.05,
            step=0.01,
        )

    left, right = st.columns([1, 1])

    with left:
        st.header("Live Prediction")
        tweet_text = st.text_area("Enter a tweet", height=140, placeholder="Type a tweet here...")
        if st.button("Predict", type="primary"):
            analyzer = get_analyzer()
            compound = float(analyzer.polarity_scores(tweet_text).get("compound", 0.0))
            sentiment = label_from_compound(compound, positive_threshold)
            st.metric("Compound score", f"{compound:.4f}")
            st.write(f"Sentiment: **{sentiment}**")

    with right:
        st.header("Dataset Insights")
        path = Path(predictions_csv)
        if not path.exists():
            st.warning(
                "Predictions file not found. Generate it first with: "
                "`python sentiment_classify.py --tweets-dir tweets --output tweets/sentiment_predictions.csv`"
            )
            st.stop()

        try:
            insights = compute_insights(
                predictions_csv=predictions_csv,
                chunksize=int(chunksize),
                examples_k=int(examples_k),
                hist_bins=int(hist_bins),
                max_rows_scan=(None if int(max_rows_scan) == 0 else int(max_rows_scan)),
            )
        except Exception as e:
            st.error(f"Failed to read predictions CSV: {e}")
            st.stop()

        st.write(f"Rows scanned: **{insights.total_rows:,}**")

        # Sentiment counts
        counts_df = (
            pd.DataFrame(
                {
                    "sentiment": list(insights.sentiment_counts.keys()),
                    "count": list(insights.sentiment_counts.values()),
                }
            )
            .sort_values("count", ascending=False)
            .reset_index(drop=True)
        )
        st.subheader("Positive vs Negative")
        st.bar_chart(counts_df.set_index("sentiment")["count"], horizontal=True)

        # By file
        st.subheader("By Source File")
        by_file_rows: list[dict[str, object]] = []
        for source_file, c in insights.by_file_counts.items():
            by_file_rows.append(
                {
                    "source_file": source_file,
                    "positive": int(c.get("positive", 0)),
                    "negative": int(c.get("negative", 0)),
                }
            )
        by_file_df = pd.DataFrame(by_file_rows).sort_values("source_file")
        if not by_file_df.empty:
            st.bar_chart(by_file_df.set_index("source_file")[["positive", "negative"]])

        # Histogram
        st.subheader("Compound Score Distribution")
        edges = insights.hist_edges
        hist_df = pd.DataFrame(
            {
                "bin_left": edges[:-1],
                "bin_right": edges[1:],
                "count": insights.hist_counts,
            }
        )
        hist_df["bin"] = hist_df.apply(lambda r: f"{r['bin_left']:.1f} to {r['bin_right']:.1f}", axis=1)
        st.bar_chart(hist_df.set_index("bin")["count"])

        # Examples
        st.subheader("Example Tweets")
        ex_left, ex_right = st.columns(2)
        with ex_left:
            st.write("Most positive")
            st.dataframe(pd.DataFrame(insights.top_positive), use_container_width=True, hide_index=True)
        with ex_right:
            st.write("Most negative")
            st.dataframe(pd.DataFrame(insights.top_negative), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
