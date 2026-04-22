from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
DEFAULT_PREDICTIONS_CSV = ROOT_DIR / "tweets" / "sentiment_predictions.csv"
USECOLS = ["source_file", "tweet", "sentiment_compound", "sentiment"]


app = Flask(__name__, static_folder=None)
analyzer = SentimentIntensityAnalyzer()


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _label_from_compound(compound: float, positive_threshold: float) -> str:
    return "positive" if compound >= positive_threshold else "negative"


def _predictions_path() -> Path:
    env = os.environ.get("PREDICTIONS_CSV", "").strip()
    return Path(env) if env else DEFAULT_PREDICTIONS_CSV


@lru_cache(maxsize=8)
def _compute_insights_cached(
    predictions_csv: str,
    mtime_ns: int,
    chunksize: int,
    examples_k: int,
    hist_bins: int,
    max_rows_scan: int | None,
) -> dict[str, Any]:
    path = Path(predictions_csv)

    sentiment_counts: Counter[str] = Counter()
    by_file_counts: dict[str, Counter[str]] = defaultdict(Counter)

    edges = np.linspace(-1.0, 1.0, hist_bins + 1)
    hist = np.zeros(hist_bins, dtype=np.int64)

    # Tweet-length vs compound (binned averages)
    # Character length buckets (inclusive left, exclusive right), final bucket is 300+
    length_edges = np.array([0, 50, 100, 150, 200, 250, 300, 10_000], dtype=np.int64)
    length_sum = np.zeros(len(length_edges) - 1, dtype=np.float64)
    length_count = np.zeros(len(length_edges) - 1, dtype=np.int64)

    top_positive: list[dict[str, Any]] = []
    top_negative: list[dict[str, Any]] = []

    total_rows = 0

    reader = pd.read_csv(
        path,
        usecols=USECOLS,
        chunksize=chunksize,
        encoding="utf-8",
        on_bad_lines="skip",
        low_memory=False,
    )

    # Keep best examples using simple lists (small K)
    pos_best: list[tuple[float, str, str]] = []
    neg_best: list[tuple[float, str, str]] = []

    for chunk in reader:
        if max_rows_scan is not None and total_rows >= max_rows_scan:
            break

        if max_rows_scan is not None and total_rows + len(chunk) > max_rows_scan:
            chunk = chunk.iloc[: max_rows_scan - total_rows].copy()

        total_rows += int(len(chunk))

        # counts
        for sentiment, n in chunk["sentiment"].value_counts(dropna=False).items():
            sentiment_counts[str(sentiment)] += int(n)

        for source_file, group in chunk.groupby("source_file"):
            for sentiment, n in group["sentiment"].value_counts(dropna=False).items():
                by_file_counts[str(source_file)][str(sentiment)] += int(n)

        # histogram
        compounds = pd.to_numeric(chunk["sentiment_compound"], errors="coerce").fillna(0.0).to_numpy()
        hist += np.histogram(compounds, bins=edges)[0]

        # tweet length vs compound
        tweet_lengths = chunk["tweet"].astype(str).fillna("").str.len().to_numpy(dtype=np.int64)
        # bin index in [0..n_bins-1]
        bin_idx = np.digitize(tweet_lengths, length_edges, right=False) - 1
        bin_idx = np.clip(bin_idx, 0, len(length_sum) - 1)
        for i in range(len(length_sum)):
            mask = bin_idx == i
            if not np.any(mask):
                continue
            length_sum[i] += float(np.sum(compounds[mask]))
            length_count[i] += int(np.sum(mask))

        # examples
        for row in chunk.itertuples(index=False):
            compound = _safe_float(getattr(row, "sentiment_compound", 0.0), 0.0)
            source_file = str(getattr(row, "source_file", ""))
            tweet = str(getattr(row, "tweet", ""))

            pos_best.append((compound, source_file, tweet))
            pos_best.sort(key=lambda x: x[0], reverse=True)
            pos_best = pos_best[:examples_k]

            neg_best.append((compound, source_file, tweet))
            neg_best.sort(key=lambda x: x[0])
            neg_best = neg_best[:examples_k]

    top_positive = [
        {"sentiment_compound": c, "source_file": sf, "tweet": t} for c, sf, t in pos_best
    ]
    top_negative = [
        {"sentiment_compound": c, "source_file": sf, "tweet": t} for c, sf, t in neg_best
    ]

    by_file = {k: dict(v) for k, v in by_file_counts.items()}

    # Chart-friendly histogram labels
    hist_labels = [f"{edges[i]:.1f}..{edges[i+1]:.1f}" for i in range(len(edges) - 1)]

    length_labels: list[str] = []
    for i in range(len(length_edges) - 1):
        left = int(length_edges[i])
        right = int(length_edges[i + 1])
        if right >= 10_000:
            length_labels.append(f"{left}+")
        else:
            length_labels.append(f"{left}–{right - 1}")

    length_avg = [
        (float(length_sum[i] / length_count[i]) if length_count[i] else 0.0)
        for i in range(len(length_sum))
    ]

    return {
        "total_rows": int(total_rows),
        "sentiment_counts": dict(sentiment_counts),
        "by_file_counts": by_file,
        "hist": {"labels": hist_labels, "counts": [int(x) for x in hist.tolist()]},
        "length_vs_compound": {
            "labels": length_labels,
            "avg_compound": length_avg,
            "counts": [int(x) for x in length_count.tolist()],
        },
        "top_positive": top_positive,
        "top_negative": top_negative,
    }


def compute_insights(
    predictions_csv: Path,
    chunksize: int,
    examples_k: int,
    hist_bins: int,
    max_rows_scan: int | None,
) -> dict[str, Any]:
    mtime = predictions_csv.stat().st_mtime_ns
    return _compute_insights_cached(
        str(predictions_csv),
        int(mtime),
        int(chunksize),
        int(examples_k),
        int(hist_bins),
        (None if max_rows_scan is None else int(max_rows_scan)),
    )


@app.get("/")
def index() -> Any:
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/static/<path:filename>")
def static_files(filename: str) -> Any:
    return send_from_directory(WEB_DIR / "static", filename)


@app.get("/api/health")
def health() -> Any:
    path = _predictions_path()
    return jsonify(
        {
            "ok": True,
            "predictions_csv": str(path),
            "predictions_exists": path.exists(),
        }
    )


@app.post("/api/predict")
def predict() -> Any:
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", ""))
    positive_threshold = _safe_float(payload.get("positive_threshold", 0.05), 0.05)

    compound = float(analyzer.polarity_scores(text).get("compound", 0.0))
    sentiment = _label_from_compound(compound, positive_threshold)
    return jsonify(
        {
            "compound": compound,
            "sentiment": sentiment,
            "positive_threshold": positive_threshold,
        }
    )


@app.get("/api/insights")
def insights() -> Any:
    path = _predictions_path()
    if not path.exists():
        return jsonify(
            {
                "error": "predictions_not_found",
                "message": "sentiment_predictions.csv not found. Generate it first.",
                "expected": str(path),
            }
        ), 404

    chunksize = int(request.args.get("chunksize", 200000))
    examples_k = int(request.args.get("examples_k", 5))
    hist_bins = int(request.args.get("hist_bins", 20))
    max_rows_scan_raw = request.args.get("max_rows_scan", "")
    max_rows_scan = int(max_rows_scan_raw) if max_rows_scan_raw.strip() else None
    if max_rows_scan == 0:
        max_rows_scan = None

    data = compute_insights(
        predictions_csv=path,
        chunksize=chunksize,
        examples_k=examples_k,
        hist_bins=hist_bins,
        max_rows_scan=max_rows_scan,
    )
    return app.response_class(
        response=json.dumps(data, ensure_ascii=False),
        status=200,
        mimetype="application/json",
    )


if __name__ == "__main__":
    # Visit: http://localhost:5000
    app.run(host="127.0.0.1", port=5000, debug=True)
