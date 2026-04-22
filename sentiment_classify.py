import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


@dataclass(frozen=True)
class SentimentThresholds:
    positive: float = 0.05


def pick_text_column(columns: list[str]) -> str:
    lowered = {c.lower(): c for c in columns}
    for candidate in ("tweet", "text", "content"):
        if candidate in lowered:
            return lowered[candidate]
    raise KeyError(
        "No tweet/text column found. Expected one of: tweet, text, content. "
        f"Found: {columns}"
    )


def score_and_label(text: str, analyzer: SentimentIntensityAnalyzer, thresholds: SentimentThresholds) -> tuple[float, str]:
    if not isinstance(text, str) or not text.strip():
        return 0.0, "negative"
    compound = analyzer.polarity_scores(text)["compound"]
    label = "positive" if compound >= thresholds.positive else "negative"
    return compound, label


def iter_csv_rows(csv_path: Path, chunksize: int) -> tuple[pd.DataFrame, str]:
    # Read header first to identify the text column without loading data.
    header_df = pd.read_csv(csv_path, nrows=0)
    text_col = pick_text_column(list(header_df.columns))

    for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False):
        yield chunk, text_col


def classify_folder(
    tweets_dir: Path,
    output_csv: Path,
    chunksize: int,
    thresholds: SentimentThresholds,
    limit: int | None,
) -> None:
    if not tweets_dir.exists() or not tweets_dir.is_dir():
        raise FileNotFoundError(f"tweets dir not found: {tweets_dir}")

    csv_files = sorted(tweets_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {tweets_dir}")

    analyzer = SentimentIntensityAnalyzer()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    wrote_header = False
    total_rows = 0
    pos = 0
    neg = 0

    for csv_path in csv_files:
        processed_this_file = 0
        for chunk, text_col in iter_csv_rows(csv_path, chunksize=chunksize):
            if limit is not None:
                remaining = limit - total_rows
                if remaining <= 0:
                    break
                if len(chunk) > remaining:
                    chunk = chunk.iloc[:remaining].copy()

            texts = chunk[text_col].astype(str).fillna("")
            compounds: list[float] = []
            labels: list[str] = []
            for t in texts:
                c, lab = score_and_label(t, analyzer, thresholds)
                compounds.append(c)
                labels.append(lab)

            out = pd.DataFrame(
                {
                    "source_file": csv_path.name,
                    "tweet": texts,
                    "sentiment_compound": compounds,
                    "sentiment": labels,
                }
            )

            pos += int((out["sentiment"] == "positive").sum())
            neg += int((out["sentiment"] == "negative").sum())
            total_rows += len(out)
            processed_this_file += len(out)

            out.to_csv(output_csv, mode="a", header=not wrote_header, index=False, encoding="utf-8")
            wrote_header = True

        if processed_this_file:
            print(f"Processed {processed_this_file:,} rows from {csv_path.name}")

        if limit is not None and total_rows >= limit:
            break

    print("\nDone")
    print(f"Output: {output_csv}")
    print(f"Total rows: {total_rows:,}")
    print(f"Positive: {pos:,}")
    print(f"Negative: {neg:,}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify tweets into positive/negative using VADER sentiment.")
    parser.add_argument("--tweets-dir", default="tweets", help="Folder containing tweet CSV files")
    parser.add_argument(
        "--output",
        default="tweets/sentiment_predictions.csv",
        help="Output CSV path (combined results)",
    )
    parser.add_argument("--chunksize", type=int, default=5000, help="Rows per chunk when reading CSVs")
    parser.add_argument(
        "--pos-threshold",
        type=float,
        default=0.05,
        help="Compound score threshold for 'positive' (else 'negative')",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of total tweets to process (across all files)",
    )
    args = parser.parse_args()

    classify_folder(
        tweets_dir=Path(args.tweets_dir),
        output_csv=Path(args.output),
        chunksize=args.chunksize,
        thresholds=SentimentThresholds(positive=args.pos_threshold),
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
