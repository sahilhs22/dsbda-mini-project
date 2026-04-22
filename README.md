# Tweet Sentiment Classification + Web Insights Demo

A mini project that:

1. **Classifies tweets as _positive_ or _negative_** using VADER sentiment.
2. **Builds a combined predictions dataset** (`tweets/sentiment_predictions.csv`).
3. Provides a **simple HTML/CSS/JS frontend** (no Streamlit) powered by a small **Flask API** for:
   - live sentiment prediction for any typed tweet
   - dataset-level insights with interactive charts

---

## What’s implemented

- **Batch sentiment classification (chunked):** reads all CSVs in `tweets/`, auto-detects the tweet text column, and writes a single combined predictions CSV.
- **Flask backend (`web_server.py`):**
  - `POST /api/predict` → sentiment for one tweet
  - `GET /api/insights` → aggregated dataset stats and chart-ready series
- **Static frontend (`web/index.html` + `web/static/*`):**
  - Live prediction textarea + button
  - Insights dashboard with 3 charts
  - “Most positive / most negative” example tweets

---

## Dataset

Input CSV files live in the `tweets/` folder:

- `tweets/data_analysis.csv`
- `tweets/data_science.csv`
- `tweets/data_visualization.csv`

The classifier script does **not** assume a single fixed column name. It looks for one of these columns (case-insensitive):

- `tweet`
- `text`
- `content`

If none are found, the script will fail with a clear error.

---

## Output (combined predictions)

The script generates:

- `tweets/sentiment_predictions.csv`

Each output row contains:

| column | meaning |
|---|---|
| `source_file` | which input CSV this tweet came from |
| `tweet` | normalized tweet text (string) |
| `sentiment_compound` | VADER compound score in $[-1, 1]$ |
| `sentiment` | `positive` if `compound >= 0.05`, else `negative` |

> Note: by default, empty/blank tweets are treated as compound `0.0` and labeled `negative`.

---

## How sentiment is computed

This project uses **VADER** (`vaderSentiment`) which produces four scores:

- `neg`, `neu`, `pos`, and **`compound`**

We only use:

- **compound score**: a normalized sentiment score in $[-1, 1]$

### Label rule

- **Positive** if `compound >= 0.05`
- **Negative** otherwise

This is VADER’s common default threshold.

---

## Setup (Windows)

From the project root:

```powershell
# (Optional but recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

---

## 1) Generate the predictions CSV

Run the batch classifier:

```powershell
python .\sentiment_classify.py --tweets-dir tweets --output tweets\sentiment_predictions.csv
```

Useful optional flags:

```powershell
# Smaller chunks if RAM is limited
python .\sentiment_classify.py --chunksize 5000

# Limit total tweets processed (for quick demos)
python .\sentiment_classify.py --limit 50000

# Change the positive threshold (default 0.05)
python .\sentiment_classify.py --pos-threshold 0.05
```

---

## 2) Run the web demo

Start the Flask server:

```powershell
python .\web_server.py
```

Open:

- http://127.0.0.1:5000

### Using a different predictions file

By default the server reads:

- `tweets/sentiment_predictions.csv`

You can override it with an environment variable:

```powershell
$env:PREDICTIONS_CSV = "D:\path\to\sentiment_predictions.csv"
python .\web_server.py
```

---

## API Reference

### `POST /api/predict`

**Request JSON**

```json
{ "text": "I love this project!" }
```

**Response JSON** (example)

```json
{
  "compound": 0.6696,
  "sentiment": "positive",
  "positive_threshold": 0.05
}
```

Notes:
- The frontend sends only `{ "text": "..." }`.
- The server also supports an optional `positive_threshold` field, but the UI keeps the experience simple.

### `GET /api/insights`

Returns aggregated statistics + chart series.

Supported query params:

- `chunksize` (default `200000`) — read size per pandas chunk
- `examples_k` (default `5`) — how many top positive/negative tweets to return
- `hist_bins` (default `20`) — number of histogram bins for compound distribution
- `max_rows_scan` (optional) — scan only first N rows (for speed). If omitted/blank/0, scans all rows.

---

## Frontend: graphs & dataset insights (explained)

The dashboard renders charts using **Chart.js** (CDN) and the `/api/insights` response.

### 1) Positive vs Negative

**Chart type:** bar

**Data source:**
- `sentiment_counts` (counts of `positive` and `negative`)

**Interpretation:**
- A quick overview of label imbalance.

### 2) Compound distribution

**Chart type:** bar histogram

**Data source:**
- `hist.labels` and `hist.counts`

**How it’s computed:**
- Compound values are binned from **-1.0 → +1.0** into `hist_bins` equal-width buckets.
- Each bar shows how many tweets fall into that compound interval.

**Interpretation:**
- Shows whether tweets are mostly neutral (near 0) or strongly polarized.

### 3) Tweet length vs compound (binned)

**Chart type:** mixed (bar + line), dual y-axes

**Data source:**
- `length_vs_compound.labels`
- `length_vs_compound.counts` (bar)
- `length_vs_compound.avg_compound` (line)

**How it’s computed:**
- For each tweet, we compute `tweet_length = len(tweet)` (character count).
- Length is binned into these buckets:
  - `0–49`, `50–99`, `100–149`, `150–199`, `200–249`, `250–299`, `300+`
- For each bucket, we compute:
  - `count` = number of tweets in the bucket
  - `avg_compound` = average VADER compound score over tweets in the bucket

**Interpretation:**
- Helps you see whether longer tweets are systematically more positive/negative (on average), and whether some bins are too small to trust.

### Example tweets

Two lists are shown:

- **Most positive**: top `examples_k` by highest compound
- **Most negative**: top `examples_k` by lowest compound

This is useful for quick qualitative validation (spot-checking).

---

## File-by-file walkthrough

### `sentiment_classify.py`

Batch pipeline that reads all tweet CSVs and creates `tweets/sentiment_predictions.csv`.

Key behaviors:
- Auto-detects tweet column name (`tweet`/`text`/`content`).
- Processes CSVs in **chunks** to handle large datasets.
- Uses VADER `compound` score and a fixed threshold to label sentiment.

### `web_server.py`

Flask server that powers the HTML demo.

Responsibilities:
- Serves the frontend (`/` and `/static/*`).
- Implements APIs:
  - `/api/predict` (single tweet prediction)
  - `/api/insights` (aggregations over the predictions CSV)

Implementation notes:
- Uses pandas chunked reads for scalability.
- Caches the computed insights using `lru_cache` keyed by the predictions file + modification time.

### `web/index.html`

Single-page UI.

Contains:
- Live prediction textarea and result panel
- Insights section with 3 charts
- Example tweets sections

### `web/static/styles.css`

Styles for the UI:
- Defines palette, typography, and shadows through CSS variables.
- Adds visible **borders** and focus rings for inputs/textarea.
- Lays out charts using a responsive grid.

### `web/static/app.js`

Frontend logic:
- Calls `/api/predict` and renders the prediction result.
- Calls `/api/insights` and renders charts using Chart.js.
- Renders example tweet lists (HTML-escaped).

### `requirements.txt`

Python dependencies for the non-Streamlit version:
- `pandas`, `numpy`
- `vaderSentiment`
- `flask`

### `demo_app.py` (legacy / optional)

Older Streamlit-based prototype. It is **not required** for the current HTML/CSS/JS demo.

If you want to run it, you must install Streamlit:

```powershell
python -m pip install streamlit
python .\demo_app.py
```

---

## Troubleshooting

### `sentiment_predictions.csv not found`

If the web page shows a missing predictions file error, generate it first:

```powershell
python .\sentiment_classify.py --tweets-dir tweets --output tweets\sentiment_predictions.csv
```

### Insights are slow

If the predictions CSV is large, insights can take time.

Options:
- Scan fewer rows:
  - http://127.0.0.1:5000/api/insights?max_rows_scan=50000
- Lower `hist_bins` or increase `chunksize`.

### CSV encoding / bad rows

The server reads with:
- `encoding="utf-8"`
- `on_bad_lines="skip"`

If your data has different encoding, convert to UTF‑8 for best results.

---

## Notes / limitations

- This is a **binary** sentiment demo (positive vs negative). It does not include a neutral class.
- VADER is rule-based and works well for social text, but it’s not a trained ML model.
- The Flask server runs in development mode (`debug=True`), intended for local demo use.
