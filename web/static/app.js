let sentimentChart = null;
let histChart = null;
let lengthChart = null;

function qs(id) {
  return document.getElementById(id);
}

function setStatus(text) {
  qs("status").textContent = text;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function postJson(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status} ${res.statusText}: ${txt}`);
  }
  return res.json();
}

async function getJson(url) {
  const res = await fetch(url);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status} ${res.statusText}: ${txt}`);
  }
  return res.json();
}

function renderExamples(containerId, items) {
  const el = qs(containerId);
  if (!items || items.length === 0) {
    el.innerHTML = "<div class='muted'>No examples.</div>";
    return;
  }

  el.innerHTML = items
    .map(
      (it) => `
      <div class="example">
        <div class="meta">${escapeHtml(it.source_file)} · compound: <b>${Number(it.sentiment_compound).toFixed(4)}</b></div>
        <div>${escapeHtml(it.tweet)}</div>
      </div>
    `
    )
    .join("");
}

function destroyIf(chart) {
  if (chart) chart.destroy();
  return null;
}

function renderCharts(data) {
  // Positive vs Negative
  const counts = data.sentiment_counts || {};
  const labels = Object.keys(counts);
  const values = labels.map((k) => counts[k] || 0);

  sentimentChart = destroyIf(sentimentChart);
  sentimentChart = new Chart(qs("sentimentChart"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "count",
          data: values,
          backgroundColor: ["rgba(0,0,0,0.85)", "rgba(0,0,0,0.35)"]
        },
      ],
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
    },
  });

  // Histogram
  const hist = data.hist || { labels: [], counts: [] };
  histChart = destroyIf(histChart);
  histChart = new Chart(qs("histChart"), {
    type: "bar",
    data: {
      labels: hist.labels,
      datasets: [
        { label: "count", data: hist.counts, backgroundColor: "rgba(0,0,0,0.25)" },
      ],
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { maxRotation: 0, autoSkip: true } },
      },
    },
  });

  // Tweet length vs compound (binned)
  const length = data.length_vs_compound || { labels: [], avg_compound: [], counts: [] };
  lengthChart = destroyIf(lengthChart);
  lengthChart = new Chart(qs("lengthChart"), {
    data: {
      labels: length.labels,
      datasets: [
        {
          type: "bar",
          label: "tweets (count)",
          data: length.counts,
          backgroundColor: "rgba(0,0,0,0.10)",
          borderColor: "rgba(0,0,0,0.18)",
          borderWidth: 1,
          yAxisID: "y1",
        },
        {
          type: "line",
          label: "avg compound",
          data: length.avg_compound,
          borderColor: "rgba(0,0,0,0.85)",
          backgroundColor: "rgba(0,0,0,0.10)",
          pointRadius: 3,
          tension: 0.25,
          yAxisID: "y",
        },
      ],
    },
    options: {
      responsive: true,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { display: true },
        tooltip: {
          callbacks: {
            afterBody: (items) => {
              if (!items || !items.length) return "";
              const idx = items[0].dataIndex;
              const n = length.counts[idx] ?? 0;
              return `Count: ${n}`;
            },
          },
        },
      },
      scales: {
        y: {
          position: "left",
          min: -1,
          max: 1,
          title: { display: true, text: "Avg compound" },
          grid: { color: "rgba(0,0,0,0.06)" },
        },
        y1: {
          position: "right",
          beginAtZero: true,
          title: { display: true, text: "Count" },
          grid: { drawOnChartArea: false },
          ticks: { precision: 0 },
        },
        x: { ticks: { maxRotation: 0, autoSkip: true } },
      },
    },
  });
}

async function refreshInsights() {
  try {
    setStatus("Loading insights…");
    const data = await getJson("/api/insights");
    setStatus(`Rows scanned: ${data.total_rows?.toLocaleString?.() ?? data.total_rows}`);
    renderCharts(data);
    renderExamples("topPositive", data.top_positive);
    renderExamples("topNegative", data.top_negative);
  } catch (e) {
    setStatus("Failed to load insights.");
    qs("topPositive").innerHTML = `<div class='muted'>${escapeHtml(e.message)}</div>`;
    qs("topNegative").innerHTML = `<div class='muted'>${escapeHtml(e.message)}</div>`;
  }
}

async function doPredict() {
  const btn = qs("predictBtn");
  btn.disabled = true;
  try {
    const text = qs("tweetInput").value;
    const res = await postJson("/api/predict", { text });
    qs("predictResult").innerHTML =
      `Compound: <b>${res.compound.toFixed(4)}</b> · Sentiment: <b>${escapeHtml(res.sentiment)}</b>`;
    qs("predictResult").classList.remove("muted");
  } catch (e) {
    qs("predictResult").textContent = `Prediction failed: ${e.message}`;
    qs("predictResult").classList.add("muted");
  } finally {
    btn.disabled = false;
  }
}

window.addEventListener("DOMContentLoaded", () => {
  qs("predictBtn").addEventListener("click", doPredict);
  qs("refreshBtn").addEventListener("click", refreshInsights);
  refreshInsights();
});
