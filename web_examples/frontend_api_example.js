// Framework-neutral browser helpers. See MEMBER4_WEB_GUIDE_CN.md for CORS setup.
const API_BASE = "http://127.0.0.1:8000";

async function postJSON(endpoint, payload, signal) {
  const response = await fetch(`${API_BASE}${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "模型计算失败");
  return data;
}

export function calculatePortfolio(payload, signal) {
  return postJSON("/api/calculate", payload, signal);
}

export function recomputeHistoricalPerformance(payload, signal) {
  // Future hypothetical shocks do not belong in the historical backtest.
  const { scenario, ...historicalPayload } = payload;
  return postJSON("/api/backtest", historicalPayload, signal);
}

export function projectFutureAssets(payload, signal) {
  // Call after edits (e.g. 600ms debounce); discard stale responses.
  return postJSON("/api/project", payload, signal);
}

export async function loadModelMetadata(signal) {
  const response = await fetch(`${API_BASE}/api/meta`, { signal });
  if (!response.ok) throw new Error("模型服务尚未就绪");
  return response.json();
}

// Examples for rendering:
// const value = result.results.AI_Overlay;
// const before = value.baseline.weights;
// const after = value.after_scenario?.weights;
// Display weight percentages using fraction * 100.
// Display the message from value.after_scenario?.explanation_cn.
// On error, clear/mark prior results as stale; do not leave them labelled current.
