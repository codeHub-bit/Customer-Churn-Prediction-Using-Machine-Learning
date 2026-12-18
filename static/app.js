document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

function applyPreset(values) {
  Object.entries(values).forEach(([key, val]) => {
    const el = document.getElementById(key);
    if (el) el.value = val;
  });
}

document.getElementById("preset-high-risk").addEventListener("click", () => {
  applyPreset({
    Contract: "Month-to-month",
    Tenure: 2,
    MonthlyCharges: 95.5,
    TotalCharges: 191.0,
    SupportTickets: 5,
    InternetService: "Fiber optic",
    OnlineSecurity: "No",
    TechSupport: "No",
    StreamingTV: "Yes",
    PaymentMethod: "Electronic check",
    PaperlessBilling: "Yes",
    SeniorCitizen: "1",
    Partner: "No",
    Dependents: "No",
  });
});

document.getElementById("preset-low-risk").addEventListener("click", () => {
  applyPreset({
    Contract: "Two year",
    Tenure: 60,
    MonthlyCharges: 58.0,
    TotalCharges: 3480.0,
    SupportTickets: 0,
    InternetService: "DSL",
    OnlineSecurity: "Yes",
    TechSupport: "Yes",
    StreamingTV: "No",
    PaymentMethod: "Bank transfer (automatic)",
    PaperlessBilling: "No",
    SeniorCitizen: "0",
    Partner: "Yes",
    Dependents: "Yes",
  });
});

document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const formData = new FormData(e.target);
  const payload = Object.fromEntries(formData.entries());

  const resp = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok) {
    alert(data.error || "Prediction request failed");
    return;
  }

  document.getElementById("prediction-placeholder").classList.add("hidden");
  document.getElementById("prediction-output").classList.remove("hidden");

  const verdictEl = document.getElementById("verdict-text");
  verdictEl.textContent = data.churn_prediction;
  verdictEl.style.color = data.churn_prediction === "Churn" ? "#dc2626" : "#059669";

  const riskBadge = document.getElementById("risk-badge");
  riskBadge.textContent = `${data.risk_tier} Risk`;
  riskBadge.className = `risk-badge risk-${data.risk_tier.toLowerCase()}`;

  const pct = (data.churn_probability * 100).toFixed(1);
  document.getElementById("prob-percent").textContent = `${pct}%`;
  const bar = document.getElementById("prob-bar");
  bar.style.width = `${pct}%`;
  bar.style.background =
    data.risk_tier === "High" ? "#ef4444" : data.risk_tier === "Medium" ? "#f59e0b" : "#10b981";

  const breakdown = document.getElementById("model-breakdown");
  if (data.models) {
    breakdown.classList.remove("hidden");
    const lr = data.models.logistic_regression;
    const dt = data.models.decision_tree;
    document.getElementById("lr-prob-val").textContent = `${(lr.churn_probability * 100).toFixed(1)}%`;
    document.getElementById("lr-pred-val").textContent = lr.churn_prediction;
    document.getElementById("dt-prob-val").textContent = `${(dt.churn_probability * 100).toFixed(1)}%`;
    document.getElementById("dt-pred-val").textContent = dt.churn_prediction;
  } else {
    breakdown.classList.add("hidden");
  }

  const list = document.getElementById("risk-factors-list");
  list.innerHTML = "";
  (data.risk_factors || []).forEach((factor) => {
    const li = document.createElement("li");
    li.textContent = factor;
    list.appendChild(li);
  });
});

document.getElementById("batch-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const formData = new FormData(e.target);

  const resp = await fetch("/api/batch-predict", {
    method: "POST",
    body: formData,
  });
  const data = await resp.json();
  if (!resp.ok) {
    alert(data.error || "Batch scoring failed");
    return;
  }

  const summary = document.getElementById("batch-summary");
  summary.classList.remove("hidden");
  summary.textContent = `Scored ${data.total_records} customers (${data.model_used}): ${data.predicted_churn_count} predicted to churn (${data.predicted_churn_rate_pct}%).`;

  const tbody = document.getElementById("batch-tbody");
  tbody.innerHTML = "";
  data.predictions.slice(0, 200).forEach((row) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.customer_id}</td>
      <td><strong>${row.churn_prediction}</strong></td>
      <td>${(row.churn_probability * 100).toFixed(1)}%</td>
      <td><span class="risk-badge risk-${row.risk_tier.toLowerCase()}">${row.risk_tier}</span></td>
    `;
    tbody.appendChild(tr);
  });

  document.getElementById("batch-table-wrap").classList.remove("hidden");
});
