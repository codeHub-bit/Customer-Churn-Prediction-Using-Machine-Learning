let modelBundlePromise = null;

function getModelBundle() {
  if (!modelBundlePromise) {
    modelBundlePromise = fetch("/data/models.json").then((res) => {
      if (!res.ok) throw new Error("Failed to load trained model weights");
      return res.json();
    });
  }
  return modelBundlePromise;
}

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
  const modelKey = payload.model || "both";
  delete payload.model;

  try {
    const bundle = await getModelBundle();
    const data = window.ChurnInference.predictCustomer(payload, bundle, modelKey);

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
  } catch (err) {
    alert(err.message || "Prediction failed");
  }
});

function parseCsvText(csvText) {
  const lines = csvText.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map((h) => h.trim());
  const records = [];
  for (let i = 1; i < lines.length; i++) {
    if (!lines[i].trim()) continue;
    const cols = lines[i].split(",");
    const obj = {};
    headers.forEach((h, idx) => {
      obj[h] = cols[idx] !== undefined ? cols[idx].trim() : "";
    });
    records.push(obj);
  }
  return records;
}

document.getElementById("download-sample-csv").addEventListener("click", () => {
  const sampleCsv = [
    "CustomerID,Gender,SeniorCitizen,Partner,Dependents,Tenure,PhoneService,MultipleLines,InternetService,OnlineSecurity,TechSupport,StreamingTV,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges,SupportTickets",
    "SAMPLE-101,Female,0,No,No,3,Yes,No,Fiber optic,No,No,Yes,Month-to-month,Yes,Electronic check,89.5,268.5,4",
    "SAMPLE-102,Male,0,Yes,Yes,58,Yes,Yes,DSL,Yes,Yes,No,Two year,No,Bank transfer (automatic),62.0,3596.0,0",
    "SAMPLE-103,Female,1,No,No,14,Yes,No,Fiber optic,Yes,No,No,One year,Yes,Credit card (automatic),76.25,1067.5,2",
  ].join("\n");
  const blob = new Blob([sampleCsv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "sample_customers.csv";
  a.click();
  URL.revokeObjectURL(url);
});

document.getElementById("batch-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById("batch-file");
  const file = fileInput.files[0];
  if (!file) return;
  const modelKey = document.getElementById("batch-model").value;

  try {
    const [text, bundle] = await Promise.all([file.text(), getModelBundle()]);
    const records = parseCsvText(text);
    if (records.length === 0) {
      alert("CSV contains no customer rows.");
      return;
    }

    const predictions = records.map((rec, idx) => {
      const res = window.ChurnInference.predictCustomer(rec, bundle, modelKey);
      return {
        customer_id: rec.CustomerID || `ROW-${String(idx + 1).padStart(3, "0")}`,
        churn_prediction: res.churn_prediction,
        churn_probability: res.churn_probability,
        risk_tier: res.risk_tier,
      };
    });

    const churnCount = predictions.filter((p) => p.churn_prediction === "Churn").length;
    const rate = ((churnCount / predictions.length) * 100).toFixed(2);
    const summary = document.getElementById("batch-summary");
    summary.classList.remove("hidden");
    summary.textContent = `Scored ${predictions.length} customers (${modelKey}): ${churnCount} predicted to churn (${rate}%).`;

    const tbody = document.getElementById("batch-tbody");
    tbody.innerHTML = "";
    predictions.slice(0, 200).forEach((row) => {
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
  } catch (err) {
    alert(err.message || "Batch scoring failed");
  }
});
