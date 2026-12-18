(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.ChurnInference = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  const CANONICAL = {
    Gender: { male: "Male", female: "Female" },
    Partner: { yes: "Yes", no: "No" },
    Dependents: { yes: "Yes", no: "No" },
    PhoneService: { yes: "Yes", no: "No" },
    MultipleLines: {
      yes: "Yes",
      no: "No",
      "no phone service": "No phone service",
    },
    InternetService: {
      dsl: "DSL",
      "fiber optic": "Fiber optic",
      no: "No",
    },
    OnlineSecurity: {
      yes: "Yes",
      no: "No",
      "no internet service": "No internet service",
    },
    TechSupport: {
      yes: "Yes",
      no: "No",
      "no internet service": "No internet service",
    },
    StreamingTV: {
      yes: "Yes",
      no: "No",
      "no internet service": "No internet service",
    },
    Contract: {
      "month-to-month": "Month-to-month",
      "one year": "One year",
      "two year": "Two year",
    },
    PaperlessBilling: { yes: "Yes", no: "No" },
    PaymentMethod: {
      "electronic check": "Electronic check",
      "mailed check": "Mailed check",
      "bank transfer (automatic)": "Bank transfer (automatic)",
      "credit card (automatic)": "Credit card (automatic)",
    },
  };

  const DEFAULTS = {
    Gender: "Female",
    Partner: "No",
    Dependents: "No",
    PhoneService: "Yes",
    MultipleLines: "No",
    InternetService: "Fiber optic",
    OnlineSecurity: "No",
    TechSupport: "No",
    StreamingTV: "No",
    Contract: "Month-to-month",
    PaperlessBilling: "Yes",
    PaymentMethod: "Electronic check",
  };

  const SERVICE_YES_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "TechSupport",
    "StreamingTV",
  ];

  function toNum(val, fallback) {
    if (val === null || val === undefined || String(val).trim() === "") {
      return fallback;
    }
    const n = Number(val);
    return Number.isFinite(n) ? n : fallback;
  }

  function clamp(val, min, max) {
    return Math.min(max, Math.max(min, val));
  }

  function roundTo(val, decimals) {
    const factor = Math.pow(10, decimals);
    return Math.round(val * factor) / factor;
  }

  function normalizeCategory(col, raw) {
    if (raw === null || raw === undefined || String(raw).trim() === "") {
      return DEFAULTS[col];
    }
    const cleaned = String(raw).trim();
    const map = CANONICAL[col] || {};
    return map[cleaned.toLowerCase()] || cleaned;
  }

  function prepareRecord(raw) {
    const tenure = clamp(toNum(raw.Tenure, 12), 0, 72);
    const monthly = clamp(toNum(raw.MonthlyCharges, 65.0), 10.0, 200.0);
    const tenureSafe = Math.max(tenure, 1);

    let totalCharges = toNum(raw.TotalCharges, NaN);
    if (!Number.isFinite(totalCharges)) {
      totalCharges = roundTo(tenureSafe * monthly, 2);
    }

    const senior = Math.trunc(toNum(raw.SeniorCitizen, 0));
    const tickets = Math.trunc(clamp(toNum(raw.SupportTickets, 1), 0, 20));

    const rec = {
      SeniorCitizen: senior,
      Tenure: tenure,
      MonthlyCharges: monthly,
      TotalCharges: totalCharges,
      SupportTickets: tickets,
    };

    Object.keys(DEFAULTS).forEach((col) => {
      rec[col] = normalizeCategory(col, raw[col]);
    });

    rec.AvgChargePerMonth = roundTo(totalCharges / tenureSafe, 2);
    rec.ChargesToTenureRatio = roundTo(monthly / tenureSafe, 4);

    let serviceCount = 0;
    SERVICE_YES_COLS.forEach((col) => {
      if (rec[col] === "Yes") serviceCount += 1;
    });
    if (rec.InternetService === "DSL" || rec.InternetService === "Fiber optic") {
      serviceCount += 1;
    }
    rec.ServiceCount = serviceCount;

    if (tenure <= 12) rec.TenureGroup = "0-12m";
    else if (tenure <= 24) rec.TenureGroup = "13-24m";
    else if (tenure <= 48) rec.TenureGroup = "25-48m";
    else rec.TenureGroup = "49-72m";

    rec.HasAutoPay = rec.PaymentMethod.toLowerCase().includes("automatic") ? "Yes" : "No";
    return rec;
  }

  function transformVector(rec, pre) {
    const vec = [];
    pre.numeric_features.forEach((col, idx) => {
      const mean = pre.scaler_mean[idx];
      const scale = pre.scaler_scale[idx] || 1.0;
      vec.push((rec[col] - mean) / scale);
    });
    pre.categorical_features.forEach((col, idx) => {
      const val = rec[col];
      pre.categorical_levels[idx].forEach((level) => {
        vec.push(val === level ? 1.0 : 0.0);
      });
    });
    return vec;
  }

  function predictLogistic(raw, model) {
    const rec = prepareRecord(raw);
    const x = transformVector(rec, model.preprocessor);
    let z = model.intercept;
    for (let i = 0; i < x.length; i++) {
      z += x[i] * model.coef[i];
    }
    return 1.0 / (1.0 + Math.exp(-z));
  }

  function predictDecisionTree(raw, model) {
    const rec = prepareRecord(raw);
    const x = transformVector(rec, model.preprocessor);
    let node = 0;
    while (model.children_left[node] !== -1) {
      const featIdx = model.feature[node];
      const thresh = model.threshold[node];
      node = x[featIdx] <= thresh ? model.children_left[node] : model.children_right[node];
    }
    return model.node_prob[node];
  }

  function riskTier(prob) {
    if (prob >= 0.65) return "High";
    if (prob >= 0.35) return "Medium";
    return "Low";
  }

  function identifyRiskFactors(raw) {
    const factors = [];
    const contract = String(raw.Contract || "").trim().toLowerCase();
    const tenure = toNum(raw.Tenure, 0);
    const monthly = toNum(raw.MonthlyCharges, 0);
    const tickets = toNum(raw.SupportTickets, 0);
    const internet = String(raw.InternetService || "").trim().toLowerCase();
    const tech = String(raw.TechSupport || "").trim().toLowerCase();
    const sec = String(raw.OnlineSecurity || "").trim().toLowerCase();
    const pay = String(raw.PaymentMethod || "").trim().toLowerCase();

    if (contract === "month-to-month") factors.push("Month-to-month contract (no long-term lock-in)");
    if (tenure <= 12) factors.push(`Short tenure (${Math.trunc(tenure)} months)`);
    if (monthly >= 75) factors.push(`High monthly bill ($${monthly.toFixed(2)}/mo)`);
    if (tickets >= 3) factors.push(`Elevated support tickets (${Math.trunc(tickets)} tickets)`);
    if (internet === "fiber optic" && (tech === "no" || sec === "no")) {
      factors.push("Fiber optic plan without Tech Support / Online Security");
    }
    if (pay === "electronic check") factors.push("Manual Electronic check payment (no AutoPay)");

    if (factors.length === 0) {
      factors.push("Stable tenure, contract, or bundled protections");
    }
    return factors.slice(0, 4);
  }

  function predictCustomer(raw, bundle, modelKey = "both") {
    const lrProb = roundTo(predictLogistic(raw, bundle.logistic_regression), 4);
    const dtProb = roundTo(predictDecisionTree(raw, bundle.decision_tree), 4);

    if (modelKey === "both") {
      const avgProb = roundTo((lrProb + dtProb) / 2.0, 4);
      return {
        model_used: "both",
        churn_prediction: avgProb >= 0.5 ? "Churn" : "No Churn",
        churn_probability: avgProb,
        risk_tier: riskTier(avgProb),
        risk_factors: identifyRiskFactors(raw),
        models: {
          logistic_regression: {
            model_used: "logistic_regression",
            churn_prediction: lrProb >= 0.5 ? "Churn" : "No Churn",
            churn_probability: lrProb,
            risk_tier: riskTier(lrProb),
          },
          decision_tree: {
            model_used: "decision_tree",
            churn_prediction: dtProb >= 0.5 ? "Churn" : "No Churn",
            churn_probability: dtProb,
            risk_tier: riskTier(dtProb),
          },
        },
      };
    }

    const prob = modelKey === "decision_tree" ? dtProb : lrProb;
    return {
      model_used: modelKey,
      churn_prediction: prob >= 0.5 ? "Churn" : "No Churn",
      churn_probability: prob,
      risk_tier: riskTier(prob),
      risk_factors: identifyRiskFactors(raw),
    };
  }

  return {
    prepareRecord,
    predictLogistic,
    predictDecisionTree,
    predictCustomer,
  };
});
