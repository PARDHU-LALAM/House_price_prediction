/* ──────────────────────────────────────────────
   script.js — House Price Prediction Frontend
────────────────────────────────────────────── */

const API_URL = "http://localhost:5000/predict";

// ──────────────────────────────────────────────
// DOM references
// ──────────────────────────────────────────────
const form           = document.getElementById("predForm");
const btnPredict     = document.getElementById("btnPredict");
const errorMsg       = document.getElementById("errorMsg");
const resultContent  = document.getElementById("resultContent");
const placeholder    = document.getElementById("placeholder");

// Result elements
const elPrice        = document.getElementById("resPrice");
const elRangeLow     = document.getElementById("resRangeLow");
const elRangeHigh    = document.getElementById("resRangeHigh");
const elCategory     = document.getElementById("resCategory");
const elArea         = document.getElementById("resArea");
const elBeds         = document.getElementById("resBeds");
const elBaths        = document.getElementById("resBaths");
const elAge          = document.getElementById("resAge");
const elScoreFill    = document.getElementById("scoreBarFill");
const elScoreVal     = document.getElementById("scoreVal");

// ──────────────────────────────────────────────
// Location score slider live update
// ──────────────────────────────────────────────
const slider     = document.getElementById("locationScore");
const sliderDisp = document.getElementById("scoreDisplay");

slider.addEventListener("input", () => {
  sliderDisp.textContent = slider.value;
});

// ──────────────────────────────────────────────
// Form submit
// ──────────────────────────────────────────────
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  clearError();
  setLoading(true);

  const payload = {
    area:           Number(form.area.value),
    bedrooms:       Number(form.bedrooms.value),
    bathrooms:      Number(form.bathrooms.value),
    floors:         Number(form.floors.value),
    year_built:     Number(form.year_built.value),
    garage:         Number(form.garage.value),
    location_score: Number(slider.value),
  };

  try {
    const res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json();

    if (!res.ok || !data.success) {
      showError(data.error || "Prediction failed. Please try again.");
      return;
    }

    displayResult(data, payload);

  } catch (err) {
    showError("Cannot reach the prediction server. Make sure the Flask backend is running on port 5000.");
  } finally {
    setLoading(false);
  }
});

// ──────────────────────────────────────────────
// Display result
// ──────────────────────────────────────────────
function displayResult(data, payload) {
  placeholder.style.display   = "none";
  resultContent.style.display = "block";
  resultContent.classList.remove("visible");
  void resultContent.offsetWidth; // reflow to retrigger animation
  resultContent.classList.add("visible");

  elPrice.textContent     = data.price.formatted;
  elRangeLow.textContent  = data.price.range_low;
  elRangeHigh.textContent = data.price.range_high;
  elCategory.textContent  = data.category;

  elArea.textContent  = `${payload.area.toLocaleString()} sq ft`;
  elBeds.textContent  = `${payload.bedrooms} BR / ${payload.bathrooms} BA`;
  elBaths.textContent = `${payload.floors} Floor${payload.floors > 1 ? "s" : ""}`;
  elAge.textContent = `${new Date().getFullYear() - payload.year_built} years old`;

  // Location score bar (0–10 → 0–100%)
  const pct = (payload.location_score / 10) * 100;
  elScoreFill.style.width = "0%";
  elScoreVal.textContent  = `${payload.location_score}/10`;
  setTimeout(() => { elScoreFill.style.width = `${pct}%`; }, 50);
}

// ──────────────────────────────────────────────
// Helpers
// ──────────────────────────────────────────────
function setLoading(on) {
  btnPredict.classList.toggle("loading", on);
  btnPredict.disabled = on;
}

function showError(msg) {
  errorMsg.textContent = "⚠ " + msg;
  errorMsg.classList.add("visible");
}

function clearError() {
  errorMsg.classList.remove("visible");
  errorMsg.textContent = "";
}

// ──────────────────────────────────────────────
// Set default year_built to 10 years ago
// ──────────────────────────────────────────────
document.getElementById("year_built").value = 2014;
