/* ── EuroSAT Classifier — main.js ─────────────────────────────────────────── */

const uploadArea   = document.getElementById("uploadArea");
const fileInput    = document.getElementById("fileInput");
const previewBox   = document.getElementById("previewBox");
const previewImg   = document.getElementById("previewImg");
const previewMeta  = document.getElementById("previewMeta");
const classifyRow  = document.getElementById("classifyRow");
const classifyBtn  = document.getElementById("classifyBtn");
const loadingBox   = document.getElementById("loadingBox");
const errorBox     = document.getElementById("errorBox");
const errorMsg     = document.getElementById("errorMsg");
const resultCard   = document.getElementById("resultCard");

let selectedFile = null;

// ── Drag & Drop ───────────────────────────────────────────────────────────────
uploadArea.addEventListener("dragover", e => {
  e.preventDefault();
  uploadArea.classList.add("drag-over");
});
uploadArea.addEventListener("dragleave", () => uploadArea.classList.remove("drag-over"));
uploadArea.addEventListener("drop", e => {
  e.preventDefault();
  uploadArea.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});
uploadArea.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

// ── File Handler ──────────────────────────────────────────────────────────────
function handleFile(file) {
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src = e.target.result;
    previewMeta.innerHTML = `
      <b>${file.name}</b><br>
      Size: ${(file.size / 1024).toFixed(1)} KB<br>
      Type: ${file.type || "image"}
    `;
    previewBox.style.display = "flex";
    classifyRow.style.display  = "block";
    resultCard.style.display   = "none";
    errorBox.style.display     = "none";
  };
  reader.readAsDataURL(file);
}

// ── Classify ──────────────────────────────────────────────────────────────────
async function classifyImage() {
  if (!selectedFile) return;

  classifyBtn.disabled  = true;
  loadingBox.style.display = "flex";
  resultCard.style.display = "none";
  errorBox.style.display   = "none";

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    const res  = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok || data.error) throw new Error(data.error || "Prediction failed.");

    renderResult(data);
  } catch (err) {
    errorMsg.textContent       = err.message;
    errorBox.style.display     = "flex";
  } finally {
    loadingBox.style.display = "none";
    classifyBtn.disabled     = false;
  }
}

// ── Render Result ─────────────────────────────────────────────────────────────
function renderResult(data) {
  document.getElementById("resultBadge").style.background = data.color;
  document.getElementById("resultClass").textContent       = data.prediction;
  document.getElementById("resultDesc").textContent        = data.description;
  document.getElementById("confValue").textContent         = `${data.confidence}%`;

  // Confidence ring
  const circumference = 213.6;
  const offset = circumference - (data.confidence / 100) * circumference;
  const ring   = document.getElementById("ringFg");
  ring.style.strokeDashoffset = offset;
  ring.style.stroke           = data.color;

  // Breakdown bars
  const list = document.getElementById("breakdownList");
  list.innerHTML = "";
  data.breakdown.forEach(item => {
    const div = document.createElement("div");
    div.className = "breakdown-item";
    div.innerHTML = `
      <div class="b-label">${item.class}</div>
      <div class="b-bar-wrap">
        <div class="b-bar" style="width:0%;background:${item.color}" data-pct="${item.probability}"></div>
      </div>
      <div class="b-pct">${item.probability}%</div>
    `;
    list.appendChild(div);
  });

  resultCard.style.display = "block";

  // Animate bars after paint
  requestAnimationFrame(() => {
    document.querySelectorAll(".b-bar").forEach(bar => {
      bar.style.width = bar.dataset.pct + "%";
    });
  });

  resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ── Reset ─────────────────────────────────────────────────────────────────────
function resetClassifier() {
  selectedFile              = null;
  fileInput.value           = "";
  previewBox.style.display  = "none";
  classifyRow.style.display = "none";
  resultCard.style.display  = "none";
  errorBox.style.display    = "none";
  uploadArea.scrollIntoView({ behavior: "smooth" });
}

// ── Populate Class Cards ──────────────────────────────────────────────────────
async function loadClasses() {
  try {
    const res  = await fetch("/classes");
    const data = await res.json();
    const grid = document.getElementById("classGrid");
    grid.innerHTML = data.map(cls => `
      <div class="class-card">
        <div class="class-dot" style="background:${cls.color}"></div>
        <div class="class-name">${cls.name}</div>
        <div class="class-text">${cls.description}</div>
      </div>
    `).join("");
  } catch {
    // Fallback static cards if API unavailable
    document.getElementById("classGrid").innerHTML = "<p style='color:var(--text-muted)'>Start the Flask server to load class information.</p>";
  }
}

loadClasses();
