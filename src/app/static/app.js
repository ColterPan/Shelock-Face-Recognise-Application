const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const captureBtn = document.getElementById("captureBtn");
const uploadInput = document.getElementById("uploadInput");
const statusEl = document.getElementById("status");
const resultsSection = document.getElementById("resultsSection");
const queryPreview = document.getElementById("queryPreview");
const matchSummary = document.getElementById("matchSummary");
const matchGrid = document.getElementById("matchGrid");

async function startWebcam() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
  } catch (err) {
    setStatus(`Webcam unavailable: ${err.message}`, "error");
  }
}

function setStatus(message, kind) {
  statusEl.textContent = message;
  statusEl.hidden = !message;
  statusEl.className = kind ? `status ${kind}` : "status";
}

function renderMatches(matches) {
  matchGrid.innerHTML = "";
  for (const match of matches) {
    const card = document.createElement("a");
    card.href = match.source_page_url ?? match.image_url;
    card.target = "_blank";
    card.rel = "noopener noreferrer";
    card.className = "match-card";

    const img = document.createElement("img");
    img.src = match.image_url;
    img.alt = "Matched photo";
    img.loading = "lazy";

    const confidence = document.createElement("div");
    confidence.className = "confidence";
    confidence.textContent = `${match.confidence_percent.toFixed(1)}% match`;

    card.appendChild(img);
    card.appendChild(confidence);
    matchGrid.appendChild(card);
  }
}

async function runSearch(blob) {
  resultsSection.hidden = false;
  queryPreview.src = URL.createObjectURL(blob);
  matchGrid.innerHTML = "";
  matchSummary.textContent = "";
  setStatus("Searching… this can take a little while.", "loading");

  const formData = new FormData();
  formData.append("image", blob, "capture.jpg");

  try {
    const response = await fetch("/api/search", { method: "POST", body: formData });
    const data = await response.json();

    if (!response.ok) {
      setStatus(data.detail ?? "Search failed.", "error");
      return;
    }

    setStatus("", null);
    matchSummary.textContent =
      data.match_count > 0
        ? `Found ${data.match_count} match${data.match_count === 1 ? "" : "es"}.`
        : "No confident matches found.";
    renderMatches(data.matches);
  } catch (err) {
    setStatus(`Search failed: ${err.message}`, "error");
  }
}

captureBtn.addEventListener("click", () => {
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((blob) => runSearch(blob), "image/jpeg", 0.92);
});

uploadInput.addEventListener("change", () => {
  const file = uploadInput.files[0];
  if (file) runSearch(file);
});

startWebcam();
