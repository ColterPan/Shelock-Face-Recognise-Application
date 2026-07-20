const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const captureBtn = document.getElementById("captureBtn");
const uploadInput = document.getElementById("uploadInput");
const resultEl = document.getElementById("result");

async function startWebcam() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
  } catch (err) {
    resultEl.textContent = `Webcam unavailable: ${err.message}`;
  }
}

function showResult(data) {
  resultEl.textContent = JSON.stringify(data, null, 2);
}

async function submitBlob(blob) {
  const formData = new FormData();
  formData.append("image", blob, "capture.jpg");

  try {
    const response = await fetch("/api/capture", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) {
      showResult({ error: data.detail ?? "Unknown error" });
      return;
    }
    showResult(data);
  } catch (err) {
    showResult({ error: err.message });
  }
}

captureBtn.addEventListener("click", () => {
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((blob) => submitBlob(blob), "image/jpeg", 0.92);
});

uploadInput.addEventListener("change", () => {
  const file = uploadInput.files[0];
  if (file) submitBlob(file);
});

startWebcam();
