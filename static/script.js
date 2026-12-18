"use strict";

const byId = (id) => document.getElementById(id);
const stage = byId("scanner-stage");
const picker = byId("file-input");
const preview = byId("preview-img");
const video = byId("webcam-video");
const placeholder = byId("upload-placeholder");
const uploadTab = byId("tab-upload");
const cameraTab = byId("tab-webcam");
const analyze = byId("analyze-btn");
const ageText = document.createTextNode("--");
byId("age-value").firstChild.replaceWith(ageText);

let mode = "upload";
let selected = null;
let previewUrl = null;
let stream = null;
let cameraRequest = 0;
let pending = null;

function status(message) {
  byId("console-log").firstElementChild.textContent = message;
}

function updateButton() {
  analyze.disabled = Boolean(pending) || (mode === "upload" ? !selected : !video.videoWidth || !stream);
}

function clearResult() {
  if (pending) pending.abort();
  pending = null;
  stage.classList.remove("scanning");
  ageText.data = "--";
  byId("exact-age-sub").textContent = "Model estimate: --";
  byId("analysis-input").textContent = "Awaiting input";
  byId("latency-val").textContent = "-- ms";
}

function clearUpload() {
  selected = null;
  picker.value = "";
  preview.classList.remove("visible");
  preview.removeAttribute("src");
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
}

function stopCamera() {
  cameraRequest++;
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
  video.classList.remove("visible");
}

function setMode(next) {
  mode = next;
  clearResult();
  clearUpload();
  stopCamera();
  stage.classList.remove("dragover");
  placeholder.hidden = next === "camera";
  uploadTab.classList.toggle("active", next === "upload");
  cameraTab.classList.toggle("active", next === "camera");
  uploadTab.setAttribute("aria-pressed", String(next === "upload"));
  cameraTab.setAttribute("aria-pressed", String(next === "camera"));
  if (next === "upload") {
    stage.setAttribute("role", "button");
    stage.setAttribute("aria-label", "Choose a portrait image");
    stage.tabIndex = 0;
  } else {
    stage.removeAttribute("role");
    stage.removeAttribute("aria-label");
    stage.removeAttribute("tabindex");
  }
  updateButton();
}

function selectFile(file) {
  if (!file || mode !== "upload") return;
  clearResult();
  clearUpload();
  placeholder.hidden = false;
  if (file.size === 0 || file.size > 10 * 1024 * 1024) {
    status("Choose a non-empty image no larger than 10 MB.");
  } else {
    selected = file;
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.classList.add("visible");
    placeholder.hidden = true;
    status("Portrait selected. Click Estimate Age.");
  }
  updateButton();
}

preview.addEventListener("error", () => {
  if (!selected) return;
  clearResult();
  clearUpload();
  placeholder.hidden = false;
  status("This image could not be opened. Choose a valid JPG, PNG or WebP.");
  updateButton();
});

stage.addEventListener("click", (event) => {
  if (mode === "upload" && event.target !== picker) picker.click();
});
stage.addEventListener("keydown", (event) => {
  if (mode === "upload" && ["Enter", " "].includes(event.key)) {
    event.preventDefault();
    picker.click();
  }
});
picker.addEventListener("change", () => selectFile(picker.files[0]));
stage.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (mode === "upload") stage.classList.add("dragover");
});
stage.addEventListener("dragleave", () => stage.classList.remove("dragover"));
stage.addEventListener("drop", (event) => {
  event.preventDefault();
  stage.classList.remove("dragover");
  selectFile(event.dataTransfer.files[0]);
});

uploadTab.addEventListener("click", () => {
  if (mode !== "upload") setMode("upload");
  status("Choose a portrait image.");
});
byId("reset-btn").addEventListener("click", () => {
  setMode("upload");
  status("Choose a new portrait image.");
});

cameraTab.addEventListener("click", async () => {
  if (mode === "camera" && stream) return;
  setMode("camera");
  const request = cameraRequest;
  status("Requesting camera access…");
  if (!navigator.mediaDevices?.getUserMedia) {
    status("Camera access requires a browser that supports it on HTTPS or localhost.");
    return;
  }
  try {
    const nextStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
    if (request !== cameraRequest) {
      nextStream.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = nextStream;
    for (const track of stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (request !== cameraRequest) return;
        clearResult();
        stopCamera();
        status("Camera disconnected. Reopen Live Camera or upload a portrait.");
        updateButton();
      }, { once: true });
    }
    video.srcObject = stream;
    video.classList.add("visible");
    await video.play();
    if (request !== cameraRequest) return;
    status("Face the camera and click Estimate Age to send one frame.");
    updateButton();
  } catch {
    if (request !== cameraRequest) return;
    stopCamera();
    status("Camera could not start. Check permission or upload a portrait instead.");
    updateButton();
  }
});
video.addEventListener("loadeddata", updateButton);
window.addEventListener("pagehide", stopCamera);

function cameraFrame() {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
}

analyze.addEventListener("click", async () => {
  if (analyze.disabled) return;
  clearResult();
  const request = new AbortController();
  pending = request;
  stage.classList.add("scanning");
  status("Estimating age…");
  updateButton();
  try {
    const image = mode === "upload" ? selected : await cameraFrame();
    if (pending !== request) return;
    if (!image) throw new Error("No image is available.");
    const form = new FormData();
    form.append("file", image, image.name || "camera.jpg");
    const response = await fetch("/predict", { method: "POST", body: form, signal: request.signal });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Could not analyze this image.");
    if (!Number.isFinite(data.age) || !Number.isInteger(data.predicted_age)) throw new Error("No valid age estimate returned.");
    if (pending !== request) return;
    ageText.data = String(data.predicted_age);
    byId("exact-age-sub").textContent = `Model estimate: ${data.age.toFixed(1)} years`;
    byId("analysis-input").textContent = data.image_mode === "face" ? "Face crop" : "Full image";
    byId("latency-val").textContent = `${data.inference_ms} ms`;
    status("Age is estimated from appearance, not verified.");
  } catch (error) {
    if (pending === request) status(error.message || "Could not analyze this image.");
  } finally {
    if (pending === request) {
      pending = null;
      stage.classList.remove("scanning");
      updateButton();
    }
  }
});

async function checkApi() {
  const text = byId("api-status-text");
  const dot = byId("api-status-dot");
  try {
    const response = await fetch("/health", { cache: "no-store" });
    if (!response.ok) throw new Error("Health request failed");
    const health = await response.json();
    text.textContent = health.model_loaded ? "MODEL READY"
      : health.model_status === "load_error" ? "MODEL LOAD ERROR" : "MODEL MISSING";
    if (!health.model_loaded) dot.style.backgroundColor = "#f5c369";
  } catch {
    text.textContent = "API UNAVAILABLE";
    dot.style.backgroundColor = "#f87171";
  }
}

const londonTime = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Europe/London", hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
});
function updateClock() {
  const time = londonTime.format(new Date());
  const [hours, minutes, seconds] = time.split(":").map(Number);
  byId("london-clock").textContent = `LDN ${time} UK`;
  byId("bigben-hour").setAttribute("transform", `rotate(${(hours % 12) * 30 + minutes / 2} 75 163)`);
  byId("bigben-min").setAttribute("transform", `rotate(${minutes * 6 + seconds / 10 - 90} 75 163)`);
}

setMode("upload");
checkApi();
updateClock();
setInterval(updateClock, 1000);
