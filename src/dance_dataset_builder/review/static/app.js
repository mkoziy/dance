// ── Pose skeleton ──────────────────────────────────────────
const SKELETON_LINES = [
  [0, 11], [0, 12],           // head to shoulders
  [11, 12],                   // shoulders
  [11, 13], [13, 15],         // left arm
  [12, 14], [14, 16],         // right arm
  [11, 23], [12, 24],         // torso sides
  [23, 24],                   // hips
  [23, 25], [25, 27],         // left leg
  [24, 26], [26, 28],         // right leg
];

// Landmark indices to render (skip dense face mesh)
const BODY_LANDMARKS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

// [r, g, b] by landmark role
function jointRgb(idx) {
  if (idx === 0) return [122, 114, 104];        // head – muted
  if ([11, 12, 23, 24].includes(idx)) return [217, 79, 48];   // core – accent coral
  if ([13, 14, 15, 16].includes(idx)) return [58, 170, 133];  // arms – teal
  return [155, 114, 207];                        // legs – purple
}

const TRAIL_LENGTH = 6;

// ── Mel colormap ───────────────────────────────────────────
// dark navy → teal → gold, viridis-like
function lerp(a, b, t) { return Math.round(a + (b - a) * t); }

function melColor(intensity) {
  const t = intensity / 255;
  let r, g, b;
  if (t < 0.33) {
    const s = t / 0.33;
    r = lerp(13, 26, s);
    g = lerp(27, 107, s);
    b = lerp(53, 138, s);
  } else if (t < 0.66) {
    const s = (t - 0.33) / 0.33;
    r = lerp(26, 61, s);
    g = lerp(107, 196, s);
    b = lerp(138, 165, s);
  } else {
    const s = (t - 0.66) / 0.34;
    r = lerp(61, 253, s);
    g = lerp(196, 231, s);
    b = lerp(165, 37, s);
  }
  return `rgb(${r},${g},${b})`;
}

// ── State ──────────────────────────────────────────────────
const state = {
  items: [],
  index: -1,
  detail: null,
  animationFrame: null,
  poseFrameIndex: 0,
  poseTrail: [],
};

const queueCount       = document.querySelector("#queue-count");
const currentPosition  = document.querySelector("#current-position");
const audioPlayer      = document.querySelector("#audio-player");
const metadataList     = document.querySelector("#metadata-list");
const poseCanvas       = document.querySelector("#pose-canvas");
const melCanvas        = document.querySelector("#mel-canvas");
const poseError        = document.querySelector("#pose-error");
const melError         = document.querySelector("#mel-error");

// ── Data fetching ──────────────────────────────────────────
async function fetchQueue() {
  const response = await fetch("/api/segments");
  const payload = await response.json();
  state.items = payload.items;
  state.index = payload.items.length > 0 ? 0 : -1;
  queueCount.textContent = `${payload.total} segments`;
  await loadCurrentSegment();
}

async function loadCurrentSegment() {
  cancelAnimationFrame(state.animationFrame);
  state.poseFrameIndex = 0;
  state.poseTrail = [];

  if (state.index < 0 || state.index >= state.items.length) {
    currentPosition.textContent = "—";
    metadataList.innerHTML = "";
    poseError.textContent = "";
    melError.textContent = "";
    return;
  }

  const selected = state.items[state.index];
  currentPosition.textContent = `${state.index + 1} / ${state.items.length}`;

  const response = await fetch(`/api/segments/${selected.record.segment_id}`);
  state.detail = await response.json();

  renderMetadata(state.detail.record);
  renderAudio(state.detail.audio);
  renderMel(state.detail.assets.mel);
  renderPose(state.detail.assets.pose);
}

// ── Rendering ──────────────────────────────────────────────
function renderMetadata(record) {
  const fields = {
    segment_id: record.segment_id,
    video_id:   record.video_id,
    split:      record.split || "unassigned",
    cluster_id: record.cluster_id ?? "unassigned",
    bpm:        record.bpm,
    time_start: record.time_start,
    time_end:   record.time_end,
  };

  metadataList.innerHTML = "";
  for (const [key, value] of Object.entries(fields)) {
    const dt = document.createElement("dt");
    dt.textContent = key;
    const dd = document.createElement("dd");
    dd.textContent = String(value);
    metadataList.append(dt, dd);
  }
}

function renderAudio(audio) {
  audioPlayer.src = audio.url;
  audioPlayer.currentTime = 0;
  const duration = audio.time_end - audio.time_start;
  audioPlayer.onloadedmetadata = () => {
    audioPlayer.currentTime = audio.time_start;
  };
  audioPlayer.ontimeupdate = () => {
    if (audioPlayer.currentTime >= audio.time_end || audioPlayer.currentTime >= audio.time_start + duration) {
      audioPlayer.pause();
    }
  };
}

function renderMel(mel) {
  const ctx = melCanvas.getContext("2d");
  ctx.clearRect(0, 0, melCanvas.width, melCanvas.height);
  melError.textContent = mel.error || "";
  if (mel.error || !mel.values) return;

  const rows = mel.values.length;
  const cols = mel.values[0]?.length || 0;
  const cellWidth  = melCanvas.width  / Math.max(cols, 1);
  const cellHeight = melCanvas.height / Math.max(rows, 1);

  const flattened = mel.values.flat();
  const max = Math.max(...flattened, 1);

  mel.values.forEach((row, y) => {
    row.forEach((value, x) => {
      const intensity = Math.max(0, Math.min(255, Math.round((value / max) * 255)));
      ctx.fillStyle = melColor(intensity);
      ctx.fillRect(x * cellWidth, y * cellHeight, Math.ceil(cellWidth), Math.ceil(cellHeight));
    });
  });
}

// ── Pose rendering ─────────────────────────────────────────
function projectLandmark(lm, canvas) {
  return {
    x: canvas.width  * 0.5 + lm[0] * 60,
    y: canvas.height * 0.7 + lm[1] * 60,
  };
}

function drawPoseFrame(ctx, frame, canvas, alpha) {
  // Skeleton lines
  ctx.lineWidth = 2;
  for (const [a, b] of SKELETON_LINES) {
    if (!frame[a] || !frame[b]) continue;
    const pa = projectLandmark(frame[a], canvas);
    const pb = projectLandmark(frame[b], canvas);
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.strokeStyle = `rgba(180, 172, 160, ${alpha * 0.9})`;
    ctx.stroke();
  }

  // Joints
  for (const idx of BODY_LANDMARKS) {
    if (!frame[idx]) continue;
    const p = projectLandmark(frame[idx], canvas);
    const [r, g, b] = jointRgb(idx);
    const radius = (idx === 0 || [11, 12, 23, 24].includes(idx)) ? 5 : 4;
    ctx.beginPath();
    ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha})`;
    ctx.fill();
  }
}

function renderPose(pose) {
  const ctx = poseCanvas.getContext("2d");
  ctx.clearRect(0, 0, poseCanvas.width, poseCanvas.height);
  poseError.textContent = pose.error || "";
  if (pose.error || !pose.frames || pose.frames.length === 0) return;

  const drawFrame = () => {
    const frame = pose.frames[state.poseFrameIndex];

    // Update trail buffer
    state.poseTrail.unshift(frame);
    if (state.poseTrail.length > TRAIL_LENGTH) state.poseTrail.pop();

    // Clear
    ctx.clearRect(0, 0, poseCanvas.width, poseCanvas.height);
    ctx.fillStyle = "#ede9e0";
    ctx.fillRect(0, 0, poseCanvas.width, poseCanvas.height);

    // Draw trail (oldest first, lowest alpha)
    for (let t = state.poseTrail.length - 1; t >= 1; t--) {
      const alpha = ((TRAIL_LENGTH - t) / TRAIL_LENGTH) * 0.18;
      drawPoseFrame(ctx, state.poseTrail[t], poseCanvas, alpha);
    }

    // Draw current frame at full opacity
    drawPoseFrame(ctx, frame, poseCanvas, 1.0);

    state.poseFrameIndex = (state.poseFrameIndex + 1) % pose.frames.length;
    state.animationFrame = requestAnimationFrame(drawFrame);
  };

  drawFrame();
}

// ── Navigation ─────────────────────────────────────────────
function move(delta) {
  if (state.items.length === 0) return;
  state.index = (state.index + delta + state.items.length) % state.items.length;
  loadCurrentSegment();
}

function randomSegment() {
  if (state.items.length === 0) return;
  state.index = Math.floor(Math.random() * state.items.length);
  loadCurrentSegment();
}

document.querySelector("#prev-button").addEventListener("click", () => move(-1));
document.querySelector("#next-button").addEventListener("click", () => move(1));
document.querySelector("#random-button").addEventListener("click", randomSegment);

window.addEventListener("keydown", (event) => {
  if (event.target.tagName === "INPUT" || event.target.tagName === "TEXTAREA") return;
  if (event.key === "ArrowRight") move(1);
  if (event.key === "ArrowLeft")  move(-1);
  if (event.key.toLowerCase() === "r") randomSegment();
});

fetchQueue();
