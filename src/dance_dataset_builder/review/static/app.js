// ── Pose skeleton ──────────────────────────────────────────
const SKELETON_LINES = [
  [0, 11], [0, 12],
  [11, 12],
  [11, 13], [13, 15],
  [12, 14], [14, 16],
  [11, 23], [12, 24],
  [23, 24],
  [23, 25], [25, 27],
  [24, 26], [26, 28],
];

const BODY_LANDMARKS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
const TRAIL_LENGTH = 6;
const AUDIO_SEEK_TOLERANCE_SECONDS = 0.15;
const WORLD_TRAVEL_TARGET_CANVAS_FRACTION = 0.22;
const WORLD_TRAVEL_MAX_SCALE = 3000;
const WORLD_TRAVEL_MIN_DELTA = 1e-6;

function jointRgb(idx) {
  if (idx === 0) return [122, 114, 104];
  if ([11, 12, 23, 24].includes(idx)) return [217, 79, 48];
  if ([13, 14, 15, 16].includes(idx)) return [58, 170, 133];
  return [155, 114, 207];
}

function lerp(a, b, t) {
  return Math.round(a + (b - a) * t);
}

function melColor(intensity) {
  const t = intensity / 255;
  let r;
  let g;
  let b;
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

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function computeTrajectoryScale(trajectory, canvas) {
  if (!trajectory?.hip_midpoints_xyz?.length || !canvas) return 1;

  const origin = trajectory.hip_midpoints_xyz[0];
  let maxAbsDelta = 0;
  for (const point of trajectory.hip_midpoints_xyz) {
    maxAbsDelta = Math.max(
      maxAbsDelta,
      Math.abs(point[0] - origin[0]),
      Math.abs(point[1] - origin[1]),
    );
  }

  if (maxAbsDelta <= WORLD_TRAVEL_MIN_DELTA) return 1;

  // MediaPipe world-landmark hip deltas are often tiny; scale them to a readable
  // canvas travel range without changing the underlying pose shape.
  const targetPixels = Math.min(canvas.width, canvas.height) * WORLD_TRAVEL_TARGET_CANVAS_FRACTION;
  const targetUnits = targetPixels / 60;
  return clamp(targetUnits / maxAbsDelta, 1, WORLD_TRAVEL_MAX_SCALE);
}

function computeTrajectoryCenter(trajectory) {
  if (!trajectory?.hip_midpoints_xyz?.length) return [0, 0];

  let minX = trajectory.hip_midpoints_xyz[0][0];
  let maxX = trajectory.hip_midpoints_xyz[0][0];
  let minY = trajectory.hip_midpoints_xyz[0][1];
  let maxY = trajectory.hip_midpoints_xyz[0][1];

  for (const point of trajectory.hip_midpoints_xyz) {
    minX = Math.min(minX, point[0]);
    maxX = Math.max(maxX, point[0]);
    minY = Math.min(minY, point[1]);
    maxY = Math.max(maxY, point[1]);
  }

  return [(minX + maxX) * 0.5, (minY + maxY) * 0.5];
}

function computeWorldTravelViewport(pose, trajectory) {
  if (!pose?.frames?.length) return { dx: 0, dy: 0 };

  const center = computeTrajectoryCenter(trajectory);
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  for (let frameIndex = 0; frameIndex < pose.frames.length; frameIndex += 1) {
    const frame = pose.frames[frameIndex];
    const waypoint = trajectory?.hip_midpoints_xyz?.[Math.min(frameIndex, trajectory.hip_midpoints_xyz.length - 1)];
    const offsetX = waypoint ? (waypoint[0] - center[0]) : 0;
    const offsetY = waypoint ? (waypoint[1] - center[1]) : 0;

    for (const idx of BODY_LANDMARKS) {
      if (!frame[idx]) continue;
      const x = frame[idx][0] + offsetX;
      const y = frame[idx][1] + offsetY;
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
    }
  }

  if (!Number.isFinite(minX) || !Number.isFinite(minY)) {
    return { dx: 0, dy: 0 };
  }

  return {
    dx: -((minX + maxX) * 0.5),
    dy: -((minY + maxY) * 0.5),
  };
}

function formatClock(seconds) {
  const safe = Math.max(0, seconds || 0);
  const minutes = Math.floor(safe / 60);
  const remainder = safe - minutes * 60;
  return `${minutes}:${remainder.toFixed(3).padStart(6, "0")}`;
}

function projectLandmark(lm, canvas, dx = 0, dy = 0) {
  const baseY = state.viewMode === 'world_travel' ? canvas.height * 0.45 : canvas.height * 0.7;
  return {
    x: canvas.width * 0.5 + (lm[0] + dx) * 60,
    y: baseY + (lm[1] + dy) * 60,
  };
}

function drawPoseFrame(ctx, frame, canvas, alpha, dx = 0, dy = 0) {
  ctx.lineWidth = 2;
  for (const [a, b] of SKELETON_LINES) {
    if (!frame[a] || !frame[b]) continue;
    const pa = projectLandmark(frame[a], canvas, dx, dy);
    const pb = projectLandmark(frame[b], canvas, dx, dy);
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.strokeStyle = `rgba(180, 172, 160, ${alpha * 0.9})`;
    ctx.stroke();
  }

  const applyDepth = state.viewMode === 'world_travel';
  for (const idx of BODY_LANDMARKS) {
    if (!frame[idx]) continue;
    const point = projectLandmark(frame[idx], canvas, dx, dy);
    const [r, g, b] = jointRgb(idx);
    const baseRadius = idx === 0 || [11, 12, 23, 24].includes(idx) ? 5 : 4;
    const depthScale = applyDepth ? clamp(1.0 - frame[idx][2] * 0.3, 0.5, 1.5) : 1.0;
    ctx.beginPath();
    ctx.arc(point.x, point.y, baseRadius * depthScale, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha})`;
    ctx.fill();
  }
}

function getWorldOffset(frameIndex) {
  const trajectory = state.detail?.assets?.trajectory;
  const pose = state.detail?.assets?.pose;
  if (state.viewMode !== 'world_travel' || !trajectory?.available || !trajectory.hip_midpoints_xyz) {
    return { dx: 0, dy: 0 };
  }
  const idx = clamp(frameIndex, 0, trajectory.hip_midpoints_xyz.length - 1);
  const current = trajectory.hip_midpoints_xyz[idx];
  const center = computeTrajectoryCenter(trajectory);
  const viewport = computeWorldTravelViewport(pose, trajectory);
  const scale = computeTrajectoryScale(trajectory, poseCanvas);
  return {
    dx: ((current[0] - center[0]) * scale) + viewport.dx,
    dy: ((current[1] - center[1]) * scale) + viewport.dy,
  };
}

const state = {
  items: [],
  index: -1,
  detail: null,
  loadError: "",
  videoIds: [],
  videoChannels: {},
  channelFilter: null,
  queueMode: "segments",
  evalSplit: "val",
  poseSource: "prediction",
  viewMode: 'world_travel',
  playback: {
    currentTime: 0,
    duration: 0,
    isPlaying: false,
    playbackRate: 1,
    useContextAudio: false,
    animationFrame: null,
    startedAtMs: 0,
    startedTime: 0,
    suppressAudioEvents: false,
    pendingAudioPlay: false,
  },
};

const queueCount = document.querySelector("#queue-count");
const currentPosition = document.querySelector("#current-position");
const metadataList = document.querySelector("#metadata-list");
const audioPlayer = document.querySelector("#audio-player");
const poseCanvas = document.querySelector("#pose-canvas");
const melCanvas = document.querySelector("#mel-canvas");
const poseError = document.querySelector("#pose-error");
const melError = document.querySelector("#mel-error");
const playPauseButton = document.querySelector("#play-pause-button");
const stepBackwardButton = document.querySelector("#step-backward-button");
const stepForwardButton = document.querySelector("#step-forward-button");
const playbackRateSelect = document.querySelector("#playback-rate-select");
const contextAudioToggle = document.querySelector("#context-audio-toggle");
const timelineSlider = document.querySelector("#timeline-slider");
const currentTimeLabel = document.querySelector("#current-time-label");
const durationLabel = document.querySelector("#duration-label");
const playbackStatusLabel = document.querySelector("#playback-status-label");
const videoSearchInput = document.querySelector("#video-search-input");
const videoJumpSelect = document.querySelector("#video-jump-select");
const segmentModeButton = document.querySelector("#segment-mode-button");
const evalModeButton = document.querySelector("#eval-mode-button");
const evalSplitSelect = document.querySelector("#eval-split-select");
const poseSourceSelect = document.querySelector("#pose-source-select");
const viewModeToggle = document.querySelector("#view-mode-toggle");
const viewModeLabel = document.querySelector("#view-mode-label");
const channelFilterEl = document.querySelector("#channel-filter");

function isEvalMode() {
  return state.detail?.inspection?.mode === "baseline_eval" || state.queueMode === "baseline_eval";
}

function withSuppressedAudioEvents(callback) {
  state.playback.suppressAudioEvents = true;
  try {
    callback();
  } finally {
    state.playback.suppressAudioEvents = false;
  }
}

function cancelPlaybackLoop() {
  if (state.playback.animationFrame !== null) {
    cancelAnimationFrame(state.playback.animationFrame);
    state.playback.animationFrame = null;
  }
}

function getSegmentDuration() {
  return Math.max(0, state.playback.duration || 0);
}

function getActiveAudioSource() {
  if (!state.detail) return "";
  return state.playback.useContextAudio ? state.detail.audio.context_url : state.detail.audio.clip_url;
}

function getAudioElementTime(segmentTime) {
  if (!state.detail) return 0;
  if (state.playback.useContextAudio) {
    return state.detail.audio.time_start + segmentTime;
  }
  return segmentTime;
}

function getSegmentTimeFromAudio(audioTime) {
  if (!state.detail) return 0;
  if (state.playback.useContextAudio) {
    return audioTime - state.detail.audio.time_start;
  }
  return audioTime;
}

function syncAudioTime({ force = false } = {}) {
  if (!audioPlayer.src) return;
  const targetTime = getAudioElementTime(state.playback.currentTime);
  if (!Number.isFinite(targetTime)) return;

  if (audioPlayer.readyState < 1) {
    audioPlayer.dataset.pendingTime = String(targetTime);
    return;
  }

  if (force || Math.abs(audioPlayer.currentTime - targetTime) > AUDIO_SEEK_TOLERANCE_SECONDS) {
    withSuppressedAudioEvents(() => {
      audioPlayer.currentTime = targetTime;
    });
  }
}

function syncAudioPlaybackState() {
  audioPlayer.playbackRate = state.playback.playbackRate;
  syncAudioTime({ force: true });

  if (state.playback.isPlaying) {
    state.playback.pendingAudioPlay = true;
    const promise = audioPlayer.play();
    if (promise && typeof promise.catch === "function") {
      promise.catch(() => {
        state.playback.pendingAudioPlay = false;
      });
    }
  } else {
    state.playback.pendingAudioPlay = false;
    withSuppressedAudioEvents(() => {
      audioPlayer.pause();
    });
  }
}

function refreshAudioSource() {
  const nextSource = getActiveAudioSource();
  if (!nextSource) {
    withSuppressedAudioEvents(() => {
      audioPlayer.pause();
      audioPlayer.removeAttribute("src");
      audioPlayer.load();
    });
    return;
  }

  if (audioPlayer.getAttribute("src") !== nextSource) {
    withSuppressedAudioEvents(() => {
      audioPlayer.pause();
      audioPlayer.src = nextSource;
      audioPlayer.load();
    });
  }

  syncAudioPlaybackState();
}

function getPoseFrameStepSeconds() {
  const pose = state.detail?.assets?.pose;
  if (pose?.fps && pose.fps > 0) return 1 / pose.fps;
  const frames = pose?.frames?.length || 0;
  if (frames > 0 && getSegmentDuration() > 0) {
    return getSegmentDuration() / frames;
  }
  return 1 / 30;
}

function updatePlaybackLabels() {
  const duration = getSegmentDuration();
  currentTimeLabel.textContent = formatClock(state.playback.currentTime);
  durationLabel.textContent = formatClock(duration);
  timelineSlider.max = String(duration || 1);
  timelineSlider.value = String(duration > 0 ? state.playback.currentTime : 0);
  playPauseButton.textContent = state.playback.isPlaying ? "Pause" : "Play";

  if (state.loadError) {
    playbackStatusLabel.textContent = "Load Failed";
  } else if (!state.detail) {
    playbackStatusLabel.textContent = "Idle";
  } else if (state.playback.isPlaying) {
    playbackStatusLabel.textContent = state.playback.useContextAudio ? "Playing Context" : "Playing Clip";
  } else if (state.playback.currentTime >= duration && duration > 0) {
    playbackStatusLabel.textContent = "Complete";
  } else {
    playbackStatusLabel.textContent = state.playback.useContextAudio ? "Paused Context" : "Paused Clip";
  }
}

function renderMetadata(record) {
  if (!record) {
    metadataList.innerHTML = "";
    return;
  }

  const fields = {
    segment_id: record.segment_id,
    video_id: record.video_id,
    split: record.split || "unassigned",
    cluster_id: record.cluster_id ?? "unassigned",
    bpm: record.bpm,
    time_start: record.time_start,
    time_end: record.time_end,
  };

  metadataList.innerHTML = "";
  for (const [key, value] of Object.entries(fields)) {
    const dt = document.createElement("dt");
    dt.textContent = key;
    const dd = document.createElement("dd");
    dd.textContent = String(value);
    metadataList.append(dt, dd);
  }

  const channel = state.videoChannels[record.video_id];
  if (channel) {
    const dt = document.createElement("dt");
    dt.textContent = "channel";
    const dd = document.createElement("dd");
    dd.textContent = channel;
    metadataList.append(dt, dd);
  }

  if (state.detail?.sample) {
    const sampleFields = {
      sample_id: state.detail.sample.sample_id,
      mae: state.detail.metrics?.mae,
      velocity_mae: state.detail.metrics?.velocity_mae,
      eval_split: state.detail.inspection?.split || state.evalSplit,
    };
    for (const [key, value] of Object.entries(sampleFields)) {
      const dt = document.createElement("dt");
      dt.textContent = key;
      const dd = document.createElement("dd");
      dd.textContent = String(value);
      metadataList.append(dt, dd);
    }
  }
}

function getFilteredVideoIds(query) {
  const normalizedQuery = query.trim().toLowerCase();
  if (!normalizedQuery) return state.videoIds;
  return state.videoIds.filter((videoId) => videoId.toLowerCase().includes(normalizedQuery));
}

function getFirstIndexForVideo(videoId) {
  return state.items.findIndex((item) => item.record.video_id === videoId);
}

function renderVideoJumpOptions({ preserveSelection = false } = {}) {
  const previousValue = preserveSelection ? videoJumpSelect.value : "";
  const filteredVideoIds = getFilteredVideoIds(videoSearchInput.value);
  const selectedVideoId = state.items[state.index]?.record.video_id || "";

  videoJumpSelect.innerHTML = "";

  if (filteredVideoIds.length === 0) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "No matching videos";
    option.disabled = true;
    option.selected = true;
    videoJumpSelect.append(option);
    videoJumpSelect.disabled = true;
    return filteredVideoIds;
  }

  filteredVideoIds.forEach((videoId) => {
    const option = document.createElement("option");
    option.value = videoId;
    option.textContent = videoId;
    videoJumpSelect.append(option);
  });

  videoJumpSelect.disabled = false;
  if (preserveSelection && filteredVideoIds.includes(previousValue)) {
    videoJumpSelect.value = previousValue;
  } else if (filteredVideoIds.includes(selectedVideoId)) {
    videoJumpSelect.value = selectedVideoId;
  } else {
    videoJumpSelect.selectedIndex = 0;
  }

  return filteredVideoIds;
}

async function jumpToVideo(videoId) {
  if (!videoId) return;
  const nextIndex = getFirstIndexForVideo(videoId);
  if (nextIndex < 0 || nextIndex === state.index) {
    renderVideoJumpOptions({ preserveSelection: true });
    return;
  }
  state.index = nextIndex;
  await loadCurrentSegment();
}

function renderMel() {
  const mel = state.detail?.assets?.mel;
  const ctx = melCanvas.getContext("2d");
  ctx.clearRect(0, 0, melCanvas.width, melCanvas.height);
  melError.textContent = mel?.error || "";
  const displayValues = mel?.display_values;
  if (!mel || mel.error || !displayValues) return;

  const rows = displayValues.length;
  const cols = displayValues[0]?.length || 0;
  const cellWidth = melCanvas.width / Math.max(cols, 1);
  const cellHeight = melCanvas.height / Math.max(rows, 1);

  displayValues.forEach((row, y) => {
    row.forEach((intensity, x) => {
      ctx.fillStyle = melColor(intensity);
      ctx.fillRect(
        x * cellWidth,
        (rows - 1 - y) * cellHeight,
        Math.ceil(cellWidth),
        Math.ceil(cellHeight),
      );
    });
  });

  if (!isEvalMode()) {
    const timelineDuration = Math.max(
      getSegmentDuration(),
      (mel.seconds_per_column || 0) * cols,
      1,
    );
    const playheadX = clamp((state.playback.currentTime / timelineDuration) * melCanvas.width, 0, melCanvas.width);
    ctx.beginPath();
    ctx.moveTo(playheadX, 0);
    ctx.lineTo(playheadX, melCanvas.height);
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(217, 79, 48, 0.95)";
    ctx.stroke();
  }
}

function getActivePoseAsset() {
  if (state.poseSource === "target" && state.detail?.assets?.target_pose) {
    return state.detail.assets.target_pose;
  }
  return state.detail?.assets?.pose;
}

function getPoseFrameIndex(pose) {
  const frames = pose.frames || [];
  if (frames.length === 0) return 0;

  if (pose.fps && pose.fps > 0) {
    return clamp(Math.floor(state.playback.currentTime * pose.fps), 0, frames.length - 1);
  }

  if (pose.duration && pose.duration > 0) {
    const progress = clamp(state.playback.currentTime / pose.duration, 0, 1);
    return clamp(Math.floor(progress * frames.length), 0, frames.length - 1);
  }

  return 0;
}

function renderPose() {
  const pose = getActivePoseAsset();
  const ctx = poseCanvas.getContext("2d");
  ctx.clearRect(0, 0, poseCanvas.width, poseCanvas.height);
  ctx.fillStyle = "#ede9e0";
  ctx.fillRect(0, 0, poseCanvas.width, poseCanvas.height);
  poseError.textContent = state.loadError || pose?.error || "";
  if (!pose || pose.error || !pose.frames || pose.frames.length === 0) return;

  const currentIndex = getPoseFrameIndex(pose);
  for (let offset = TRAIL_LENGTH - 1; offset >= 1; offset -= 1) {
    const trailIndex = Math.max(currentIndex - offset, 0);
    const alpha = ((TRAIL_LENGTH - offset) / TRAIL_LENGTH) * 0.18;
    const { dx, dy } = getWorldOffset(trailIndex);
    drawPoseFrame(ctx, pose.frames[trailIndex], poseCanvas, alpha, dx, dy);
  }

  const { dx, dy } = getWorldOffset(currentIndex);
  drawPoseFrame(ctx, pose.frames[currentIndex], poseCanvas, 1, dx, dy);
}

function updateViewModeUI() {
  const trajectory = state.detail?.assets?.trajectory;
  const trajectoryAvailable = trajectory?.available ?? false;
  poseSourceSelect.hidden = !isEvalMode();
  viewModeToggle.disabled = isEvalMode() || !trajectoryAvailable;
  if (state.viewMode === 'world_travel' && !trajectoryAvailable) {
    viewModeLabel.textContent = 'Body Centered (no trajectory)';
    viewModeLabel.classList.add('view-mode-label--degraded');
  } else if (state.viewMode === 'world_travel') {
    viewModeLabel.textContent = 'World Travel';
    viewModeLabel.classList.remove('view-mode-label--degraded');
  } else {
    viewModeLabel.textContent = 'Body Centered';
    viewModeLabel.classList.remove('view-mode-label--degraded');
  }
}

function renderCurrentTime() {
  updatePlaybackLabels();
  renderPose();
  renderMel();
}

function setCurrentTime(nextTime, { syncAudio = true } = {}) {
  state.playback.currentTime = clamp(nextTime, 0, getSegmentDuration());
  renderCurrentTime();
  if (syncAudio) syncAudioTime();
}

function resetPlaybackAnchor(now = performance.now()) {
  state.playback.startedAtMs = now;
  state.playback.startedTime = state.playback.currentTime;
}

function pausePlayback({ fromAudioEvent = false } = {}) {
  if (state.playback.isPlaying) {
    const elapsedSeconds =
      ((performance.now() - state.playback.startedAtMs) / 1000) * state.playback.playbackRate;
    state.playback.currentTime = clamp(state.playback.startedTime + elapsedSeconds, 0, getSegmentDuration());
  }

  state.playback.isPlaying = false;
  cancelPlaybackLoop();
  renderCurrentTime();

  if (!fromAudioEvent) {
    withSuppressedAudioEvents(() => {
      audioPlayer.pause();
    });
  }
}

function playbackTick(now) {
  if (!state.playback.isPlaying) return;

  const elapsedSeconds = ((now - state.playback.startedAtMs) / 1000) * state.playback.playbackRate;
  const nextTime = state.playback.startedTime + elapsedSeconds;
  if (nextTime >= getSegmentDuration()) {
    setCurrentTime(getSegmentDuration(), { syncAudio: true });
    pausePlayback();
    return;
  }

  setCurrentTime(nextTime, { syncAudio: true });
  state.playback.animationFrame = requestAnimationFrame(playbackTick);
}

function startPlayback({ fromAudioEvent = false } = {}) {
  if (!state.detail || getSegmentDuration() <= 0) return;
  if (state.playback.currentTime >= getSegmentDuration()) {
    state.playback.currentTime = 0;
  }

  state.playback.isPlaying = true;
  resetPlaybackAnchor();
  renderCurrentTime();

  if (!fromAudioEvent) {
    syncAudioPlaybackState();
  }

  cancelPlaybackLoop();
  state.playback.animationFrame = requestAnimationFrame(playbackTick);
}

function togglePlayback() {
  if (state.playback.isPlaying) {
    pausePlayback();
    return;
  }
  startPlayback();
}

function stepPlayback(direction) {
  pausePlayback();
  setCurrentTime(state.playback.currentTime + direction * getPoseFrameStepSeconds());
}

function initializePlayback(detail) {
  cancelPlaybackLoop();
  state.playback.currentTime = 0;
  state.playback.duration = Math.max(0, detail.audio.duration || 0);
  state.playback.isPlaying = false;
  state.playback.playbackRate = Number.parseFloat(playbackRateSelect.value) || 1;
  state.playback.useContextAudio = contextAudioToggle.checked;
  refreshAudioSource();
  renderCurrentTime();
}

async function fetchQueue() {
  const url = state.queueMode === "baseline_eval"
    ? `/api/eval-samples?split=${encodeURIComponent(state.evalSplit)}`
    : (
      state.channelFilter
        ? `/api/segments?channel=${encodeURIComponent(state.channelFilter)}`
        : "/api/segments"
    );
  const response = await fetch(url);
  const payload = await response.json();
  state.items = payload.items;
  state.videoChannels = payload.video_channels || {};
  state.videoIds = [...new Set(payload.items.map((item) => item.record.video_id))];
  state.index = payload.items.length > 0 ? 0 : -1;
  queueCount.textContent = state.queueMode === "baseline_eval"
    ? `${payload.total} eval samples`
    : `${payload.total} segments`;
  channelFilterEl.hidden = state.queueMode === "baseline_eval";
  renderVideoJumpOptions();
  await loadCurrentSegment();
}

async function loadCurrentSegment() {
  cancelPlaybackLoop();
  pausePlayback();

  if (state.index < 0 || state.index >= state.items.length) {
    state.detail = null;
    state.loadError = "";
    currentPosition.textContent = "—";
    metadataList.innerHTML = "";
    poseError.textContent = "";
    melError.textContent = "";
    state.playback.currentTime = 0;
    state.playback.duration = 0;
    refreshAudioSource();
    renderCurrentTime();
    return;
  }

  const selected = state.items[state.index];
  currentPosition.textContent = `${state.index + 1} / ${state.items.length}`;
  renderVideoJumpOptions({ preserveSelection: true });

  const response = await fetch(
    state.queueMode === "baseline_eval"
      ? `/api/eval-samples/${encodeURIComponent(selected.sample.sample_id)}?split=${encodeURIComponent(state.evalSplit)}`
      : `/api/segments/${encodeURIComponent(selected.record.segment_id)}`
  );
  const payload = await response.json();
  if (!response.ok || !payload.record) {
    state.detail = null;
    state.loadError = payload.error || "Failed to load segment.";
    metadataList.innerHTML = "";
    state.playback.currentTime = 0;
    state.playback.duration = 0;
    refreshAudioSource();
    updateViewModeUI();
    renderCurrentTime();
    return;
  }

  state.detail = payload;
  state.loadError = "";
  if (!state.detail.assets?.target_pose) {
    state.poseSource = "prediction";
    poseSourceSelect.value = "prediction";
  }
  renderMetadata(state.detail.record);
  updateViewModeUI();
  initializePlayback(state.detail);
}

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

async function fetchChannels() {
  const response = await fetch("/api/channels");
  const payload = await response.json();
  const channels = payload.channels || [];
  if (channels.length <= 1) return;

  channelFilterEl.innerHTML = "";

  const allBtn = document.createElement("button");
  allBtn.type = "button";
  allBtn.className = "btn btn--ghost";
  allBtn.textContent = "All";
  allBtn.addEventListener("click", () => {
    state.channelFilter = null;
    state.index = 0;
    fetchQueue();
  });
  channelFilterEl.append(allBtn);

  for (const ch of channels) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn--ghost";
    btn.textContent = ch;
    btn.dataset.channel = ch;
    btn.addEventListener("click", () => {
      state.channelFilter = state.channelFilter === ch ? null : ch;
      state.index = 0;
      fetchQueue();
    });
    channelFilterEl.append(btn);
  }

  channelFilterEl.hidden = false;
}

playPauseButton.addEventListener("click", togglePlayback);
stepBackwardButton.addEventListener("click", () => stepPlayback(-1));
stepForwardButton.addEventListener("click", () => stepPlayback(1));
playbackRateSelect.addEventListener("change", () => {
  state.playback.playbackRate = Number.parseFloat(playbackRateSelect.value) || 1;
  audioPlayer.playbackRate = state.playback.playbackRate;
  if (state.playback.isPlaying) {
    resetPlaybackAnchor();
  }
  renderCurrentTime();
});

contextAudioToggle.addEventListener("change", () => {
  state.playback.useContextAudio = contextAudioToggle.checked;
  refreshAudioSource();
  renderCurrentTime();
});

segmentModeButton.addEventListener("click", () => {
  state.queueMode = "segments";
  state.index = 0;
  fetchChannels();
  fetchQueue();
});

evalModeButton.addEventListener("click", () => {
  state.queueMode = "baseline_eval";
  state.index = 0;
  fetchQueue();
});

evalSplitSelect.addEventListener("change", () => {
  state.evalSplit = evalSplitSelect.value;
  if (state.queueMode === "baseline_eval") {
    state.index = 0;
    fetchQueue();
  }
});

poseSourceSelect.addEventListener("change", () => {
  state.poseSource = poseSourceSelect.value;
  renderCurrentTime();
});

videoSearchInput.addEventListener("input", () => {
  renderVideoJumpOptions();
});

videoSearchInput.addEventListener("keydown", (event) => {
  if (event.key !== "Enter") return;
  const filteredVideoIds = renderVideoJumpOptions({ preserveSelection: true });
  if (filteredVideoIds.length === 1) {
    event.preventDefault();
    jumpToVideo(filteredVideoIds[0]);
  }
});

videoJumpSelect.addEventListener("change", () => {
  jumpToVideo(videoJumpSelect.value);
});

viewModeToggle.addEventListener("change", () => {
  state.viewMode = viewModeToggle.checked ? 'world_travel' : 'body_centered';
  updateViewModeUI();
  renderCurrentTime();
});

timelineSlider.addEventListener("input", () => {
  const nextTime = Number.parseFloat(timelineSlider.value) || 0;
  setCurrentTime(nextTime);
  if (state.playback.isPlaying) {
    resetPlaybackAnchor();
  }
});

document.querySelector("#prev-button").addEventListener("click", () => move(-1));
document.querySelector("#next-button").addEventListener("click", () => move(1));
document.querySelector("#random-button").addEventListener("click", randomSegment);

audioPlayer.addEventListener("loadedmetadata", () => {
  audioPlayer.playbackRate = state.playback.playbackRate;
  if (audioPlayer.dataset.pendingTime) {
    withSuppressedAudioEvents(() => {
      audioPlayer.currentTime = Number.parseFloat(audioPlayer.dataset.pendingTime) || 0;
    });
    delete audioPlayer.dataset.pendingTime;
  } else {
    syncAudioTime({ force: true });
  }

  if (state.playback.pendingAudioPlay) {
    state.playback.pendingAudioPlay = false;
    const promise = audioPlayer.play();
    if (promise && typeof promise.catch === "function") {
      promise.catch(() => {});
    }
  }
});

audioPlayer.addEventListener("play", () => {
  if (state.playback.suppressAudioEvents || state.playback.isPlaying || !state.detail) return;
  startPlayback({ fromAudioEvent: true });
});

audioPlayer.addEventListener("pause", () => {
  if (state.playback.suppressAudioEvents || !state.playback.isPlaying) return;
  pausePlayback({ fromAudioEvent: true });
});

audioPlayer.addEventListener("seeked", () => {
  if (state.playback.suppressAudioEvents || !state.detail) return;
  setCurrentTime(getSegmentTimeFromAudio(audioPlayer.currentTime), { syncAudio: false });
  if (state.playback.isPlaying) {
    resetPlaybackAnchor();
  }
});

window.addEventListener("keydown", (event) => {
  if (event.target.tagName === "INPUT" || event.target.tagName === "TEXTAREA" || event.target.tagName === "SELECT") {
    return;
  }

  if (event.key === "ArrowRight") move(1);
  if (event.key === "ArrowLeft") move(-1);
  if (event.key.toLowerCase() === "r") randomSegment();
  if (event.key === " ") {
    event.preventDefault();
    togglePlayback();
  }
  if (event.key === ".") stepPlayback(1);
  if (event.key === ",") stepPlayback(-1);
});

renderCurrentTime();
fetchChannels();
fetchQueue();
