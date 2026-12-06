const apiUrlInput = document.querySelector('#apiUrl');
const apiKeyInput = document.querySelector('#apiKey');
const apiLed = document.querySelector('#apiLed');
const apiState = document.querySelector('#apiState');
const apiHint = document.querySelector('#apiHint');
const checkApiButton = document.querySelector('#checkApiBtn');
const liveVideo = document.querySelector('#liveVideo');
const liveFrame = document.querySelector('#liveFrame');
const liveOverlay = document.querySelector('#liveOverlay');
const livePlaceholder = document.querySelector('#livePlaceholder');
const liveStatus = document.querySelector('#liveStatus');
const liveTrackList = document.querySelector('#liveTrackList');
const liveTrackCount = document.querySelector('#liveTrackCount');
const clipStatus = document.querySelector('#clipStatus');
const clipFileInput = document.querySelector('#clipFile');
const clipPreview = document.querySelector('#clipPreview');
const originalVideo = document.querySelector('#originalVideo');
const clipResults = document.querySelector('#clipResults');
const searchStatus = document.querySelector('#searchStatus');
const nlqSearchForm = document.querySelector('#nlqSearchForm');
const nlqSearchButton = document.querySelector('#nlqSearchButton');
const nlqStatus = document.querySelector('#nlqStatus');
const nlqInterpretation = document.querySelector('#nlqInterpretation');
const nlqFilterSummary = document.querySelector('#nlqFilterSummary');
const nlqTimeNote = document.querySelector('#nlqTimeNote');
const nlqUnsupportedSummary = document.querySelector('#nlqUnsupportedSummary');
const nlqScopeSummary = document.querySelector('#nlqScopeSummary');
const nlqResults = document.querySelector('#nlqResults');

let liveStream = null;
let liveSessionId = null;
let liveApiBase = '';
let liveActive = false;
let liveTimer = null;
let liveRunId = 0;
let liveFramePromise = null;
let livePreviewFrameCallbackId = null;
let livePreviewFrameCount = 0;
let livePreviewWindowStartedAt = null;
let livePreviewFps = 0;
let liveDetectionFps = 0;
let liveLastDetectionAt = 0;
const liveTracksById = new Map();
const liveTrackCardElements = new Map();
const liveDetectionBoxRetentionMs = 400;
const liveDetectionBoxesById = new Map();
let liveDetectionBoxExpiryTimer = null;
let liveDetectionFrameWidth = 0;
let liveDetectionFrameHeight = 0;
let liveLastAnalyzedFrame = null;
let annotatedVideoObjectUrl = null;
let originalVideoObjectUrl = null;

const savedApiUrl = localStorage.getItem('vehicleTraceApiUrl');
if (savedApiUrl) apiUrlInput.value = savedApiUrl;

function getApiBase() {
  const value = apiUrlInput.value.trim();
  const parsed = new URL(value);
  if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error('Use an HTTP or HTTPS API address.');
  return parsed.toString().replace(/\/$/, '');
}

function setApiStatus(online, headline, detail) {
  apiLed.classList.toggle('online', online);
  apiState.textContent = headline;
  apiHint.textContent = detail;
}

function apiFetch(url, options = {}) {
  const headers = new Headers(options.headers || {});
  const apiKey = apiKeyInput.value.trim();
  if (apiKey) headers.set('Authorization', `Bearer ${apiKey}`);
  return fetch(url, { ...options, headers });
}

async function checkApi() {
  if (location.protocol === 'file:') {
    setApiStatus(
      false,
      'Serve VehicleTrace over localhost',
      'Opening this page as file:// is blocked by browser CORS. Serve the site at http://localhost:5500, then connect to the API.'
    );
    return false;
  }

  let base;
  try {
    base = getApiBase();
    localStorage.setItem('vehicleTraceApiUrl', base);
  } catch (error) {
    setApiStatus(false, 'Invalid API address', error.message);
    return false;
  }
  setApiStatus(false, 'Checking inference API…', base);
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 4500);
  try {
    const response = await apiFetch(`${base}/api/health`, { signal: controller.signal });
    if (response.status === 401) throw new Error('API key missing or rejected');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const health = await response.json();
    const isVehicleTraceApi = health.project === 'VehicleTrace AI'
      && Array.isArray(health.vehicle_classes)
      && ['car', 'motorcycle', 'bus', 'truck'].every(type => health.vehicle_classes.includes(type));
    if (!isVehicleTraceApi) throw new Error('wrong API service');
    const modelState = health.model_loaded ? 'YOLO model loaded.' : 'YOLO weights load on first analysis.';
    setApiStatus(true, 'VehicleTrace API connected', `${health.model || 'YOLO'} · ByteTrack · live tracking, video analysis, and vehicle search ready · ${modelState}`);
    return true;
  } catch (error) {
    const localApi = ['localhost', '127.0.0.1', '::1'].includes(new URL(base).hostname);
    const detail = error.message === 'API key missing or rejected'
      ? 'Enter the same API_ACCESS_TOKEN configured on the API host.'
      : error.message === 'wrong API service'
        ? 'This address responds, but it is not the VehicleTrace vehicle API. Run the matching api/main.py from the merged project.'
      : error.name === 'AbortError'
      ? 'The API did not respond in 4.5 seconds. The host may be asleep or overloaded.'
      : localApi && !['localhost', '127.0.0.1', '::1'].includes(location.hostname)
        ? 'This is a public website, so localhost points to this phone/computer. Enter the public HTTPS URL of the separately hosted FastAPI service.'
        : 'The API could not be reached. Check that it is running over HTTPS and allows this website origin in CORS.';
    setApiStatus(false, 'Inference API not connected', detail);
    return false;
  } finally {
    clearTimeout(timeout);
  }
}

checkApiButton.addEventListener('click', () => { void checkApi(); });

function setStatus(element, message, state = '') {
  element.textContent = message;
  element.className = `status-line${state ? ` ${state}` : ''}`;
}

function secondsLabel(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
  const total = Math.max(0, Math.floor(Number(value)));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = total % 60;
  return [hours, minutes, seconds].map(part => String(part).padStart(2, '0')).join(':');
}

function renderTrackCards(container, tracks, emptyMessage = 'No vehicle tracks were found.') {
  container.replaceChildren();
  if (!tracks?.length) {
    container.classList.add('empty-grid');
    const empty = document.createElement('p');
    empty.className = 'empty-state';
    empty.textContent = emptyMessage;
    container.append(empty);
    return;
  }
  container.classList.remove('empty-grid');
  tracks.forEach(track => {
    const card = document.createElement('article');
    card.className = 'track-card';
    const crop = document.createElement('div');
    crop.className = 'track-crop';
    if (typeof track.evidence_crop === 'string' && /^data:image\/jpeg;base64,/.test(track.evidence_crop)) {
      const image = document.createElement('img');
      image.src = track.evidence_crop;
      image.alt = `Evidence crop of ${track.colour || 'unknown-colour'} ${track.vehicle_type || 'vehicle'}`;
      image.loading = 'lazy';
      crop.append(image);
    } else {
      crop.innerHTML = '<span aria-hidden="true">▰</span>';
    }
    const content = document.createElement('div');
    content.className = 'track-content';
    const top = document.createElement('div');
    top.className = 'track-topline';
    const id = document.createElement('b');
    id.textContent = `Track #${track.track_id}`;
    const confidence = document.createElement('span');
    confidence.className = 'confidence';
    confidence.textContent = `${Math.round((Number(track.average_confidence) || 0) * 100)}%`;
    top.append(id, confidence);
    const vehicle = document.createElement('p');
    vehicle.className = 'vehicle-label';
    vehicle.textContent = `${track.colour || 'Unknown colour'} ${track.vehicle_type || 'vehicle'}`;
    const details = document.createElement('dl');
    [[ 'Camera', track.camera_id || '—' ], [ 'First seen', track.first_seen || secondsLabel(track.first_seconds) ], [ 'Last seen', track.last_seen || secondsLabel(track.last_seconds) ], [ 'Frames', String(track.frames_seen ?? '—') ]].forEach(([label, value]) => {
      const row = document.createElement('div');
      const term = document.createElement('dt');
      term.textContent = label;
      const description = document.createElement('dd');
      description.textContent = value;
      row.append(term, description);
      details.append(row);
    });
    content.append(top, vehicle, details);
    card.append(crop, content);
    container.append(card);
  });
}

function mergeLiveTrackUpdates(tracks) {
  tracks.forEach(track => {
    liveTracksById.set(track.track_id, track);
    const holder = document.createElement('div');
    renderTrackCards(holder, [track]);
    const card = holder.firstElementChild;
    const previousCard = liveTrackCardElements.get(track.track_id);
    if (previousCard) previousCard.replaceWith(card);
    else liveTrackList.append(card);
    liveTrackCardElements.set(track.track_id, card);
  });

  if (liveTrackCardElements.size) liveTrackList.classList.remove('empty-grid');
  else renderTrackCards(liveTrackList, [], 'No vehicles detected in this view yet.');
}

function renderNlqInterpretation(filters, timeFilterNote, unsupportedConditions, resultScopeNote) {
  const labels = {
    vehicle_type: 'Vehicle type',
    colour: 'Colour',
    camera_id: 'Camera or zone',
    min_seconds: 'At or after',
    max_seconds: 'At or before'
  };
  const interpreted = Object.entries(filters)
    .filter(([key, value]) => Object.prototype.hasOwnProperty.call(labels, key) && value !== null && value !== undefined)
    .map(([key, value]) => `${labels[key]}: ${value}${key.endsWith('_seconds') ? ' seconds into the clip' : ''}`);
  nlqFilterSummary.textContent = interpreted.length
    ? `Supported filters applied: ${interpreted.join(' · ')}`
    : 'Supported filters applied: none.';
  nlqTimeNote.textContent = timeFilterNote;
  nlqUnsupportedSummary.textContent = unsupportedConditions.length
    ? `Not applied: ${unsupportedConditions.join(' · ')}`
    : 'No unsupported query conditions detected.';
  nlqScopeSummary.textContent = resultScopeNote;
  nlqInterpretation.hidden = false;
}

async function blobFromCanvas(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('Could not capture a camera frame.')), 'image/jpeg', 0.76);
  });
}

function updateLiveFrameBadge() {
  const badge = document.querySelector('#liveFrameBadge');
  const settings = liveStream?.getVideoTracks()[0]?.getSettings?.() || {};
  const previewFps = livePreviewFps || Number(settings.frameRate) || 0;
  const previewLabel = previewFps ? previewFps.toFixed(1) : '—';
  const detectionLabel = liveDetectionFps ? liveDetectionFps.toFixed(1) : '—';
  badge.textContent = `PREVIEW ${previewLabel} · AI ${detectionLabel} FPS`;
  badge.title = `${liveVideo.videoWidth}×${liveVideo.videoHeight} camera capture; AI rate is completed frame responses per second.`;
}

function startLivePreviewFpsMeasurement() {
  livePreviewFrameCount = 0;
  livePreviewWindowStartedAt = null;
  livePreviewFps = 0;
  if (typeof liveVideo.requestVideoFrameCallback !== 'function') {
    updateLiveFrameBadge();
    return;
  }

  const measurePresentedFrame = now => {
    if (!liveStream) return;
    if (livePreviewWindowStartedAt === null) {
      livePreviewWindowStartedAt = now;
    } else {
      livePreviewFrameCount += 1;
    }
    const elapsed = now - livePreviewWindowStartedAt;
    if (elapsed >= 1000) {
      livePreviewFps = livePreviewFrameCount * 1000 / elapsed;
      livePreviewFrameCount = 0;
      livePreviewWindowStartedAt = now;
      updateLiveFrameBadge();
    }
    livePreviewFrameCallbackId = liveVideo.requestVideoFrameCallback(measurePresentedFrame);
  };
  livePreviewFrameCallbackId = liveVideo.requestVideoFrameCallback(measurePresentedFrame);
  updateLiveFrameBadge();
}

function stopLivePreviewFpsMeasurement() {
  if (livePreviewFrameCallbackId !== null && typeof liveVideo.cancelVideoFrameCallback === 'function') {
    liveVideo.cancelVideoFrameCallback(livePreviewFrameCallbackId);
  }
  livePreviewFrameCallbackId = null;
  livePreviewFrameCount = 0;
  livePreviewWindowStartedAt = null;
  livePreviewFps = 0;
  liveDetectionFps = 0;
  liveLastDetectionAt = 0;
}

function drawDetections(data, sourceFrame) {
  if (sourceFrame) liveOverlay.hidden = false;
  const frameWidth = Number(data.frame_width);
  const frameHeight = Number(data.frame_height);
  const boxWidth = liveOverlay.clientWidth;
  const boxHeight = liveOverlay.clientHeight;
  if (!frameWidth || !frameHeight || !boxWidth || !boxHeight) return;

  // Match object-fit:contain when a portrait camera is shown in a landscape panel.
  const scale = Math.min(boxWidth / frameWidth, boxHeight / frameHeight);
  const offsetX = (boxWidth - frameWidth * scale) / 2;
  const offsetY = (boxHeight - frameHeight * scale) / 2;
  const pixelRatio = Math.min(2, window.devicePixelRatio || 1);
  const context = liveOverlay.getContext('2d');
  liveOverlay.width = Math.round(boxWidth * pixelRatio);
  liveOverlay.height = Math.round(boxHeight * pixelRatio);
  context.clearRect(0, 0, liveOverlay.width, liveOverlay.height);
  context.setTransform(pixelRatio * scale, 0, 0, pixelRatio * scale, pixelRatio * offsetX, pixelRatio * offsetY);
  if (sourceFrame) context.drawImage(sourceFrame, 0, 0, frameWidth, frameHeight);
  context.lineWidth = 2.5 / scale;
  context.font = `700 ${14 / scale}px system-ui`;
  (data.detections || []).forEach(item => {
    const [rawX1, rawY1, rawX2, rawY2] = item.bbox.map(Number);
    const x1 = Math.max(0, Math.min(frameWidth, rawX1));
    const y1 = Math.max(0, Math.min(frameHeight, rawY1));
    const x2 = Math.max(x1, Math.min(frameWidth, rawX2));
    const y2 = Math.max(y1, Math.min(frameHeight, rawY2));
    if (x2 <= x1 || y2 <= y1) return;
    const trackId = Number(item.track_id);
    if (!Number.isSafeInteger(trackId) || trackId < 1) {
      throw new Error('Live detection is missing its temporary vehicle ID.');
    }
    const label = `${item.vehicle_type} #${trackId}`;
    context.strokeStyle = '#42f5a1';
    context.fillStyle = '#42f5a1';
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const textWidth = context.measureText(label).width + 12 / scale;
    const labelHeight = 23 / scale;
    const labelTop = Math.max(0, y1 - labelHeight);
    context.fillRect(x1, labelTop, textWidth, labelHeight);
    context.fillStyle = '#06130c';
    context.fillText(label, x1 + 6 / scale, labelTop + 16 / scale);
  });
}

function redrawRetainedLiveDetectionBoxes(sourceFrame = liveLastAnalyzedFrame) {
  drawDetections({
    frame_width: liveDetectionFrameWidth,
    frame_height: liveDetectionFrameHeight,
    detections: Array.from(liveDetectionBoxesById.values(), entry => entry.detection),
  }, sourceFrame);
}

function scheduleLiveDetectionBoxExpiry() {
  clearTimeout(liveDetectionBoxExpiryTimer);
  liveDetectionBoxExpiryTimer = null;
  if (!liveDetectionBoxesById.size) return;

  const expiresAt = Math.min(...Array.from(liveDetectionBoxesById.values(), entry => entry.lastSeenAt + liveDetectionBoxRetentionMs));
  liveDetectionBoxExpiryTimer = setTimeout(() => {
    liveDetectionBoxExpiryTimer = null;
    const now = performance.now();
    for (const [trackId, entry] of liveDetectionBoxesById) {
      if (now - entry.lastSeenAt >= liveDetectionBoxRetentionMs) liveDetectionBoxesById.delete(trackId);
    }
    redrawRetainedLiveDetectionBoxes();
    scheduleLiveDetectionBoxExpiry();
  }, Math.max(0, expiresAt - performance.now()));
}

function updateLiveDetectionBoxes(data, sourceFrame) {
  const now = performance.now();
  liveDetectionFrameWidth = Number(data.frame_width);
  liveDetectionFrameHeight = Number(data.frame_height);
  liveLastAnalyzedFrame = sourceFrame;
  (data.detections || []).forEach(detection => {
    const trackId = Number(detection.track_id);
    if (!Number.isSafeInteger(trackId) || trackId < 1) {
      throw new Error('Live detection is missing its temporary vehicle ID.');
    }
    liveDetectionBoxesById.set(trackId, { detection, lastSeenAt: now });
  });
  for (const [trackId, entry] of liveDetectionBoxesById) {
    if (now - entry.lastSeenAt >= liveDetectionBoxRetentionMs) liveDetectionBoxesById.delete(trackId);
  }
  redrawRetainedLiveDetectionBoxes(sourceFrame);
  scheduleLiveDetectionBoxExpiry();
}

function clearLiveDetectionBoxes() {
  clearTimeout(liveDetectionBoxExpiryTimer);
  liveDetectionBoxExpiryTimer = null;
  liveDetectionBoxesById.clear();
  liveDetectionFrameWidth = 0;
  liveDetectionFrameHeight = 0;
  liveLastAnalyzedFrame = null;
  const context = liveOverlay.getContext('2d');
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.clearRect(0, 0, liveOverlay.width, liveOverlay.height);
}

function scheduleLiveFrame(delay = 0) {
  if (!liveActive) return;
  liveTimer = setTimeout(() => {
    liveTimer = null;
    const framePromise = processLiveFrame();
    liveFramePromise = framePromise;
    void framePromise.then(
      () => {
        if (liveFramePromise === framePromise) liveFramePromise = null;
      },
      error => {
        if (liveFramePromise === framePromise) liveFramePromise = null;
        console.error('Live frame processing failed.', error);
      }
    );
  }, delay);
}

async function processLiveFrame() {
  if (!liveActive || !liveSessionId) return;
  const sessionId = liveSessionId;
  const runId = liveRunId;
  try {
    if (liveVideo.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !liveVideo.videoWidth) {
      scheduleLiveFrame(300);
      return;
    }
    const scale = Math.min(1, 960 / liveVideo.videoWidth);
    const width = Math.max(1, Math.round(liveVideo.videoWidth * scale));
    const height = Math.max(1, Math.round(liveVideo.videoHeight * scale));
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    canvas.getContext('2d').drawImage(liveVideo, 0, 0, width, height);
    const blob = await blobFromCanvas(canvas);
    if (!liveActive || runId !== liveRunId || sessionId !== liveSessionId) return;
    const body = new FormData();
    body.append('frame', blob, 'live-frame.jpg');
    const response = await apiFetch(`${liveApiBase}/api/live/sessions/${sessionId}/frame`, {
      method: 'POST',
      body,
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `Live inference returned ${response.status}.`);
    if (!liveActive || runId !== liveRunId || sessionId !== liveSessionId) return;
    updateLiveDetectionBoxes(data, canvas);
    const completedAt = performance.now();
    if (liveLastDetectionAt) liveDetectionFps = 1000 / (completedAt - liveLastDetectionAt);
    liveLastDetectionAt = completedAt;
    updateLiveFrameBadge();
    mergeLiveTrackUpdates(data.tracks || []);
    liveTrackCount.textContent = String(liveTracksById.size);
    const detections = data.detections?.length || 0;
    const liveMessage = detections
      ? `${detections} vehicle box${detections === 1 ? '' : 'es'} in latest frame · ${liveTracksById.size} temporary track${liveTracksById.size === 1 ? '' : 's'} saved.`
      : `No vehicle detected in this frame yet · ${liveTracksById.size} temporary track${liveTracksById.size === 1 ? '' : 's'} saved. Keep the vehicle visible and in focus.`;
    setStatus(liveStatus, liveMessage, detections ? 'success' : '');
    scheduleLiveFrame();
  } catch (error) {
    if (!liveActive || runId !== liveRunId || sessionId !== liveSessionId) return;
    setStatus(liveStatus, `Live analysis paused: ${error.message}. Stop and check the API connection.`, 'warning');
    document.querySelector('#liveFrameBadge').textContent = 'PAUSED';
    liveActive = false;
    document.querySelector('#startLiveBtn').disabled = false;
    document.querySelector('#stopLiveBtn').disabled = false;
  }
}

async function stopLive({ notify = true, message = 'Live camera stopped. Saved sightings remain searchable.' } = {}) {
  liveActive = false;
  liveRunId += 1;
  clearTimeout(liveTimer);
  liveTimer = null;
  stopLivePreviewFpsMeasurement();
  if (liveStream) liveStream.getTracks().forEach(track => track.stop());
  liveStream = null;
  liveVideo.pause();
  liveVideo.srcObject = null;
  liveVideo.removeAttribute('src');
  liveVideo.load();
  liveFrame.classList.remove('live-frame-active');
  livePlaceholder.hidden = false;
  liveOverlay.hidden = true;
  clearLiveDetectionBoxes();
  const startButton = document.querySelector('#startLiveBtn');
  const stopButton = document.querySelector('#stopLiveBtn');
  startButton.disabled = true;
  stopButton.disabled = true;
  document.querySelector('#liveFrameBadge').textContent = 'STOPPED';
  const sessionId = liveSessionId;
  const base = liveApiBase;
  try {
    if (liveFramePromise) await liveFramePromise;
    if (notify && sessionId) {
      if (!base) throw new Error('The live API address is unavailable.');
      const response = await apiFetch(`${base}/api/live/sessions/${sessionId}`, {
        method: 'DELETE',
        keepalive: true,
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.detail || `Could not stop session (${response.status}).`);
      if (
        data.stopped !== true
        || data.persistence_completed !== true
        || !Number.isSafeInteger(data.tracks_saved)
      ) {
        throw new Error('The API did not confirm that live sightings were saved.');
      }
    }
    liveSessionId = null;
    startButton.disabled = false;
    stopButton.disabled = true;
    setStatus(liveStatus, message);
    return true;
  } catch (error) {
    startButton.disabled = Boolean(sessionId);
    stopButton.disabled = !sessionId;
    setStatus(liveStatus, `Could not confirm camera stop and saved sightings: ${error.message}. Retry Stop to check again.`, 'warning');
    console.error('Could not confirm live camera stop and persistence.', error);
    return false;
  }
}

document.querySelector('#startLiveBtn').addEventListener('click', async () => {
  const startButton = document.querySelector('#startLiveBtn');
  const stopButton = document.querySelector('#stopLiveBtn');
  startButton.disabled = true;
  try {
    if (!liveStream) {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera access needs HTTPS and a browser that supports camera permission. Open this link in Chrome or Safari.');
      setStatus(liveStatus, 'Requesting this device’s camera permission…', 'loading');
      liveStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' }, width: { ideal: 960 }, height: { ideal: 540 } }, audio: false });
      liveVideo.srcObject = liveStream;
      await liveVideo.play();
      liveFrame.classList.add('live-frame-active');
      livePlaceholder.hidden = true;
      startLivePreviewFpsMeasurement();
    }

    stopButton.disabled = false;
    if (!await checkApi()) {
      document.querySelector('#liveFrameBadge').textContent = 'PREVIEW';
      setStatus(liveStatus, 'Camera preview is on for this device. AI tracking is waiting for a reachable API; enter its HTTPS address above, choose Check API, then choose Start live camera again.', 'warning');
      startButton.disabled = false;
      return;
    }

    liveApiBase = getApiBase();
    localStorage.setItem('vehicleTraceApiUrl', liveApiBase);
    const body = new FormData();
    body.append('camera_id', document.querySelector('#liveCameraId').value.trim() || 'Browser camera');
    setStatus(liveStatus, 'Starting isolated YOLO + ByteTrack session… the first run may download model weights.', 'loading');
    const response = await apiFetch(`${liveApiBase}/api/live/sessions`, { method: 'POST', body });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `Could not start session (${response.status}).`);
    liveSessionId = data.session_id;
    clearLiveDetectionBoxes();
    liveRunId += 1;
    liveDetectionFps = 0;
    liveLastDetectionAt = 0;
    updateLiveFrameBadge();
    liveTracksById.clear();
    liveTrackCardElements.clear();
    renderTrackCards(liveTrackList, [], 'No vehicles detected in this view yet.');
    liveTrackCount.textContent = '0';
    liveActive = true;
    stopButton.disabled = false;
    document.querySelector('#liveFrameBadge').textContent = 'ANALYZING';
    setStatus(liveStatus, 'Live tracking is on. Frames are sent to the configured API until you stop the camera.', 'success');
    scheduleLiveFrame();
  } catch (error) {
    liveActive = false;
    liveSessionId = null;
    startButton.disabled = false;
    stopButton.disabled = !liveStream;
    document.querySelector('#liveFrameBadge').textContent = liveStream ? 'PREVIEW' : 'STOPPED';
    const permissionHelp = error.name === 'NotAllowedError'
      ? 'Allow camera access in the browser site settings, then try again.'
      : error.name === 'NotFoundError'
        ? 'This device did not report an available camera.'
        : error.name === 'NotReadableError'
          ? 'The camera may be in use by another app. Close that app and try again.'
          : '';
    const prefix = liveStream ? 'Camera preview is on, but tracking could not start' : 'Could not open the camera';
    setStatus(liveStatus, `${prefix}: ${error.message}. ${permissionHelp}`, 'warning');
  }
});

document.querySelector('#stopLiveBtn').addEventListener('click', () => { void stopLive(); });
window.addEventListener('pagehide', () => { void stopLive({ notify: true }); });

clipFileInput.addEventListener('change', () => {
  if (originalVideoObjectUrl) URL.revokeObjectURL(originalVideoObjectUrl);
  originalVideoObjectUrl = null;

  const file = clipFileInput.files[0];
  if (!file) {
    originalVideo.removeAttribute('src');
    originalVideo.load();
    clipPreview.hidden = true;
    return;
  }

  originalVideoObjectUrl = URL.createObjectURL(file);
  originalVideo.src = originalVideoObjectUrl;
  originalVideo.load();
  clipPreview.hidden = false;
});

document.querySelector('#clipForm').addEventListener('submit', async event => {
  event.preventDefault();
  const file = document.querySelector('#clipFile').files[0];
  if (!file) return setStatus(clipStatus, 'Choose a video clip first.', 'warning');
  const button = document.querySelector('#analyzeBtn');
  button.disabled = true;
  clipResults.hidden = true;
  try {
    const base = getApiBase();
    localStorage.setItem('vehicleTraceApiUrl', base);
    if (!await checkApi()) throw new Error('Connect a reachable VehicleTrace API above before analyzing the video.');
    const body = new FormData();
    body.append('file', file);
    body.append('camera_id', document.querySelector('#clipCameraId').value.trim() || 'Unspecified camera');
    body.append('clip_start_time', document.querySelector('#clipStartTime').value);
    setStatus(clipStatus, 'Uploading clip and running vehicle detection. The first run may download model weights.', 'loading');
    const response = await apiFetch(`${base}/api/analyze`, { method: 'POST', body });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `Inference API returned ${response.status}.`);
    document.querySelector('#clipSummary').textContent = `${data.filename} · ${data.unique_clip_tracks} vehicle track${data.unique_clip_tracks === 1 ? '' : 's'} · ${data.frames_processed} frames · ${data.model} + ${data.tracker}`;
    if (typeof data.annotated_video_url !== 'string' || !data.annotated_video_url) {
      throw new Error('The API response did not include an annotated video URL.');
    }
    const videoUrl = new URL(data.annotated_video_url, base).toString();
    const videoResponse = await apiFetch(videoUrl);
    if (!videoResponse.ok) throw new Error(`Could not load the annotated video (HTTP ${videoResponse.status}).`);
    const videoBlob = await videoResponse.blob();
    if (annotatedVideoObjectUrl) URL.revokeObjectURL(annotatedVideoObjectUrl);
    annotatedVideoObjectUrl = URL.createObjectURL(videoBlob);
    const annotatedVideo = document.querySelector('#annotatedVideo');
    annotatedVideo.src = annotatedVideoObjectUrl;
    annotatedVideo.load();
    document.querySelector('#clipPrivacy').textContent = data.privacy_note;
    renderTrackCards(document.querySelector('#clipTrackList'), data.tracks, 'No vehicle tracks were found in this clip.');
    clipResults.hidden = false;
    setStatus(clipStatus, 'Analysis complete. Sightings were saved to the API search index.', 'success');
    await checkApi();
  } catch (error) {
    console.error('VIDEO ANALYSIS ERROR:', error);
    console.error('Error name:', error.name);
    console.error('Error stack:', error.stack);
    setStatus(clipStatus, `Could not analyze this clip: ${error.message}. Check browser console.`, 'warning');
  } finally {
    button.disabled = false;
  }
});

document.querySelector('#searchForm').addEventListener('submit', async event => {
  event.preventDefault();
  try {
    const base = getApiBase();
    if (!await checkApi()) {
      throw new Error(`${apiState.textContent}. ${apiHint.textContent}`);
    }
    const params = new URLSearchParams();
    const filters = [
      ['vehicle_type', document.querySelector('#searchType').value],
      ['colour', document.querySelector('#searchColour').value],
      ['camera_id', document.querySelector('#searchCamera').value.trim()],
      ['after_seconds', document.querySelector('#searchAfter').value]
    ];
    filters.forEach(([key, value]) => { if (value) params.set(key, value); });
    setStatus(searchStatus, 'Searching saved vehicle sightings…', 'loading');
    const response = await apiFetch(`${base}/api/tracks?${params.toString()}`);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || `Search returned ${response.status}.`);
    renderTrackCards(document.querySelector('#searchResults'), data.tracks, 'No sightings match these filters. Try clearing filters, or analyze a clip first to save vehicle sightings.');
    const resultMessage = data.count
      ? `${data.count} matching sighting${data.count === 1 ? '' : 's'} found. Track IDs, times, camera labels, and crops are from the analyzed clips or live sessions.`
      : 'No saved sightings match yet. Analyze a clip or start live tracking first, then search again.';
    setStatus(searchStatus, resultMessage, data.count ? 'success' : '');
  } catch (error) {
    setStatus(searchStatus, `Could not search sightings: ${error.message}. Check the API address and start the service.`, 'warning');
  }
});

nlqSearchForm.addEventListener('submit', async event => {
  event.preventDefault();
  const query = document.querySelector('#nlqQuery').value.trim();
  if (!query) return;

  nlqSearchButton.disabled = true;
  nlqInterpretation.hidden = true;
  nlqResults.replaceChildren();
  setStatus(nlqStatus, 'Interpreting your query and searching saved sightings…', 'loading');
  try {
    if (!await checkApi()) {
      throw new Error(`${apiState.textContent}. ${apiHint.textContent}`);
    }
    const base = getApiBase();
    const response = await apiFetch(`${base}/api/tracks/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query })
    });
    const data = await response.json().catch(() => null);
    if (!response.ok) throw new Error(data?.detail || `Search returned ${response.status}.`);
    const filterKeys = ['vehicle_type', 'colour', 'camera_id', 'min_seconds', 'max_seconds'];
    const filtersAreValid = data?.filters
      && typeof data.filters === 'object'
      && !Array.isArray(data.filters)
      && Object.keys(data.filters).length === filterKeys.length
      && filterKeys.every(key => Object.prototype.hasOwnProperty.call(data.filters, key))
      && (data.filters.vehicle_type === null || ['car', 'motorcycle', 'bus', 'truck'].includes(data.filters.vehicle_type))
      && (data.filters.colour === null || ['white', 'silver / gray', 'black', 'red', 'orange', 'yellow', 'green', 'blue', 'purple', 'unknown'].includes(data.filters.colour))
      && (data.filters.camera_id === null || (typeof data.filters.camera_id === 'string' && data.filters.camera_id.trim().length > 0 && data.filters.camera_id.length <= 80))
      && [data.filters.min_seconds, data.filters.max_seconds]
        .every(value => value === null || (typeof value === 'number' && Number.isFinite(value) && value >= 0))
      && (data.filters.min_seconds === null
        || data.filters.max_seconds === null
        || data.filters.min_seconds <= data.filters.max_seconds);
    const tracksAreValid = Array.isArray(data?.tracks)
      && data.tracks.every(track => track
        && typeof track === 'object'
        && !Array.isArray(track)
        && Number.isSafeInteger(track.track_id)
        && typeof track.vehicle_type === 'string'
        && typeof track.colour === 'string'
        && typeof track.camera_id === 'string'
        && typeof track.first_seen === 'string'
        && typeof track.last_seen === 'string'
        && Number.isFinite(track.first_seconds)
        && Number.isFinite(track.last_seconds)
        && Number.isInteger(track.frames_seen)
        && Number.isFinite(track.average_confidence)
        && (track.evidence_crop === null || typeof track.evidence_crop === 'string'));
    if (
      !data
      || !tracksAreValid
      || !filtersAreValid
      || !Array.isArray(data.unsupported_conditions)
      || !data.unsupported_conditions.every(condition => typeof condition === 'string')
      || !['supported', 'partial'].includes(data.query_coverage)
      || typeof data.search_performed !== 'boolean'
      || typeof data.time_filter_note !== 'string'
      || typeof data.result_scope_note !== 'string'
      || !Number.isInteger(data.count)
      || data.count < 0
      || data.count !== data.tracks.length
      || (data.query_coverage === 'partial') !== (data.unsupported_conditions.length > 0)
      || (!data.search_performed && data.count !== 0)
    ) {
      throw new Error('The API returned an invalid natural-language search response.');
    }

    renderNlqInterpretation(
      data.filters,
      data.time_filter_note,
      data.unsupported_conditions,
      data.result_scope_note
    );
    renderTrackCards(
      nlqResults,
      data.tracks,
      data.search_performed
        ? 'No saved track summaries match the supported filters.'
        : 'No search was run because the request cannot be tested against stored fields.'
    );
    const statusMessage = data.search_performed
      ? `${data.count} saved track ${data.count === 1 ? 'summary' : 'summaries'} returned.${data.query_coverage === 'partial' ? ' Only supported filters were applied; review the unsupported conditions above.' : ''}`
      : 'No search was run. The requested conditions are not represented in stored data.';
    setStatus(
      nlqStatus,
      statusMessage,
      data.query_coverage === 'partial' || !data.search_performed ? 'warning' : data.count ? 'success' : ''
    );
  } catch (error) {
    const detail = error instanceof TypeError && error.message === 'Failed to fetch'
      ? 'Browser could not reach the API. Check the URL, server, API key, and allowed CORS origin; do not open the page as file://.'
      : error.message;
    setStatus(nlqStatus, `Could not search using natural language: ${detail}`, 'warning');
  } finally {
    nlqSearchButton.disabled = false;
  }
});

apiUrlInput.addEventListener('change', async () => {
  if ((liveActive || liveSessionId) && !await stopLive({ message: 'API address changed. Start live tracking again to use the new address.' })) return;
  await checkApi();
});

apiKeyInput.addEventListener('change', () => { void checkApi(); });

checkApi();
setInterval(() => {
  if (document.visibilityState === 'visible') void checkApi();
}, 15000);
window.addEventListener('online', () => { void checkApi(); });
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible') void checkApi();
});
