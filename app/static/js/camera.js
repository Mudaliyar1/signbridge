/**
 * SignBridge Real-Time Hand Tracking & Camera Automation Studio
 * 
 * Update 2 Enhancements:
 *   1. Video Mode: Auto-start on hand entry, auto-PAUSE on hand disappearance (800ms debounce),
 *      auto-RESUME on hand return, single persistent MediaRecorder session, and explicit user finalization.
 *   2. Image Mode: Exponential Moving Average (EMA) smoothing on landmarks, centroid, and bounding box,
 *      hysteresis-backed stability tracking, and rock-solid single-trigger countdown without accidental resets.
 *   3. Left/Right Handedness: Centralized selfie-camera mirror correction mapping MediaPipe mirror labels
 *      to true physical user hands, with raw detector output preserved for diagnostics.
 */

// Global State
let mediaStream = null;
let mediaRecorder = null;
let recordedChunks = [];
let capturedBlob = null;
let capturedCropBlob = null;
let recordedLandmarkSequence = [];
let lastRecordedLandmarkSample = null;
let lastRecordedLandmarkTime = 0;
let capturedMetadata = {
    handedness: null,
    physical_handedness: null,
    raw_handedness: null,
    confidence: null,
    bbox: null,
    landmarks: null,
    landmarks_count: 0,
    preprocessing_version: 'landmark_pattern_v1'
};

let currentMediaType = 'IMAGE'; // 'IMAGE' or 'VIDEO'
let captureState = 'IDLE';       // 'IDLE', 'SEARCHING_FOR_HAND', 'HAND_DETECTED', 'STABILIZING', 'COUNTDOWN', 'RECORDING', 'HAND_LOST_WAITING_TO_PAUSE', 'PAUSED_NO_HAND', 'HAND_RETURNED_RESUMING', 'FINALIZING_VIDEO', 'REVIEW'

// Settings
let showLandmarks = true;
let autoCaptureEnabled = true;
let isFrontFacingCamera = true;  // Invert handedness for selfie camera
let handSelection = 'Auto';      // 'Auto', 'Right', 'Left'
let stabilityThresholdMs = 800;  // ms required steady before countdown in Image mode
let disappearanceDebounceMs = 800; // ms hand missing before pausing in Video mode

// Video Mode Persistence & Timer State
let videoSessionActive = false;
let videoPausedDueToNoHand = false;
let accumulatedRecordingDurationMs = 0;
let currentRecordingSegmentStart = 0;
let recTimerInterval = null;
let disappearanceTimer = null;

// Image Mode Smoothing & Hysteresis State
const EMA_ALPHA = 0.58; // Smoothing factor: 0.58 balances jitter reduction and responsiveness
let smoothedHand = null;
let consecutiveStableFrames = 0;
let stableAnchorCentroid = null;
let steadyStartTime = null;
let countdownActive = false;
let countdownRemaining = 3;
let countdownInterval = null;
let countdownStartCentroid = null;
const MOVEMENT_THRESHOLD_ENTER = 0.024;  // ~2.4% screen displacement to enter steady state
const COUNTDOWN_TOLERANCE_CANCEL = 0.14; // ~14% screen displacement to cancel ongoing countdown (hysteresis)

// Hand Tracking Engine State
let handsDetector = null;
let isDetecting = false;
let framesProcessedCount = 0;
let lastFpsCalculationTime = performance.now();
let fpsFrameCount = 0;
let lastDetectedHands = [];
let primaryHand = null;
let serverFallbackActive = false;
let lastServerRequestTime = 0;
let detectionAnimationId = null;

// DOM Elements
let liveVideo, trackingCanvas, snapshotCanvas, snapshotReviewContainer, recordedVideoReview;
let cameraErrorOverlay, cameraStatusBadge, handStateBadge, handStatsBadge, handStatsText, cameraSelect;
let recordingBadge, recTimer, captureCountdownOverlay, countdownNumber, countdownLabel, reviewHandDetails;
let liveControls, reviewControls, btnCaptureImage, btnStartRecord, btnStopRecord, btnSaveSample;
let targetClassSelect, targetParticipantSelect, metaReviewSign, metaReviewParticipant, metaReviewType;

// Diagnostics Elements
let diagMpRuntime, diagHandLandmarker, diagCameraState, diagFramesProcessed, diagLastDetection;
let diagHandsCount, diagLandmarksCount, diagConfidence, diagBbox, diagCaptureState, diagLastError, diagFpsBadge;

// MediaPipe 21 Hand Landmark Bones
const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]
];

// ---------------- INITIALIZATION ----------------

function initializeCaptureStudio() {
    liveVideo = document.getElementById('liveVideo');
    trackingCanvas = document.getElementById('trackingCanvas');
    snapshotCanvas = document.getElementById('snapshotCanvas');
    snapshotReviewContainer = document.getElementById('snapshotReviewContainer');
    recordedVideoReview = document.getElementById('recordedVideoReview');
    cameraErrorOverlay = document.getElementById('cameraErrorOverlay');
    cameraStatusBadge = document.getElementById('cameraStatusBadge');
    handStateBadge = document.getElementById('handStateBadge');
    handStatsBadge = document.getElementById('handStatsBadge');
    handStatsText = document.getElementById('handStatsText');
    cameraSelect = document.getElementById('cameraSelect');
    recordingBadge = document.getElementById('recordingBadge');
    recTimer = document.getElementById('recTimer');
    captureCountdownOverlay = document.getElementById('captureCountdownOverlay');
    countdownNumber = document.getElementById('countdownNumber');
    countdownLabel = document.getElementById('countdownLabel');
    reviewHandDetails = document.getElementById('reviewHandDetails');

    liveControls = document.getElementById('liveControls');
    reviewControls = document.getElementById('reviewControls');
    btnCaptureImage = document.getElementById('btnCaptureImage');
    btnStartRecord = document.getElementById('btnStartRecord');
    btnStopRecord = document.getElementById('btnStopRecord');
    btnSaveSample = document.getElementById('btnSaveSample');

    targetClassSelect = document.getElementById('targetClassSelect');
    targetParticipantSelect = document.getElementById('targetParticipantSelect');
    metaReviewSign = document.getElementById('metaReviewSign');
    metaReviewParticipant = document.getElementById('metaReviewParticipant');
    metaReviewType = document.getElementById('metaReviewType');

    diagMpRuntime = document.getElementById('diagMpRuntime');
    diagHandLandmarker = document.getElementById('diagHandLandmarker');
    diagCameraState = document.getElementById('diagCameraState');
    diagFramesProcessed = document.getElementById('diagFramesProcessed');
    diagLastDetection = document.getElementById('diagLastDetection');
    diagHandsCount = document.getElementById('diagHandsCount');
    diagLandmarksCount = document.getElementById('diagLandmarksCount');
    diagConfidence = document.getElementById('diagConfidence');
    diagBbox = document.getElementById('diagBbox');
    diagCaptureState = document.getElementById('diagCaptureState');
    diagLastError = document.getElementById('diagLastError');
    diagFpsBadge = document.getElementById('diagFpsBadge');

    if (targetClassSelect) targetClassSelect.addEventListener('change', onSignClassChange);
    if (targetParticipantSelect) targetParticipantSelect.addEventListener('change', updateReviewMetadata);

    const stabilityRange = document.getElementById('stabilityRange');
    if (stabilityRange) {
        stabilityRange.addEventListener('input', (e) => {
            stabilityThresholdMs = parseInt(e.target.value) || 800;
        });
    }

    const debounceRange = document.getElementById('debounceRange');
    if (debounceRange) {
        debounceRange.addEventListener('input', (e) => {
            disappearanceDebounceMs = parseInt(e.target.value) || 800;
        });
    }

    const mirrorToggle = document.getElementById('selfieMirrorToggle');
    if (mirrorToggle) {
        isFrontFacingCamera = mirrorToggle.checked;
    }

    updateReviewMetadata();
    refreshCaptureCollectionProgress();
    setCaptureState('SEARCHING_FOR_HAND');
    updateHandStateBadge('SEARCHING FOR HAND', 'bg-secondary bg-opacity-25 text-secondary');
    initMediaPipeHands();
    startCamera();
    onModeChange('IMAGE');
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initializeCaptureStudio);
} else {
    initializeCaptureStudio();
}

// ---------------- CENTRALIZED HANDEDNESS CORRECTION ----------------

/**
 * Maps raw MediaPipe detector handedness to the user's actual physical hand.
 * In a front-facing selfie webcam, the user's physical Right hand is placed on the
 * camera's left half, which MediaPipe's third-person network classifies as "Left".
 * Inverting this label guarantees that "Right" corresponds to the user's physical right hand.
 */
function getPhysicalHandedness(rawDetectorLabel, isFront = isFrontFacingCamera) {
    if (!rawDetectorLabel) return 'Right';
    if (!isFront) {
        return rawDetectorLabel; // Unmirrored rear/external camera
    }
    if (rawDetectorLabel === 'Left') return 'Right';
    if (rawDetectorLabel === 'Right') return 'Left';
    return rawDetectorLabel;
}

function onSelfieMirrorToggle(checked) {
    isFrontFacingCamera = checked;
    console.log('[SignBridge] Selfie mirror orientation correction:', isFrontFacingCamera);
}

// ---------------- STATE & BADGE HELPERS ----------------

function setCaptureState(newState) {
    captureState = newState;
    if (diagCaptureState) {
        diagCaptureState.textContent = newState;
        diagCaptureState.className = newState === 'RECORDING' ? 'text-danger fw-bold' :
                                    (newState === 'PAUSED_NO_HAND' ? 'text-warning fw-bold' :
                                    (newState === 'HAND_DETECTED' || newState === 'STABILIZING' ? 'text-success fw-bold' :
                                    (newState === 'COUNTDOWN' ? 'text-warning fw-bold' : 
                                    (newState === 'REVIEW' ? 'text-info fw-bold' : 'text-secondary'))));
    }
}

function updateHandStateBadge(text, bgClass) {
    if (handStateBadge) {
        handStateBadge.textContent = text;
        handStateBadge.className = `badge ${bgClass} border border-opacity-25 px-2 py-1`;
    }
}

function updateReviewMetadata() {
    let signName = "N/A";
    let recType = "ALPHABET";
    let meaning = "";
    let spoken = "";

    if (targetClassSelect && targetClassSelect.selectedOptions.length > 0) {
        const opt = targetClassSelect.selectedOptions[0];
        signName = opt.dataset.name || opt.textContent.split('•')[0].trim();
        recType = 'ALL';
        meaning = opt.dataset.meaning || signName;
        spoken = opt.dataset.spoken || meaning;
    }

    const meaningInput = document.getElementById('sampleSignMeaning');

    if (meaningInput && !meaningInput.dataset.manualEdit) {
        meaningInput.value = meaning;
    }

    const currentMeaning = meaningInput ? meaningInput.value.trim() : (meaning || signName);

    if (metaReviewSign) {
        metaReviewSign.textContent = currentMeaning || signName || '--';
    }
    const metaReviewTypeBadge = document.getElementById('metaReviewTypeBadge');
    if (metaReviewTypeBadge) {
        metaReviewTypeBadge.textContent = 'ALL (Letter & Word)';
    }

    if (targetParticipantSelect && targetParticipantSelect.selectedOptions.length > 0) {
        if (metaReviewParticipant) {
            metaReviewParticipant.textContent = targetParticipantSelect.value;
        }
    }
    if (metaReviewType) {
        metaReviewType.textContent = currentMediaType;
    }
}

function onRecognitionTypeChange(val) {
    // Unified recognition type: no-op preserved for backward compatibility
}

function onSignMeaningInput(val) {
    const meaningInput = document.getElementById('sampleSignMeaning');
    if (meaningInput) meaningInput.dataset.manualEdit = "true";
    updateReviewMetadata();
}

function onSignClassChange() {
    const meaningInput = document.getElementById('sampleSignMeaning');
    if (meaningInput) delete meaningInput.dataset.manualEdit;

    updateReviewMetadata();
    if (!targetClassSelect) return;
    const opt = targetClassSelect.selectedOptions[0];
    if (opt && opt.dataset.type === 'DYNAMIC') {
        const modeVid = document.getElementById('modeVideo');
        if (modeVid) {
            modeVid.checked = true;
            onModeChange('VIDEO');
        }
    }
}

function onToggleLandmarks(checked) {
    showLandmarks = checked;
}

function onAutoCaptureToggle(checked) {
    autoCaptureEnabled = checked;
    if (!checked) {
        cancelCountdown();
        updateHandStateBadge('MANUAL MODE', 'bg-secondary');
    }
}

function onHandSelectionChange(val) {
    handSelection = val;
    smoothedHand = null;
    consecutiveStableFrames = 0;
    steadyStartTime = null;
    stableAnchorCentroid = null;
}

function onModeChange(mode) {
    currentMediaType = mode;
    updateReviewMetadata();
    cancelCountdown();

    if (btnCaptureImage && btnStartRecord && btnStopRecord) {
        if (mode === 'IMAGE') {
            btnCaptureImage.classList.remove('d-none');
            btnStartRecord.classList.add('d-none');
            btnStopRecord.classList.add('d-none');
        } else {
            btnCaptureImage.classList.add('d-none');
            btnStartRecord.classList.remove('d-none');
            btnStopRecord.classList.add('d-none');
        }
    }
    retakeMedia();
}

// ---------------- MEDIAPIPE INITIALIZATION ----------------

function initMediaPipeHands() {
    if (diagMpRuntime) {
        diagMpRuntime.textContent = 'CHECKING...';
        diagMpRuntime.className = 'text-warning';
    }

    if (typeof Hands === 'undefined') {
        console.warn('[SignBridge] MediaPipe Hands global object undefined. Retrying in 300ms...');
        setTimeout(initMediaPipeHands, 300);
        return;
    }

    try {
        if (diagMpRuntime) {
            diagMpRuntime.textContent = 'LOADED';
            diagMpRuntime.className = 'text-success';
        }
        if (diagHandLandmarker) {
            diagHandLandmarker.textContent = 'INITIALIZING...';
            diagHandLandmarker.className = 'text-warning';
        }

        // Initialize MediaPipe Hands with complete local asset bundle
        handsDetector = new Hands({
            locateFile: (file) => {
                return `/static/vendor/mediapipe/${file}`;
            }
        });

        handsDetector.setOptions({
            maxNumHands: 2,
            modelComplexity: 0,
            minDetectionConfidence: 0.35,
            minTrackingConfidence: 0.35
        });

        handsDetector.onResults(onHandResults);

        if (diagHandLandmarker) {
            diagHandLandmarker.textContent = 'READY (WASM)';
            diagHandLandmarker.className = 'text-success';
        }
        if (diagLastError) {
            diagLastError.textContent = 'NONE';
            diagLastError.className = 'text-success';
        }
        console.log('[SignBridge] MediaPipe Hands initialized successfully.');
    } catch (e) {
        console.warn('[SignBridge] MediaPipe Hands init error, activating server fallback:', e);
        serverFallbackActive = true;
        if (diagHandLandmarker) {
            diagHandLandmarker.textContent = 'SERVER FALLBACK';
            diagHandLandmarker.className = 'text-info';
        }
        if (diagLastError) {
            diagLastError.textContent = 'WASM unavailable, using server pipeline';
            diagLastError.className = 'text-info';
        }
    }
}

// ---------------- CAMERA INITIALIZATION & FRAME LOOP ----------------

async function startCamera(deviceId = null) {
    if (diagCameraState) {
        diagCameraState.textContent = 'CONNECTING...';
        diagCameraState.className = 'text-warning';
    }
    if (cameraStatusBadge) {
        cameraStatusBadge.className = 'badge bg-warning bg-opacity-25 text-warning border border-warning border-opacity-25';
        cameraStatusBadge.textContent = 'Connecting Camera...';
    }
    if (cameraErrorOverlay) {
        cameraErrorOverlay.classList.add('d-none');
    }

    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }

    const constraints = {
        video: deviceId ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
                        : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false
    };

    try {
        mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
        if (liveVideo) {
            liveVideo.srcObject = mediaStream;
            await liveVideo.play();

            // Wait for video dimensions to establish
            if (liveVideo.readyState < 2 || !liveVideo.videoWidth) {
                await new Promise(resolve => {
                    liveVideo.onloadeddata = () => resolve();
                    setTimeout(resolve, 600);
                });
            }

            const vw = liveVideo.videoWidth || 1280;
            const vh = liveVideo.videoHeight || 720;

            if (diagCameraState) {
                diagCameraState.textContent = `ACTIVE (${vw}x${vh})`;
                diagCameraState.className = 'text-success';
            }

            if (cameraStatusBadge) {
                cameraStatusBadge.className = 'badge bg-success bg-opacity-25 text-success border border-success border-opacity-25';
                cameraStatusBadge.textContent = 'Live Feed (Active)';
            }
        }
        
        await enumerateCameras();
        startDetectionLoop();
    } catch (err) {
        console.error('[SignBridge] Camera access error:', err);
        if (diagCameraState) {
            diagCameraState.textContent = 'FAILED';
            diagCameraState.className = 'text-danger';
        }
        if (diagLastError) {
            diagLastError.textContent = err.message || 'Camera permission denied';
            diagLastError.className = 'text-danger';
        }
        if (cameraStatusBadge) {
            cameraStatusBadge.className = 'badge bg-danger bg-opacity-25 text-danger border border-danger border-opacity-25';
            cameraStatusBadge.textContent = 'Camera Unavailable';
        }
        if (cameraErrorOverlay) {
            cameraErrorOverlay.classList.remove('d-none');
            const errTitle = document.getElementById('cameraErrorTitle');
            const errMsg = document.getElementById('cameraErrorMessage');
            if (errTitle) errTitle.textContent = 'Camera Access Error';
            if (errMsg) {
                errMsg.textContent = err.name === 'NotAllowedError' 
                    ? 'Camera permission was denied. Please allow camera permissions in your browser address bar.'
                    : (err.message || 'No compatible video input device found.');
            }
        }
    }
}

async function enumerateCameras() {
    try {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter(d => d.kind === 'videoinput');
        
        if (cameraSelect && cameraSelect.options.length <= 1) {
            cameraSelect.innerHTML = '';
            videoDevices.forEach((device, index) => {
                const opt = document.createElement('option');
                opt.value = device.deviceId;
                opt.textContent = device.label || `Camera ${index + 1}`;
                cameraSelect.appendChild(opt);
            });
        }
    } catch (e) {
        console.warn('Could not enumerate camera devices:', e);
    }
}

function switchCamera(deviceId) {
    if (deviceId) {
        startCamera(deviceId);
    }
}

// ---------------- FRAME PROCESSING LOOP ----------------

function startDetectionLoop() {
    if (detectionAnimationId) {
        cancelAnimationFrame(detectionAnimationId);
        detectionAnimationId = null;
    }

    let frameCountThisSecond = 0;
    lastFpsCalculationTime = performance.now();

    async function processFrame(now) {
        if (!mediaStream || !liveVideo || liveVideo.paused || liveVideo.ended || captureState === 'REVIEW') {
            detectionAnimationId = requestAnimationFrame(processFrame);
            return;
        }

        if (liveVideo.readyState >= 2 && !isDetecting) {
            isDetecting = true;
            let frameEvaluated = false;

            // 1. Try Client WASM MediaPipe Detection with strict safety timeout
            if (handsDetector && !serverFallbackActive) {
                try {
                    const timeoutMs = framesProcessedCount === 0 ? 2500 : 400;
                    let timer;
                    const timeoutPromise = new Promise((_, reject) => {
                        timer = setTimeout(() => reject(new Error('MediaPipe WASM detection timeout')), timeoutMs);
                    });

                    await Promise.race([
                        handsDetector.send({ image: liveVideo }),
                        timeoutPromise
                    ]);
                    clearTimeout(timer);
                    frameEvaluated = true;
                } catch (e) {
                    console.warn('[SignBridge] Client MediaPipe send error, falling back to server detection:', e.message);
                    serverFallbackActive = true;
                    if (diagHandLandmarker) {
                        diagHandLandmarker.textContent = 'SERVER FALLBACK';
                        diagHandLandmarker.className = 'text-info';
                    }
                }
            }

            // 2. Server-Side MediaPipe Fallback Frame Sampling (~8-10 FPS)
            if (!frameEvaluated && (serverFallbackActive || !handsDetector)) {
                if (now - lastServerRequestTime >= 110) {
                    lastServerRequestTime = now;
                    try {
                        await sendFrameToServerForDetection();
                        frameEvaluated = true;
                    } catch (err) {
                        console.warn('Server fallback request error:', err);
                    }
                }
            }

            // 3. Update Real-Time Diagnostics (Frames Processed & FPS)
            if (frameEvaluated) {
                framesProcessedCount++;
                if (diagFramesProcessed) {
                    diagFramesProcessed.textContent = framesProcessedCount;
                }

                frameCountThisSecond++;
                const elapsedSinceLastFps = now - lastFpsCalculationTime;
                if (elapsedSinceLastFps >= 1000) {
                    const currentFps = Math.round((frameCountThisSecond * 1000) / elapsedSinceLastFps);
                    if (diagFpsBadge) {
                        diagFpsBadge.textContent = `${currentFps} FPS`;
                        diagFpsBadge.className = currentFps >= 8 ? 'badge bg-success' : 'badge bg-warning text-dark';
                    }
                    frameCountThisSecond = 0;
                    lastFpsCalculationTime = now;
                }
            }

            isDetecting = false;
        }

        detectionAnimationId = requestAnimationFrame(processFrame);
    }

    detectionAnimationId = requestAnimationFrame(processFrame);
}

async function sendFrameToServerForDetection() {
    if (!liveVideo || liveVideo.readyState < 2) return;
    try {
        const offCanvas = document.createElement('canvas');
        offCanvas.width = 320;
        offCanvas.height = 240;
        const ctx = offCanvas.getContext('2d');
        ctx.drawImage(liveVideo, 0, 0, 320, 240);
        const base64Data = offCanvas.toDataURL('image/jpeg', 0.80);

        const formData = new FormData();
        formData.append('frame_base64', base64Data);

        const targetUrl = (typeof MODEL_ID !== 'undefined' && MODEL_ID) 
            ? `/api/models/${MODEL_ID}/detect-hand` 
            : `/api/detect-hand`;

        const resp = await fetch(targetUrl, {
            method: 'POST',
            body: formData
        });
        const data = await resp.json();

        if (data.success && data.hand_present && data.hands && data.hands.length > 0) {
            const mpFormat = {
                multiHandLandmarks: data.hands.map(h => h.landmarks || []),
                multiHandedness: data.hands.map(h => ({
                    label: h.handedness || 'Right',
                    score: h.confidence || 0.95
                }))
            };
            onHandResults(mpFormat);
        } else {
            onHandResults({ multiHandLandmarks: [], multiHandedness: [] });
        }
    } catch (err) {
        console.warn('Server fallback request error:', err);
    }
}

// ---------------- EXPONENTIAL MOVING AVERAGE (EMA) FILTER ----------------

function applyEmaSmoothing(rawHand) {
    if (!rawHand || !rawHand.landmarks || rawHand.landmarks.length === 0) {
        smoothedHand = null;
        return null;
    }

    // Initialize if brand-new hand or hand identity switched
    if (!smoothedHand || smoothedHand.physicalHandedness !== rawHand.physicalHandedness) {
        smoothedHand = {
            landmarks: rawHand.landmarks.map(lm => ({ x: lm.x, y: lm.y, z: lm.z })),
            center: { x: rawHand.center.x, y: rawHand.center.y },
            bbox: { ...rawHand.bbox },
            pixelBbox: { ...rawHand.pixelBbox },
            physicalHandedness: rawHand.physicalHandedness,
            rawHandedness: rawHand.rawHandedness,
            confidence: rawHand.confidence,
            isPartiallyOffscreen: rawHand.isPartiallyOffscreen,
            area: rawHand.area
        };
        return smoothedHand;
    }

    // Smooth all 21 landmarks
    const smoothedLm = [];
    for (let i = 0; i < rawHand.landmarks.length; i++) {
        const raw = rawHand.landmarks[i];
        const prev = smoothedHand.landmarks[i] || raw;
        smoothedLm.push({
            x: EMA_ALPHA * raw.x + (1 - EMA_ALPHA) * prev.x,
            y: EMA_ALPHA * raw.y + (1 - EMA_ALPHA) * prev.y,
            z: EMA_ALPHA * (raw.z || 0) + (1 - EMA_ALPHA) * (prev.z || 0)
        });
    }

    // Smooth centroid
    const smoothCx = EMA_ALPHA * rawHand.center.x + (1 - EMA_ALPHA) * smoothedHand.center.x;
    const smoothCy = EMA_ALPHA * rawHand.center.y + (1 - EMA_ALPHA) * smoothedHand.center.y;

    // Smooth bounding box
    const prevBbox = smoothedHand.bbox;
    const smoothBbox = {
        ymin: EMA_ALPHA * rawHand.bbox.ymin + (1 - EMA_ALPHA) * prevBbox.ymin,
        xmin: EMA_ALPHA * rawHand.bbox.xmin + (1 - EMA_ALPHA) * prevBbox.xmin,
        ymax: EMA_ALPHA * rawHand.bbox.ymax + (1 - EMA_ALPHA) * prevBbox.ymax,
        xmax: EMA_ALPHA * rawHand.bbox.xmax + (1 - EMA_ALPHA) * prevBbox.xmax
    };

    const canvas = trackingCanvas;
    const cw = canvas ? canvas.width : 640;
    const ch = canvas ? canvas.height : 480;

    smoothedHand = {
        landmarks: smoothedLm,
        center: { x: smoothCx, y: smoothCy },
        bbox: smoothBbox,
        pixelBbox: {
            y1: Math.round(smoothBbox.ymin * ch),
            x1: Math.round(smoothBbox.xmin * cw),
            y2: Math.round(smoothBbox.ymax * ch),
            x2: Math.round(smoothBbox.xmax * cw)
        },
        physicalHandedness: rawHand.physicalHandedness,
        rawHandedness: rawHand.rawHandedness,
        confidence: EMA_ALPHA * rawHand.confidence + (1 - EMA_ALPHA) * smoothedHand.confidence,
        isPartiallyOffscreen: rawHand.isPartiallyOffscreen,
        area: (smoothBbox.ymax - smoothBbox.ymin) * (smoothBbox.xmax - smoothBbox.xmin)
    };

    return smoothedHand;
}

// ---------------- HAND TRACKING RESULTS HANDLER ----------------

function onHandResults(results) {
    if (captureState === 'REVIEW') return;

    const canvas = trackingCanvas;
    if (!canvas || !liveVideo) return;
    const ctx = canvas.getContext('2d');

    const vw = liveVideo.videoWidth || 640;
    const vh = liveVideo.videoHeight || 480;
    if (canvas.width !== vw || canvas.height !== vh) {
        canvas.width = vw;
        canvas.height = vh;
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const rawHands = results.multiHandLandmarks || [];
    const rawHandedness = results.multiHandedness || [];

    // Case 1: No Hands Detected in this frame
    if (rawHands.length === 0) {
        handleNoHandsDetected(ctx, canvas);
        return;
    }

    // Case 2: Hands Present
    if (diagLastDetection) {
        diagLastDetection.textContent = 'DETECTED';
        diagLastDetection.className = 'text-success fw-bold';
    }

    const detectedList = [];
    for (let i = 0; i < rawHands.length; i++) {
        const landmarks = rawHands[i];
        const rawLabel = rawHandedness[i] ? (rawHandedness[i].label || 'Right') : 'Right';
        const conf = rawHandedness[i] ? (rawHandedness[i].score || 0.90) : 0.90;

        // Apply centralized selfie camera mirror correction
        const physicalLabel = getPhysicalHandedness(rawLabel, isFrontFacingCamera);

        let minX = 1.0, maxX = 0.0, minY = 1.0, maxY = 0.0;
        let sumX = 0, sumY = 0;
        for (const lm of landmarks) {
            if (lm.x < minX) minX = lm.x;
            if (lm.x > maxX) maxX = lm.x;
            if (lm.y < minY) minY = lm.y;
            if (lm.y > maxY) maxY = lm.y;
            sumX += lm.x;
            sumY += lm.y;
        }

        const isPartiallyOffscreen = (minX <= 0.015 || maxX >= 0.985 || minY <= 0.015 || maxY >= 0.985);

        // Bounding box with 22% padding forced to square 1:1 aspect ratio
        const boxW = Math.max(0.02, maxX - minX);
        const boxH = Math.max(0.02, maxY - minY);
        const padW = boxW * 0.22;
        const padH = boxH * 0.22;
        const cx = sumX / landmarks.length;
        const cy = sumY / landmarks.length;
        const side = Math.max(boxW + 2 * padW, boxH + 2 * padH);

        let sqYmin = cy - side / 2.0;
        let sqYmax = cy + side / 2.0;
        let sqXmin = cx - side / 2.0;
        let sqXmax = cx + side / 2.0;

        if (sqYmin < 0.0) { sqYmax = Math.min(1.0, sqYmax - sqYmin); sqYmin = 0.0; }
        if (sqYmax > 1.0) { sqYmin = Math.max(0.0, sqYmin - (sqYmax - 1.0)); sqYmax = 1.0; }
        if (sqXmin < 0.0) { sqXmax = Math.min(1.0, sqXmax - sqXmin); sqXmin = 0.0; }
        if (sqXmax > 1.0) { sqXmin = Math.max(0.0, sqXmin - (sqXmax - 1.0)); sqXmax = 1.0; }

        const area = (sqYmax - sqYmin) * (sqXmax - sqXmin);

        detectedList.push({
            index: i,
            landmarks: landmarks,
            rawHandedness: rawLabel,
            physicalHandedness: physicalLabel,
            handedness: physicalLabel, // physical handedness is canonical
            confidence: conf,
            isPartiallyOffscreen: isPartiallyOffscreen,
            bbox: { ymin: sqYmin, xmin: sqXmin, ymax: sqYmax, xmax: sqXmax },
            pixelBbox: {
                y1: Math.round(sqYmin * canvas.height),
                x1: Math.round(sqXmin * canvas.width),
                y2: Math.round(sqYmax * canvas.height),
                x2: Math.round(sqXmax * canvas.width)
            },
            center: { x: cx, y: cy },
            area: area
        });
    }

    lastDetectedHands = detectedList;

    // Determine target primary hand according to configuration
    let rawTargetHand = null;
    if (handSelection === 'Right') {
        const rHands = detectedList.filter(h => h.physicalHandedness === 'Right');
        rawTargetHand = rHands.length > 0 ? rHands[0] : detectedList.reduce((max, h) => h.area > max.area ? h : max, detectedList[0]);
    } else if (handSelection === 'Left') {
        const lHands = detectedList.filter(h => h.physicalHandedness === 'Left');
        rawTargetHand = lHands.length > 0 ? lHands[0] : detectedList.reduce((max, h) => h.area > max.area ? h : max, detectedList[0]);
    } else {
        // Auto: select largest / most prominent hand
        rawTargetHand = detectedList.reduce((max, h) => h.area > max.area ? h : max, detectedList[0]);
    }

    // Apply EMA smoothing to eliminate landmark and bounding-box jitter
    primaryHand = applyEmaSmoothing(rawTargetHand);

    // Update Diagnostics
    if (diagHandsCount) {
        diagHandsCount.textContent = `${detectedList.length} (Primary: ${primaryHand.physicalHandedness})`;
        diagHandsCount.className = 'text-success fw-bold';
    }
    if (diagLandmarksCount) {
        diagLandmarksCount.textContent = `${detectedList.length * 21}`;
        diagLandmarksCount.className = 'text-success fw-bold';
    }
    if (diagConfidence) {
        diagConfidence.textContent = `${(primaryHand.confidence * 100).toFixed(1)}%`;
        diagConfidence.className = 'text-success fw-bold';
    }
    if (diagBbox) {
        const pb = primaryHand.pixelBbox;
        diagBbox.textContent = `[x:${pb.x1}, y:${pb.y1}, w:${pb.x2 - pb.x1}, h:${pb.y2 - pb.y1}]`;
    }

    // Draw Overlays
    drawHandTracking(ctx, canvas, detectedList, primaryHand);

    // Update Hand Stats Badge with physical and raw telemetry
    if (handStatsBadge && handStatsText) {
        handStatsBadge.classList.remove('d-none');
        handStatsText.textContent = `${primaryHand.physicalHandedness} Hand (${Math.round(primaryHand.confidence * 100)}%) [Raw: ${primaryHand.rawHandedness}] • 21 Landmarks`;
    }

    // Boundary check
    if (primaryHand.isPartiallyOffscreen) {
        if (!videoSessionActive) {
            updateHandStateBadge('BRING HAND FULLY INTO VIEW', 'bg-warning text-dark fw-bold');
            cancelCountdown();
            return;
        }
    }

    // Mode-Specific Automation
    if (currentMediaType === 'IMAGE') {
        handleImageStabilityAndAutoCapture(primaryHand);
    } else if (currentMediaType === 'VIDEO') {
        handleVideoAutoRecording(primaryHand);
    }
}

function handleNoHandsDetected(ctx, canvas) {
    primaryHand = null;
    smoothedHand = null;
    lastDetectedHands = [];
    consecutiveStableFrames = 0;
    steadyStartTime = null;
    stableAnchorCentroid = null;

    if (countdownActive) {
        cancelCountdown();
    }

    if (diagLastDetection) {
        diagLastDetection.textContent = 'NO HAND';
        diagLastDetection.className = 'text-secondary';
    }
    if (diagHandsCount) {
        diagHandsCount.textContent = '0';
        diagHandsCount.className = 'text-secondary';
    }
    if (diagLandmarksCount) {
        diagLandmarksCount.textContent = '0';
        diagLandmarksCount.className = 'text-secondary';
    }
    if (diagConfidence) {
        diagConfidence.textContent = '--%';
        diagConfidence.className = 'text-secondary';
    }
    if (diagBbox) {
        diagBbox.textContent = 'N/A';
    }

    // Video Mode: If actively recording, trigger 800ms debounce before pausing
    if (videoSessionActive && mediaRecorder && mediaRecorder.state === 'recording') {
        setCaptureState('HAND_LOST_WAITING_TO_PAUSE');
        updateHandStateBadge('HAND LOST — WAITING TO PAUSE', 'bg-warning text-dark fw-bold');

        if (!disappearanceTimer) {
            disappearanceTimer = setTimeout(() => {
                if (videoSessionActive && mediaRecorder && mediaRecorder.state === 'recording') {
                    console.log('[SignBridge] Disappearance debounce expired; PAUSING recording session.');
                    pauseRecording();
                }
            }, disappearanceDebounceMs);
        }
        return;
    }

    if (videoSessionActive && mediaRecorder && mediaRecorder.state === 'paused') {
        setCaptureState('PAUSED_NO_HAND');
        updateHandStateBadge('PAUSED — NO HAND DETECTED', 'bg-warning text-dark fw-bold');
        return;
    }

    if (captureState !== 'REVIEW') {
        setCaptureState('SEARCHING_FOR_HAND');
        updateHandStateBadge('SEARCHING FOR HAND', 'bg-secondary bg-opacity-25 text-secondary');
        if (handStatsBadge) handStatsBadge.classList.add('d-none');
    }
}

// ---------------- VISUALIZATION: SKELETON & DYNAMIC BOUNDING BOX ----------------

function drawHandTracking(ctx, canvas, allHands, targetHand) {
    allHands.forEach(hand => {
        const isPrimary = (hand.index === targetHand.index);
        const activeHand = isPrimary ? targetHand : hand;
        const pb = activeHand.pixelBbox;
        const bw = pb.x2 - pb.x1;
        const bh = pb.y2 - pb.y1;

        // 1. Draw Dynamic Bounding Box around hand only (face & body excluded)
        ctx.save();
        if (activeHand.isPartiallyOffscreen) {
            ctx.strokeStyle = '#ff9900';
            ctx.lineWidth = 2.5;
            ctx.setLineDash([6, 4]);
        } else {
            ctx.strokeStyle = isPrimary ? '#00e5ff' : 'rgba(255, 255, 255, 0.4)';
            ctx.lineWidth = isPrimary ? 3.0 : 1.5;
            ctx.setLineDash(isPrimary ? [8, 4] : [4, 4]);
        }
        ctx.strokeRect(pb.x1, pb.y1, bw, bh);
        ctx.restore();

        // 2. Dynamic Label Tag above hand
        ctx.save();
        const tagText = activeHand.isPartiallyOffscreen 
            ? `⚠️ Bring Hand In Frame` 
            : `✋ ${activeHand.physicalHandedness} Hand (${Math.round(activeHand.confidence * 100)}%)`;
        ctx.font = 'bold 12px Inter, sans-serif';
        const tagWidth = ctx.measureText(tagText).width + 16;
        const tagHeight = 22;
        const tagY = Math.max(0, pb.y1 - tagHeight - 4);

        ctx.fillStyle = activeHand.isPartiallyOffscreen ? '#ff9900' : (isPrimary ? '#00e5ff' : 'rgba(100, 116, 139, 0.9)');
        ctx.fillRect(pb.x1, tagY, tagWidth, tagHeight);

        ctx.fillStyle = '#000000';
        ctx.fillText(tagText, pb.x1 + 8, tagY + 15);
        ctx.restore();

        // 3. Draw 21 Hand Landmarks & Color-Coded Skeleton
        if (showLandmarks && activeHand.landmarks) {
            ctx.save();
            ctx.strokeStyle = isPrimary ? 'rgba(0, 255, 136, 0.90)' : 'rgba(255, 255, 255, 0.5)';
            ctx.lineWidth = 2.2;

            HAND_CONNECTIONS.forEach(([i, j]) => {
                const p1 = activeHand.landmarks[i];
                const p2 = activeHand.landmarks[j];
                if (p1 && p2) {
                    ctx.beginPath();
                    ctx.moveTo(p1.x * canvas.width, p1.y * canvas.height);
                    ctx.lineTo(p2.x * canvas.width, p2.y * canvas.height);
                    ctx.stroke();
                }
            });
            ctx.restore();

            activeHand.landmarks.forEach((lm, idx) => {
                const lx = lm.x * canvas.width;
                const ly = lm.y * canvas.height;

                ctx.beginPath();
                const radius = idx === 0 ? 6.0 : (idx % 4 === 0 ? 5.0 : 3.8);
                ctx.arc(lx, ly, radius, 0, 2 * Math.PI);

                if (idx === 0) {
                    ctx.fillStyle = '#ff0055'; // Wrist: Vivid Red/Pink
                } else if (idx % 4 === 0) {
                    ctx.fillStyle = '#00ffff'; // Fingertips: Vivid Cyan
                } else {
                    ctx.fillStyle = '#00ff66'; // Joints: Electric Green
                }
                ctx.fill();
                ctx.strokeStyle = '#ffffff';
                ctx.lineWidth = 1.2;
                ctx.stroke();
            });
        }
    });
}

// ---------------- IMAGE MODE: STABILITY & SINGLE-TRIGGER COUNTDOWN ----------------

function handleImageStabilityAndAutoCapture(hand) {
    if (!autoCaptureEnabled || captureState === 'REVIEW') {
        if (captureState !== 'REVIEW') {
            setCaptureState('HAND_DETECTED');
            updateHandStateBadge('HAND DETECTED', 'bg-success bg-opacity-25 text-success');
        }
        return;
    }

    const now = performance.now();
    const currentCenter = hand.center;

    // Hysteresis Rule during ongoing countdown: ignore micro-movements (< 14% screen)
    if (countdownActive) {
        if (!countdownStartCentroid) {
            countdownStartCentroid = { ...currentCenter };
        }
        const drift = Math.hypot(currentCenter.x - countdownStartCentroid.x, currentCenter.y - countdownStartCentroid.y);
        if (drift > COUNTDOWN_TOLERANCE_CANCEL || hand.isPartiallyOffscreen) {
            console.log('[SignBridge] Countdown canceled due to major relocation (drift = ' + drift.toFixed(3) + ')');
            cancelCountdown();
            consecutiveStableFrames = 0;
            steadyStartTime = null;
            stableAnchorCentroid = null;
            setCaptureState('HAND_DETECTED');
            updateHandStateBadge('HAND MOVED — STABILIZING...', 'bg-warning text-dark fw-bold');
        }
        return;
    }

    // Hand steady acquisition logic
    if (!stableAnchorCentroid) {
        stableAnchorCentroid = { ...currentCenter };
        steadyStartTime = now;
        consecutiveStableFrames = 1;
        setCaptureState('HAND_DETECTED');
        updateHandStateBadge('HAND DETECTED — HOLD STEADY', 'bg-info bg-opacity-25 text-info');
        return;
    }

    const anchorDisplacement = Math.hypot(currentCenter.x - stableAnchorCentroid.x, currentCenter.y - stableAnchorCentroid.y);

    if (anchorDisplacement < MOVEMENT_THRESHOLD_ENTER) {
        consecutiveStableFrames++;
        const steadyDuration = now - steadyStartTime;

        if (consecutiveStableFrames >= 5 && steadyDuration >= stabilityThresholdMs) {
            startAutoCaptureCountdown(hand);
        } else {
            setCaptureState('STABILIZING');
            const progress = Math.min(100, Math.round((steadyDuration / stabilityThresholdMs) * 100));
            updateHandStateBadge(`HOLD STEADY (${progress}%)`, 'bg-primary bg-opacity-25 text-primary');
        }
    } else {
        // Minor movement: gently update anchor position
        stableAnchorCentroid = { ...currentCenter };
        steadyStartTime = now;
        consecutiveStableFrames = 0;
        setCaptureState('HAND_DETECTED');
        updateHandStateBadge('STABILIZING HAND...', 'bg-info bg-opacity-25 text-info');
    }
}

function startAutoCaptureCountdown(hand) {
    if (countdownActive) return;
    countdownActive = true;
    countdownStartCentroid = { ...hand.center };
    setCaptureState('COUNTDOWN');
    updateHandStateBadge('CAPTURE COUNTDOWN', 'bg-warning text-dark fw-bold');

    if (captureCountdownOverlay) captureCountdownOverlay.classList.remove('d-none');
    countdownRemaining = 3;
    if (countdownNumber) countdownNumber.textContent = countdownRemaining;
    if (countdownLabel) countdownLabel.textContent = 'Hold Hand Steady';

    if (countdownInterval) clearInterval(countdownInterval);

    countdownInterval = setInterval(() => {
        countdownRemaining--;
        if (countdownRemaining > 0) {
            if (countdownNumber) countdownNumber.textContent = countdownRemaining;
        } else {
            clearInterval(countdownInterval);
            countdownInterval = null;
            countdownActive = false;
            countdownStartCentroid = null;
            if (captureCountdownOverlay) captureCountdownOverlay.classList.add('d-none');
            // Execute capture
            executeHandCropCapture(primaryHand || hand);
        }
    }, 750);
}

function cancelCountdown() {
    countdownActive = false;
    countdownStartCentroid = null;
    if (countdownInterval) {
        clearInterval(countdownInterval);
        countdownInterval = null;
    }
    if (captureCountdownOverlay) {
        captureCountdownOverlay.classList.add('d-none');
    }
}

function manualCaptureSnapshot() {
    if (!primaryHand && lastDetectedHands.length === 0) {
        alert('No hand detected. Please position your hand in view before capturing.');
        return;
    }
    cancelCountdown();
    executeHandCropCapture(primaryHand || lastDetectedHands[0]);
}

// ---------------- EXACT HAND CROP & SNAPSHOT EXTRACTION ----------------

function executeHandCropCapture(hand) {
    if (!liveVideo || liveVideo.readyState < 2) return;
    setCaptureState('REVIEW');
    updateHandStateBadge('CAPTURED — REVIEW SAMPLE', 'bg-info text-white fw-bold');

    const pb = hand ? hand.pixelBbox : {
        x1: 0, y1: 0,
        x2: liveVideo.videoWidth, y2: liveVideo.videoHeight
    };

    const cropW = Math.max(10, pb.x2 - pb.x1);
    const cropH = Math.max(10, pb.y2 - pb.y1);

    // 1. Render exact 224x224 hand crop onto snapshotCanvas (face & body excluded)
    snapshotCanvas.width = 224;
    snapshotCanvas.height = 224;
    const sCtx = snapshotCanvas.getContext('2d');
    sCtx.imageSmoothingQuality = 'high';

    sCtx.drawImage(
        liveVideo,
        pb.x1, pb.y1, cropW, cropH,
        0, 0, 224, 224
    );

    // 2. Capture full original camera frame onto offscreen canvas so original media + 21 landmarks are preserved
    const fullCanvas = document.createElement('canvas');
    fullCanvas.width = liveVideo.videoWidth || 640;
    fullCanvas.height = liveVideo.videoHeight || 480;
    const fCtx = fullCanvas.getContext('2d');
    fCtx.drawImage(liveVideo, 0, 0, fullCanvas.width, fullCanvas.height);

    // Clone raw 21 landmarks cleanly
    const cleanLandmarks = (hand && Array.isArray(hand.landmarks) && hand.landmarks.length === 21)
        ? hand.landmarks.map(pt => ({ x: Number(pt.x), y: Number(pt.y), z: Number(pt.z || 0) }))
        : null;

    capturedMetadata = {
        handedness: hand ? hand.physicalHandedness : 'Right',
        physical_handedness: hand ? hand.physicalHandedness : 'Right',
        raw_handedness: hand ? hand.rawHandedness : 'Right',
        confidence: hand ? hand.confidence : 0.95,
        bbox: hand ? [hand.bbox.ymin, hand.bbox.xmin, hand.bbox.ymax, hand.bbox.xmax] : [0, 0, 1, 1],
        landmarks: cleanLandmarks,
        landmarks_count: cleanLandmarks ? cleanLandmarks.length : 0,
        preprocessing_version: 'landmark_pattern_v1'
    };

    capturedCropBlob = null;
    snapshotCanvas.toBlob((cropBlob) => {
        capturedCropBlob = cropBlob;
    }, 'image/jpeg', 0.95);

    fullCanvas.toBlob((origBlob) => {
        capturedBlob = origBlob;
    }, 'image/jpeg', 0.92);

    if (snapshotReviewContainer) snapshotReviewContainer.classList.remove('d-none');
    if (liveControls) liveControls.classList.add('d-none');
    if (reviewControls) reviewControls.classList.remove('d-none');

    if (reviewHandDetails) {
        reviewHandDetails.textContent = `Hand: ${capturedMetadata.physical_handedness} (${Math.round(capturedMetadata.confidence * 100)}%) [Raw: ${capturedMetadata.raw_handedness}] • ${capturedMetadata.landmarks_count} Landmarks Stored (landmark_pattern_v1) • 224×224 Hand Crop`;
    }
}

// ---------------- VIDEO MODE: AUTOMATIC PAUSE & RESUME ----------------

function recordTemporalLandmarkFrame(hand) {
    if (!hand || !Array.isArray(hand.landmarks) || hand.landmarks.length !== 21) return;
    if (recordedLandmarkSequence.length >= 60) return;

    const now = performance.now();
    if (now - lastRecordedLandmarkTime < 120) return; // Cap ~8 FPS

    const cleanLms = hand.landmarks.map(pt => ({ x: Number(pt.x), y: Number(pt.y), z: Number(pt.z || 0) }));

    // Deduplicate near-identical consecutive frames while preserving meaningful movement
    if (lastRecordedLandmarkSample) {
        let sumSq = 0;
        for (let i = 0; i < 21; i++) {
            const dx = cleanLms[i].x - lastRecordedLandmarkSample[i].x;
            const dy = cleanLms[i].y - lastRecordedLandmarkSample[i].y;
            const dz = cleanLms[i].z - lastRecordedLandmarkSample[i].z;
            sumSq += dx * dx + dy * dy + dz * dz;
        }
        const rms = Math.sqrt(sumSq / 21);
        if (rms < 0.015) return;
    }

    lastRecordedLandmarkSample = cleanLms;
    lastRecordedLandmarkTime = now;
    let totalMs = accumulatedRecordingDurationMs;
    if (currentRecordingSegmentStart > 0) {
        totalMs += (Date.now() - currentRecordingSegmentStart);
    }

    recordedLandmarkSequence.push({
        timestamp_ms: Math.max(0, Math.round(totalMs)),
        raw_handedness: hand.rawHandedness || 'Right',
        physical_handedness: hand.physicalHandedness || 'Right',
        landmarks: cleanLms
    });

    capturedMetadata = {
        handedness: hand.physicalHandedness || 'Right',
        physical_handedness: hand.physicalHandedness || 'Right',
        raw_handedness: hand.rawHandedness || 'Right',
        confidence: hand.confidence || 0.9,
        bbox: hand.bbox ? [hand.bbox.ymin, hand.bbox.xmin, hand.bbox.ymax, hand.bbox.xmax] : null,
        landmarks: cleanLms,
        landmarks_count: 21,
        preprocessing_version: 'landmark_pattern_v1'
    };
}

function handleVideoAutoRecording(hand) {
    // Capture deduplicated temporal landmark sequence whenever actively recording
    if (mediaRecorder && mediaRecorder.state === 'recording') {
        recordTemporalLandmarkFrame(hand);
    }

    if (!autoCaptureEnabled || captureState === 'REVIEW') {
        if (captureState !== 'RECORDING' && captureState !== 'PAUSED_NO_HAND' && captureState !== 'REVIEW') {
            setCaptureState('HAND_DETECTED');
            updateHandStateBadge('HAND DETECTED', 'bg-success bg-opacity-25 text-success');
        }
        return;
    }

    // Hand is present: cancel any pending disappearance pause
    if (disappearanceTimer) {
        clearTimeout(disappearanceTimer);
        disappearanceTimer = null;
    }

    // Step A: First hand entry -> start initial recording session
    if (!videoSessionActive && (!mediaRecorder || mediaRecorder.state === 'inactive')) {
        console.log('[SignBridge] Hand confirmed in video mode; auto-starting recording session.');
        startRecording();
        return;
    }

    // Step B: Hand returned while session was PAUSED -> RESUME recording session
    if (videoSessionActive && mediaRecorder && mediaRecorder.state === 'paused') {
        console.log('[SignBridge] Hand returned; auto-resuming recording session.');
        resumeRecording();
    }
}

function startRecording() {
    if (!mediaStream) return;
    if (mediaRecorder && mediaRecorder.state !== 'inactive') return;

    recordedChunks = [];
    capturedBlob = null;
    capturedCropBlob = null;
    recordedLandmarkSequence = [];
    lastRecordedLandmarkSample = null;
    lastRecordedLandmarkTime = 0;
    accumulatedRecordingDurationMs = 0;
    currentRecordingSegmentStart = Date.now();
    videoSessionActive = true;
    videoPausedDueToNoHand = false;

    try {
        const mimeType = MediaRecorder.isTypeSupported('video/webm;codecs=vp9') ? 'video/webm;codecs=vp9' :
                         (MediaRecorder.isTypeSupported('video/webm') ? 'video/webm' : 'video/mp4');

        mediaRecorder = new MediaRecorder(mediaStream, { mimeType: mimeType });

        mediaRecorder.ondataavailable = (e) => {
            if (e.data && e.data.size > 0) {
                recordedChunks.push(e.data);
            }
        };

        mediaRecorder.onpause = () => {
            console.log('[SignBridge] MediaRecorder state: onpause');
            updateRecordingBadge(false);
            setCaptureState('PAUSED_NO_HAND');
            updateHandStateBadge('PAUSED — NO HAND DETECTED', 'bg-warning text-dark fw-bold');
        };

        mediaRecorder.onresume = () => {
            console.log('[SignBridge] MediaRecorder state: onresume');
            updateRecordingBadge(true);
            setCaptureState('RECORDING_RESUMED');
            updateHandStateBadge('RECORDING RESUMED', 'bg-success text-white fw-bold');
            setTimeout(() => {
                if (mediaRecorder && mediaRecorder.state === 'recording') {
                    setCaptureState('RECORDING');
                    updateHandStateBadge('RECORDING', 'bg-danger animate-pulse');
                }
            }, 1000);
        };

        mediaRecorder.onstop = () => {
            console.log('[SignBridge] MediaRecorder state: onstop. Collected chunks:', recordedChunks.length);
            capturedBlob = new Blob(recordedChunks, { type: mediaRecorder.mimeType });
            if (recordedVideoReview) {
                recordedVideoReview.src = URL.createObjectURL(capturedBlob);
                recordedVideoReview.classList.remove('d-none');
            }
            if (liveControls) liveControls.classList.add('d-none');
            if (reviewControls) reviewControls.classList.remove('d-none');
            setCaptureState('REVIEW');
            updateHandStateBadge('VIDEO READY FOR REVIEW', 'bg-success text-white fw-bold');
        };

        mediaRecorder.start(200);
        setCaptureState('RECORDING');
        updateHandStateBadge('RECORDING', 'bg-danger animate-pulse');
        updateRecordingBadge(true);

        if (btnStartRecord) btnStartRecord.classList.add('d-none');
        if (btnStopRecord) btnStopRecord.classList.remove('d-none');

        if (recTimerInterval) clearInterval(recTimerInterval);
        recTimerInterval = setInterval(updateRecTimerDisplay, 500);
    } catch (err) {
        console.error('MediaRecorder start error:', err);
        alert('Could not start video recording: ' + err.message);
        videoSessionActive = false;
    }
}

function pauseRecording() {
    if (!mediaRecorder || mediaRecorder.state !== 'recording') return;
    try {
        mediaRecorder.pause();
        accumulatedRecordingDurationMs += (Date.now() - currentRecordingSegmentStart);
        currentRecordingSegmentStart = 0;
        videoPausedDueToNoHand = true;
    } catch (err) {
        console.error('Error pausing MediaRecorder:', err);
    }
}

function resumeRecording() {
    if (!mediaRecorder || mediaRecorder.state !== 'paused') return;
    try {
        setCaptureState('HAND_RETURNED_RESUMING');
        updateHandStateBadge('HAND RETURNED — RESUMING', 'bg-info text-white fw-bold');
        currentRecordingSegmentStart = Date.now();
        mediaRecorder.resume();
        videoPausedDueToNoHand = false;
    } catch (err) {
        console.error('Error resuming MediaRecorder:', err);
    }
}

function stopRecording(isUserExplicit = false) {
    if (disappearanceTimer) {
        clearTimeout(disappearanceTimer);
        disappearanceTimer = null;
    }
    if (recTimerInterval) {
        clearInterval(recTimerInterval);
        recTimerInterval = null;
    }

    if (recordingBadge) recordingBadge.classList.add('d-none');
    if (btnStopRecord) btnStopRecord.classList.add('d-none');
    if (btnStartRecord) btnStartRecord.classList.remove('d-none');

    setCaptureState('FINALIZING_VIDEO');
    updateHandStateBadge('FINALIZING VIDEO...', 'bg-info text-white');

    videoSessionActive = false;
    videoPausedDueToNoHand = false;

    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        try {
            mediaRecorder.stop();
        } catch (e) {
            console.error('Error stopping MediaRecorder:', e);
        }
    }
}

function updateRecordingBadge(isLive) {
    if (!recordingBadge) return;
    recordingBadge.classList.remove('d-none');
    if (isLive) {
        recordingBadge.className = 'badge bg-danger animate-pulse';
        recordingBadge.innerHTML = `<i class="bi bi-circle-fill me-1"></i>REC <span id="recTimer">${formatRecTime()}</span>`;
    } else {
        recordingBadge.className = 'badge bg-warning text-dark';
        recordingBadge.innerHTML = `<i class="bi bi-pause-circle-fill me-1"></i>PAUSED <span id="recTimer">${formatRecTime()}</span>`;
    }
}

function updateRecTimerDisplay() {
    const timerSpan = document.getElementById('recTimer');
    if (timerSpan) {
        timerSpan.textContent = formatRecTime();
    }
}

function formatRecTime() {
    let totalMs = accumulatedRecordingDurationMs;
    if (currentRecordingSegmentStart > 0) {
        totalMs += (Date.now() - currentRecordingSegmentStart);
    }
    const elapsedSecs = Math.floor(totalMs / 1000);
    const mins = String(Math.floor(elapsedSecs / 60)).padStart(2, '0');
    const secs = String(elapsedSecs % 60).padStart(2, '0');
    return `${mins}:${secs}`;
}

// ---------------- RETAKE & SAVE CAPTURED MEDIA ----------------

function retakeMedia() {
    cancelCountdown();
    if (disappearanceTimer) {
        clearTimeout(disappearanceTimer);
        disappearanceTimer = null;
    }
    if (recTimerInterval) {
        clearInterval(recTimerInterval);
        recTimerInterval = null;
    }
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        try { mediaRecorder.stop(); } catch (e) {}
    }

    capturedBlob = null;
    capturedCropBlob = null;
    recordedLandmarkSequence = [];
    lastRecordedLandmarkSample = null;
    lastRecordedLandmarkTime = 0;
    videoSessionActive = false;
    videoPausedDueToNoHand = false;
    accumulatedRecordingDurationMs = 0;
    currentRecordingSegmentStart = 0;
    smoothedHand = null;
    consecutiveStableFrames = 0;
    steadyStartTime = performance.now() + 500;
    stableAnchorCentroid = null;

    if (snapshotReviewContainer) snapshotReviewContainer.classList.add('d-none');
    if (recordedVideoReview) {
        recordedVideoReview.classList.add('d-none');
        recordedVideoReview.src = '';
    }

    if (reviewControls) reviewControls.classList.add('d-none');
    if (liveControls) liveControls.classList.remove('d-none');
    if (btnStopRecord) btnStopRecord.classList.add('d-none');
    if (btnStartRecord && currentMediaType === 'VIDEO') btnStartRecord.classList.remove('d-none');
    if (recordingBadge) recordingBadge.classList.add('d-none');

    setCaptureState('SEARCHING_FOR_HAND');
    updateHandStateBadge('SEARCHING FOR HAND', 'bg-secondary bg-opacity-25 text-secondary');
    if (handStatsBadge) handStatsBadge.classList.add('d-none');
}

async function saveCapturedSample() {
    if (!capturedBlob) {
        alert('No captured image or video available to save.');
        return;
    }

    if (!targetClassSelect || !targetClassSelect.value) {
        alert('Please select a Sign Class before saving.');
        return;
    }
    if (!targetParticipantSelect || !targetParticipantSelect.value) {
        alert('Please select a Participant before saving.');
        return;
    }

    const classId = targetClassSelect.value;
    const participantId = targetParticipantSelect.value;
    const notesInput = document.getElementById('sampleNotes');
    const notes = notesInput ? notesInput.value : '';

    const signMeaning = (document.getElementById('sampleSignMeaning')?.value || '').trim() || (targetClassSelect.selectedOptions[0]?.dataset.name || 'SIGN');
    const recType = 'ALL';
    const spokenOutput = signMeaning;
    const desc = notes;

    if (btnSaveSample) {
        btnSaveSample.disabled = true;
        btnSaveSample.innerHTML = `<span class="spinner-border spinner-border-sm me-2"></span>Saving to Database...`;
    }

    try {
        const formData = new FormData();
        const ext = currentMediaType === 'IMAGE' ? 'jpg' : 'webm';
        formData.append('file', capturedBlob, `capture_${Date.now()}.${ext}`);
        if (currentMediaType === 'IMAGE' && capturedCropBlob) {
            formData.append('hand_crop', capturedCropBlob, `hand_crop_${Date.now()}.jpg`);
        }
        formData.append('class_id', classId);
        formData.append('participant_id', participantId);
        formData.append('notes', notes);
        formData.append('recognition_type', recType);
        formData.append('sign_meaning', signMeaning);
        formData.append('spoken_text', spokenOutput);
        formData.append('description', desc);
        formData.append('is_front_facing', isFrontFacingCamera ? 'true' : 'false');

        if (capturedMetadata) {
            formData.append('handedness', capturedMetadata.physical_handedness || capturedMetadata.handedness || 'Right');
            if (capturedMetadata.raw_handedness) formData.append('raw_handedness', capturedMetadata.raw_handedness);
            if (capturedMetadata.confidence) formData.append('hand_detection_confidence', capturedMetadata.confidence.toString());
            if (capturedMetadata.bbox) formData.append('hand_bbox', JSON.stringify(capturedMetadata.bbox));
            if (currentMediaType === 'IMAGE' && Array.isArray(capturedMetadata.landmarks) && capturedMetadata.landmarks.length === 21) {
                formData.append('landmarks_json', JSON.stringify(capturedMetadata.landmarks));
            }
        }
        if (currentMediaType === 'VIDEO' && Array.isArray(recordedLandmarkSequence) && recordedLandmarkSequence.length > 0) {
            formData.append('temporal_landmarks_json', JSON.stringify(recordedLandmarkSequence));
            let totalSec = accumulatedRecordingDurationMs / 1000.0;
            if (totalSec > 0) formData.append('duration', totalSec.toFixed(2));
        }

        const endpoint = currentMediaType === 'IMAGE' 
            ? `/api/models/${typeof MODEL_ID !== 'undefined' ? MODEL_ID : ''}/samples/capture-image`
            : `/api/models/${typeof MODEL_ID !== 'undefined' ? MODEL_ID : ''}/samples/capture-video`;

        const resp = await fetch(endpoint, {
            method: 'POST',
            body: formData
        });

        const data = await resp.json();

        if (!resp.ok) {
            throw new Error(data.detail || 'Server error while saving sample');
        }

        showToastNotification(`Hand sample saved successfully! [${data.label || 'Sign'} &bull; ${data.sign_meaning || ''}] added to dataset.`);
        refreshCaptureCollectionProgress();
        retakeMedia();
    } catch (err) {
        console.error('Save sample error:', err);
        alert('Failed to save sample: ' + err.message);
    } finally {
        if (btnSaveSample) {
            btnSaveSample.disabled = false;
            btnSaveSample.innerHTML = `<i class="bi bi-cloud-arrow-up-fill me-2"></i><span class="fw-semibold">Save Hand Sample</span>`;
        }
    }
}

async function handleMediaUpload(event) {
    event.preventDefault();
    const fileInput = document.getElementById('uploadFileInput');
    if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
        alert('Please select a file to upload.');
        return;
    }

    const file = fileInput.files[0];
    const isVid = file.type.startsWith('video') || file.name.endsWith('.mp4') || file.name.endsWith('.webm');
    const classId = targetClassSelect ? targetClassSelect.value : '';
    const participantId = targetParticipantSelect ? targetParticipantSelect.value : '';
    const notesInput = document.getElementById('sampleNotes');
    const notes = notesInput ? notesInput.value : '';

    const recType = 'ALL';
    const signMeaning = (document.getElementById('sampleSignMeaning')?.value || '').trim() || (targetClassSelect.selectedOptions[0]?.dataset.name || 'SIGN');
    const spokenOutput = signMeaning;
    const desc = notes;

    if (!classId) {
        alert('Please select a Sign Class.');
        return;
    }
    if (!participantId) {
        alert('Please select a Participant.');
        return;
    }

    const btnUpload = document.getElementById('btnUploadMedia');
    if (btnUpload) {
        btnUpload.disabled = true;
        btnUpload.innerHTML = `<span class="spinner-border spinner-border-sm me-2"></span>Uploading...`;
    }

    try {
        const formData = new FormData();
        formData.append('file', file);
        formData.append('class_id', classId);
        formData.append('participant_id', participantId);
        formData.append('notes', notes);
        formData.append('media_type', isVid ? 'VIDEO' : 'IMAGE');
        formData.append('recognition_type', recType);
        formData.append('sign_meaning', signMeaning);
        formData.append('spoken_text', spokenOutput);
        formData.append('description', desc);

        const endpoint = `/api/models/${typeof MODEL_ID !== 'undefined' ? MODEL_ID : ''}/samples/upload`;

        const resp = await fetch(endpoint, {
            method: 'POST',
            body: formData
        });

        const data = await resp.json();
        if (!resp.ok) {
            throw new Error(data.detail || 'Upload failed');
        }

        showToastNotification(`File uploaded successfully! [${data.label || 'Sign'} &bull; ${data.sign_meaning || ''}] saved.`);
        fileInput.value = '';
        refreshCaptureCollectionProgress();
    } catch (e) {
        alert('Error uploading media: ' + e.message);
    } finally {
        if (btnUpload) {
            btnUpload.disabled = false;
            btnUpload.innerHTML = `<i class="bi bi-cloud-arrow-up me-1"></i>Upload & Save Sample`;
        }
    }
}

async function refreshCaptureCollectionProgress() {
    const listEl = document.getElementById('captureProgressList');
    const badgeEl = document.getElementById('captureProgressSummaryBadge');
    const warnEl = document.getElementById('captureProgressWarning');
    if (!listEl || typeof MODEL_ID === 'undefined' || !MODEL_ID) return;

    try {
        const resp = await fetch(`/api/models/${MODEL_ID}/testing/dataset-audit`);
        if (!resp.ok) return;
        const data = await resp.json();
        const audit = data.audit || {};
        const validPerClass = audit.valid_patterns_per_class || {};
        const entries = Object.entries(validPerClass);

        if (badgeEl) {
            badgeEl.textContent = `${audit.valid_landmark_patterns || 0} Valid Patterns`;
            badgeEl.className = (audit.valid_landmark_patterns || 0) >= 10
                ? 'badge bg-success bg-opacity-25 text-success'
                : 'badge bg-info bg-opacity-25 text-info';
        }

        if (entries.length === 0) {
            listEl.innerHTML = `<span class="text-secondary fst-italic">No valid hand samples captured yet.</span>`;
        } else {
            const targetPerSign = 10;
            listEl.innerHTML = entries.map(([label, count]) => {
                const pct = Math.min(100, Math.round((count / targetPerSign) * 100));
                const barCls = count >= targetPerSign ? 'bg-success' : (count >= 5 ? 'bg-info' : 'bg-warning');
                return `
                    <div>
                        <div class="d-flex justify-content-between align-items-center">
                            <span class="text-light fw-semibold">${label}</span>
                            <span class="text-secondary font-monospace">${count} / ${targetPerSign} valid</span>
                        </div>
                        <div class="progress bg-black" style="height: 4px;">
                            <div class="progress-bar ${barCls}" style="width: ${pct}%;"></div>
                        </div>
                    </div>
                `;
            }).join('');
        }

        if (warnEl) {
            const warnings = audit.warnings || [];
            if (warnings.length > 0) {
                warnEl.innerHTML = `<i class="bi bi-exclamation-triangle me-1"></i>${warnings[0]}`;
                warnEl.classList.remove('d-none');
            } else {
                warnEl.classList.add('d-none');
            }
        }
    } catch (e) {
        console.debug('Collection progress fetch skipped:', e);
    }
}

function showToastNotification(msg) {
    const toastDiv = document.createElement('div');
    toastDiv.className = 'position-fixed bottom-0 end-0 p-3';
    toastDiv.style.zIndex = '1050';
    toastDiv.innerHTML = `
        <div class="toast align-items-center text-white bg-success border-0 show shadow" role="alert">
            <div class="d-flex">
                <div class="toast-body"><i class="bi bi-check-circle-fill me-2"></i>${msg}</div>
                <button type="button" class="btn-close btn-close-white me-2 m-auto" onclick="this.parentElement.parentElement.remove()"></button>
            </div>
        </div>
    `;
    document.body.appendChild(toastDiv);
    setTimeout(() => {
        toastDiv.remove();
    }, 4000);
}
