/**
 * SignBridge — Air Writing Recognition & Air-to-Speech Frontend Engine
 * Powers BOTH Capture Studio (mode='capture') and Testing / Live Air-to-Speech Studio (mode='testing').
 * Completely separate from ISL camera.js so existing Sign Language recognition is undisturbed.
 */
(function () {
    'use strict';

    // Core Mode & Configuration
    let mode = 'testing'; // 'capture' | 'testing'
    let modelId = '';
    let settings = {
        speechDelaySeconds: 2.0,
        autoSpeakEnabled: true,
        speechRate: 1.0,
        speechVolume: 1.0,
        confidenceThreshold: 0.45,
        openPalmConfirmMs: 500,
        strokeThickness: 12,
        autoConfirmAfterIdle: true,
        selfieMirror: true,
    };

    // Camera & MediaPipe State
    let mediaStream = null;
    let handsDetector = null;
    let mpRunning = false;
    let animFrameId = null;
    let isSendingToMp = false;
    let lastHandCount = 0;
    let physicalHandedness = 'Right';

    // Index Fingertip Smoothing & Virtual Pen FSM
    const EMA_ALPHA = 0.56;
    let smoothedTip = null; // { x, y } in [0, 1] canvas space
    let penMode = 'WAITING FOR HAND'; // 'WAITING FOR HAND' | 'IDLE' | 'DRAWING' | 'PEN LIFTED' | 'RECOGNIZING' | 'SPEAKING'
    let candidateGesture = null;
    let candidateFrames = 0;
    const GESTURE_DEBOUNCE_FRAMES = 2;

    // Open Palm Next Character Hold Timer
    let palmHoldStart = null;
    let palmConfirmedLocked = false;

    // Digital Canvas & Multi-Stroke State (Normalized coordinates [0, 1])
    let strokes = []; // [{ strokeIndex, source, points: [{x, y, t}] }]
    let activeStroke = null;
    let captureSessionStartMs = null;
    let isMouseDrawing = false;

    // Text Buffer, Recognition, Speech & Session History
    let textBuffer = '';
    let hasSpokenCurrentBuffer = false;
    let continueAfterSpeech = false;
    let isConfirming = false;
    let isSpeaking = false;
    let lastInactivityTickSourceMs = 0;
    let inactivityTimerInterval = null;
    let speechCountdownActive = false;
    let speechCountdownStartMs = 0;
    let sessionHistory = [];
    window._airSpeechUtterance = null;
    let cachedVoices = [];

    // DOM Cache
    let el = {};

    const HAND_CONNECTIONS = [
        [0, 1], [1, 2], [2, 3], [3, 4],
        [0, 5], [5, 6], [6, 7], [7, 8],
        [5, 9], [9, 10], [10, 11], [11, 12],
        [9, 13], [13, 14], [14, 15], [15, 16],
        [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
    ];

    function cacheElements() {
        const ids = [
            'airVideo', 'airOverlayCanvas', 'airDrawCanvas', 'airCursorCanvas',
            'airCameraStatus', 'airModeBadge', 'airHandStatus', 'airTipCoords',
            'airCameraSelect', 'airMirrorToggle', 'airStrokeCountBadge', 'airPalmProgressWrap',
            'airPalmProgressBar', 'airThicknessSlider', 'airThicknessVal',
            'airLastCharDisplay', 'airConfidenceBadge', 'airPreprocessPreview',
            'airRecognitionStatus', 'airTop3Container', 'airTextBufferInput',
            'airSpeechDelaySlider', 'airSpeechDelayVal', 'airAutoSpeakToggle',
            'airAutoConfirmToggle', 'airRateSlider', 'airRateVal',
            'airVolumeSlider', 'airVolumeVal', 'airConfSlider', 'airConfVal',
            'airCountdownBar', 'airCountdownText', 'airSpeechStatusBadge',
            'airSessionHistoryBody', 'airVoiceSelect', 'airCameraErrorOverlay',
            'airCameraErrorMsg', 'btnStartCamera', 'btnStopCamera',
            'captureClassSelect', 'captureParticipantSelect', 'captureNotesInput',
            'btnSaveAirSample', 'airPreviewModalImg', 'airSampleStatusText'
        ];
        ids.forEach((id) => {
            el[id] = document.getElementById(id);
        });
    }

    // -----------------------------------------------------------------------
    // Geometry & Finger Extension Helpers (Left/Right & Scale Invariant)
    // -----------------------------------------------------------------------

    function dist2D(a, b) {
        return Math.hypot(a.x - b.x, a.y - b.y);
    }

    function computeFingerExtensions(lms) {
        const wrist = lms[0];
        const idxExt = dist2D(wrist, lms[8]) > dist2D(wrist, lms[6]) * 1.14 && dist2D(wrist, lms[8]) > dist2D(wrist, lms[5]) * 1.30;
        const midExt = dist2D(wrist, lms[12]) > dist2D(wrist, lms[10]) * 1.14 && dist2D(wrist, lms[12]) > dist2D(wrist, lms[9]) * 1.30;
        const ringExt = dist2D(wrist, lms[16]) > dist2D(wrist, lms[14]) * 1.12;
        const pinkyExt = dist2D(wrist, lms[20]) > dist2D(wrist, lms[18]) * 1.12;
        return { index: idxExt, middle: midExt, ring: ringExt, pinky: pinkyExt };
    }

    function mapSelfieCoord(normX, normY) {
        const x = settings.selfieMirror ? (1.0 - normX) : normX;
        return {
            x: Math.max(0.01, Math.min(0.99, x)),
            y: Math.max(0.01, Math.min(0.99, normY)),
        };
    }

    function correctPhysicalHand(rawLabel) {
        const lbl = (rawLabel || 'Right');
        if (!settings.selfieMirror) return lbl;
        return lbl === 'Left' ? 'Right' : (lbl === 'Right' ? 'Left' : lbl);
    }

    // -----------------------------------------------------------------------
    // Digital Multi-Stroke Canvas Rendering (Zero Inter-Stroke Connecting Lines)
    // -----------------------------------------------------------------------

    function redrawStrokeCanvas() {
        const canvas = el.airDrawCanvas;
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        const w = canvas.width;
        const h = canvas.height;

        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, w, h);

        // Draw subtle writing baseline guides visually (excluded during export/preprocessing)
        ctx.save();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
        ctx.lineWidth = 1;
        ctx.setLineDash([6, 6]);
        ctx.beginPath();
        ctx.moveTo(0, h / 2);
        ctx.lineTo(w, h / 2);
        ctx.moveTo(w / 2, 0);
        ctx.lineTo(w / 2, h);
        ctx.stroke();
        ctx.restore();

        const all = activeStroke ? [...strokes, activeStroke] : strokes;
        ctx.save();
        ctx.strokeStyle = '#ffffff';
        ctx.fillStyle = '#ffffff';
        ctx.lineWidth = settings.strokeThickness;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';

        all.forEach((st) => {
            const pts = st.points || [];
            if (pts.length === 0) return;
            if (pts.length === 1) {
                ctx.beginPath();
                ctx.arc(pts[0].x * w, pts[0].y * h, settings.strokeThickness / 2, 0, Math.PI * 2);
                ctx.fill();
                return;
            }
            ctx.beginPath();
            ctx.moveTo(pts[0].x * w, pts[0].y * h);
            for (let i = 1; i < pts.length - 1; i++) {
                const mx = ((pts[i].x + pts[i + 1].x) * 0.5) * w;
                const my = ((pts[i].y + pts[i + 1].y) * 0.5) * h;
                ctx.quadraticCurveTo(pts[i].x * w, pts[i].y * h, mx, my);
            }
            const last = pts[pts.length - 1];
            ctx.lineTo(last.x * w, last.y * h);
            ctx.stroke();
        });
        ctx.restore();

        if (el.airStrokeCountBadge) {
            el.airStrokeCountBadge.textContent = `Strokes: ${all.length}`;
        }
    }

    function drawCursorOverlay(tipNorm, stateLabel) {
        const c = el.airCursorCanvas;
        if (!c) return;
        const ctx = c.getContext('2d');
        ctx.clearRect(0, 0, c.width, c.height);
        if (!tipNorm) return;

        const px = tipNorm.x * c.width;
        const py = tipNorm.y * c.height;

        ctx.save();
        if (stateLabel === 'DRAWING') {
            ctx.fillStyle = '#00ff88';
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(px, py, Math.max(5, settings.strokeThickness * 0.55), 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
        } else if (stateLabel === 'PEN LIFTED') {
            ctx.strokeStyle = '#ffc107';
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.arc(px, py, 11, 0, Math.PI * 2);
            ctx.stroke();
        } else {
            ctx.strokeStyle = '#38bdf8';
            ctx.lineWidth = 2;
            ctx.setLineDash([3, 3]);
            ctx.beginPath();
            ctx.arc(px, py, 10, 0, Math.PI * 2);
            ctx.stroke();
        }
        ctx.restore();
    }

    function getCleanRenderedDataUrl() {
        const off = document.createElement('canvas');
        off.width = 256;
        off.height = 256;
        const ctx = off.getContext('2d');
        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, 256, 256);

        const all = getCompletedStrokesPayload();
        ctx.strokeStyle = '#ffffff';
        ctx.fillStyle = '#ffffff';
        ctx.lineWidth = Math.max(8, Math.round(settings.strokeThickness * (256 / 480)));
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';

        all.forEach((st) => {
            const pts = st.points || [];
            if (!pts.length) return;
            if (pts.length === 1) {
                ctx.beginPath();
                ctx.arc(pts[0].x * 256, pts[0].y * 256, ctx.lineWidth / 2, 0, Math.PI * 2);
                ctx.fill();
                return;
            }
            ctx.beginPath();
            ctx.moveTo(pts[0].x * 256, pts[0].y * 256);
            for (let i = 1; i < pts.length; i++) {
                ctx.lineTo(pts[i].x * 256, pts[i].y * 256);
            }
            ctx.stroke();
        });
        return off.toDataURL('image/png');
    }

    function finalizeActiveStroke() {
        if (activeStroke && activeStroke.points.length > 0) {
            strokes.push(activeStroke);
            activeStroke = null;
            redrawStrokeCanvas();
        }
    }

    function getCompletedStrokesPayload() {
        const list = [...strokes];
        if (activeStroke && activeStroke.points.length > 0) {
            list.push(activeStroke);
        }
        return list.map((s, idx) => ({
            stroke_index: idx,
            source: s.source || 'air',
            points: s.points || [],
        }));
    }

    function addPointToCurrentStroke(xNorm, yNorm, source = 'air') {
        const now = performance.now();
        if (captureSessionStartMs === null) captureSessionStartMs = now;

        // If automatic speech already finished previous buffer and user did not click Continue Text,
        // start a fresh buffer cleanly while keeping prior spoken text in Session History.
        if (mode === 'testing' && hasSpokenCurrentBuffer && !continueAfterSpeech && strokes.length === 0 && !activeStroke) {
            textBuffer = '';
            hasSpokenCurrentBuffer = false;
            syncTextBufferUI();
        }

        if (!activeStroke) {
            activeStroke = { strokeIndex: strokes.length, source, points: [] };
        }
        const pts = activeStroke.points;
        if (pts.length > 0) {
            const last = pts[pts.length - 1];
            if (Math.hypot(xNorm - last.x, yNorm - last.y) < 0.004) {
                return; // Skip negligible micro-jitter
            }
        }
        pts.push({
            x: Number(xNorm.toFixed(4)),
            y: Number(yNorm.toFixed(4)),
            t: Math.round(now - captureSessionStartMs),
        });
        cancelPendingSpeechTimer();
        redrawStrokeCanvas();
    }

    // -----------------------------------------------------------------------
    // Mode Badges & Inactivity Speech Timer (Mandatory 2-Second Speech Feature)
    // -----------------------------------------------------------------------

    function setPenModeDisplay(newMode) {
        if (isSpeaking) newMode = 'SPEAKING';
        else if (isConfirming) newMode = 'RECOGNIZING';

        penMode = newMode;
        if (!el.airModeBadge) return;

        const clsMap = {
            'DRAWING': 'badge bg-success fs-6 px-3 py-2',
            'PEN LIFTED': 'badge bg-warning text-dark fs-6 px-3 py-2',
            'WAITING FOR HAND': 'badge bg-secondary fs-6 px-3 py-2',
            'RECOGNIZING': 'badge bg-info text-dark fs-6 px-3 py-2',
            'SPEAKING': 'badge bg-primary fs-6 px-3 py-2',
            'IDLE': 'badge bg-dark border border-secondary text-light fs-6 px-3 py-2',
        };
        el.airModeBadge.className = clsMap[newMode] || clsMap['IDLE'];
        el.airModeBadge.textContent = newMode;
    }

    function cancelPendingSpeechTimer() {
        speechCountdownActive = false;
        speechCountdownStartMs = 0;
        if (el.airCountdownBar) el.airCountdownBar.style.width = '0%';
        if (el.airCountdownText) el.airCountdownText.textContent = 'Idle';
    }

    function touchActivityForSpeechTimer() {
        if (mode !== 'testing') return;
        const hasPendingCanvas = (strokes.length > 0 || (activeStroke && activeStroke.points.length > 0));
        const hasUnspokenText = (textBuffer.trim().length > 0 && !hasSpokenCurrentBuffer);
        if (!settings.autoSpeakEnabled) {
            cancelPendingSpeechTimer();
            return;
        }
        if (isConfirming || isSpeaking || penMode === 'DRAWING' || isMouseDrawing || palmHoldStart !== null) {
            cancelPendingSpeechTimer();
            return;
        }
        if (hasUnspokenText || (hasPendingCanvas && settings.autoConfirmAfterIdle)) {
            if (!speechCountdownActive) {
                speechCountdownActive = true;
                speechCountdownStartMs = performance.now();
            }
        } else {
            cancelPendingSpeechTimer();
        }
    }

    function startSpeechTimerLoop() {
        if (inactivityTimerInterval) clearInterval(inactivityTimerInterval);
        inactivityTimerInterval = setInterval(async () => {
            if (mode !== 'testing' || !settings.autoSpeakEnabled) return;

            const hasPendingCanvas = (strokes.length > 0 || (activeStroke && activeStroke.points.length > 0));
            const hasUnspokenText = (textBuffer.trim().length > 0 && !hasSpokenCurrentBuffer);

            if (isConfirming || isSpeaking || penMode === 'DRAWING' || isMouseDrawing || palmHoldStart !== null) {
                cancelPendingSpeechTimer();
                return;
            }
            if (!hasUnspokenText && !(hasPendingCanvas && settings.autoConfirmAfterIdle)) {
                cancelPendingSpeechTimer();
                return;
            }

            if (!speechCountdownActive) {
                speechCountdownActive = true;
                speechCountdownStartMs = performance.now();
            }

            const delayMs = Math.max(500, settings.speechDelaySeconds * 1000);
            const elapsed = performance.now() - speechCountdownStartMs;
            const remainingSec = Math.max(0, (delayMs - elapsed) / 1000);
            const pct = Math.min(100, (elapsed / delayMs) * 100);

            if (el.airCountdownBar) el.airCountdownBar.style.width = `${pct.toFixed(0)}%`;
            if (el.airCountdownText) el.airCountdownText.textContent = `${remainingSec.toFixed(1)}s`;

            if (elapsed >= delayMs) {
                cancelPendingSpeechTimer();
                // Scenario C: If final character strokes remain on canvas when user stops, recognize cleanly first!
                if (hasPendingCanvas && settings.autoConfirmAfterIdle) {
                    finalizeActiveStroke();
                    const res = await confirmCurrentCharacter('auto_idle');
                    // Only automatically speak if the finalized character succeeded (never speak invalid/uncertain input!)
                    if (res && res.recognized && textBuffer.trim() && !hasSpokenCurrentBuffer) {
                        speakTextBuffer(false);
                    }
                } else if (hasUnspokenText) {
                    speakTextBuffer(false);
                }
            }
        }, 100);
    }

    // -----------------------------------------------------------------------
    // Text-to-Speech (Reusing Web Speech API Architecture from SignBridge)
    // -----------------------------------------------------------------------

    function loadVoices() {
        if (!('speechSynthesis' in window)) return;
        cachedVoices = window.speechSynthesis.getVoices() || [];
        if (el.airVoiceSelect) {
            const prev = el.airVoiceSelect.value;
            el.airVoiceSelect.innerHTML = '<option value="">Auto English Voice</option>';
            cachedVoices
                .filter((v) => /^en/i.test(v.lang))
                .concat(cachedVoices.filter((v) => !/^en/i.test(v.lang)))
                .forEach((v) => {
                    const opt = document.createElement('option');
                    opt.value = v.name;
                    opt.textContent = `${v.name} (${v.lang})`;
                    el.airVoiceSelect.appendChild(opt);
                });
            if (prev) el.airVoiceSelect.value = prev;
        }
    }

    function updateSpeechBadge(stateText, cls) {
        if (!el.airSpeechStatusBadge) return;
        el.airSpeechStatusBadge.className = `badge ${cls}`;
        el.airSpeechStatusBadge.textContent = stateText;
    }

    function unlockSpeechOnUserGesture() {
        if ('speechSynthesis' in window) {
            try {
                window.speechSynthesis.getVoices();
                if (window.speechSynthesis.paused) window.speechSynthesis.resume();
            } catch (_) {}
        }
    }

    function speakTextBuffer(forceManual = false) {
        if (!('speechSynthesis' in window) || typeof SpeechSynthesisUtterance === 'undefined') {
            updateSpeechBadge('Speech Not Supported', 'bg-danger');
            return;
        }
        const text = (el.airTextBufferInput ? el.airTextBufferInput.value : textBuffer).trim();
        if (!text) {
            if (forceManual) updateSpeechBadge('Buffer Empty', 'bg-warning text-dark');
            return;
        }
        if (!forceManual && hasSpokenCurrentBuffer) {
            return;
        }
        // Single character stays uppercase nicely or natural word pronunciation (e.g. HELLO -> Hello)
        const spokenPhrase = text.length > 1 ? text.toLowerCase() : text.toUpperCase();

        const synth = window.speechSynthesis;
        const voices = cachedVoices.length ? cachedVoices : (synth.getVoices() || []);
        const chosenName = el.airVoiceSelect?.value || '';
        const chosenVoice = (chosenName && voices.find((v) => v.name === chosenName))
            || voices.find((v) => v.lang.toLowerCase() === 'en-in')
            || voices.find((v) => /^en/i.test(v.lang))
            || voices[0]
            || null;

        const utt = new SpeechSynthesisUtterance(spokenPhrase);
        utt.lang = chosenVoice ? chosenVoice.lang : 'en-US';
        if (chosenVoice) utt.voice = chosenVoice;
        utt.rate = settings.speechRate;
        utt.volume = settings.speechVolume;
        utt.pitch = 1.0;

        window._airSpeechUtterance = utt;

        utt.onstart = () => {
            isSpeaking = true;
            setPenModeDisplay('SPEAKING');
            updateSpeechBadge(`Speaking "${text}"`, 'bg-primary');
        };
        utt.onend = () => {
            isSpeaking = false;
            hasSpokenCurrentBuffer = true;
            continueAfterSpeech = false;
            setPenModeDisplay(lastHandCount > 0 ? 'IDLE' : 'WAITING FOR HAND');
            updateSpeechBadge(`Spoke: "${text}"`, 'bg-success');
            if (window._airSpeechUtterance === utt) window._airSpeechUtterance = null;
            recordSessionHistory(text, forceManual ? 'Manual Speak' : 'Auto 2s Speech');
        };
        utt.onerror = (evt) => {
            isSpeaking = false;
            if (evt?.error === 'canceled' || evt?.error === 'interrupted') {
                updateSpeechBadge('Cancelled', 'bg-secondary');
            } else {
                updateSpeechBadge(`Error: ${evt?.error || 'unknown'}`, 'bg-danger');
            }
            setPenModeDisplay(lastHandCount > 0 ? 'IDLE' : 'WAITING FOR HAND');
        };

        hasSpokenCurrentBuffer = true; // Prevent duplicate queuing while utterance spins up

        const dispatch = () => {
            if (synth.paused) synth.resume();
            synth.speak(utt);
            setTimeout(() => { if (synth.paused) synth.resume(); }, 100);
        };
        if (synth.speaking || synth.pending) {
            synth.cancel();
            setTimeout(dispatch, 80);
        } else {
            dispatch();
        }
    }

    function recordSessionHistory(text, triggerType) {
        const entry = {
            time: new Date().toLocaleTimeString(),
            text,
            triggerType,
        };
        sessionHistory.unshift(entry);
        if (sessionHistory.length > 25) sessionHistory.pop();
        renderSessionHistory();
    }

    function renderSessionHistory() {
        if (!el.airSessionHistoryBody) return;
        if (sessionHistory.length === 0) {
            el.airSessionHistoryBody.innerHTML = '<tr><td colspan="4" class="text-center text-secondary py-3 small">No spoken entries in this session yet.</td></tr>';
            return;
        }
        el.airSessionHistoryBody.innerHTML = sessionHistory.map((row, i) => `
            <tr>
                <td class="ps-3 text-secondary small">${row.time}</td>
                <td class="fw-bold text-white">${escapeHtml(row.text)}</td>
                <td><span class="badge bg-dark border border-secondary border-opacity-50 text-info">${escapeHtml(row.triggerType)}</span></td>
                <td class="text-end pe-3">
                    <button class="btn btn-sm btn-outline-primary" onclick="AirWritingApp.replayHistory(${i})">
                        <i class="bi bi-volume-up"></i>
                    </button>
                </td>
            </tr>
        `).join('');
    }

    function escapeHtml(str) {
        return String(str).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    }

    // -----------------------------------------------------------------------
    // Character Recognition & Text Buffer Management
    // -----------------------------------------------------------------------

    function syncTextBufferUI() {
        if (el.airTextBufferInput) {
            el.airTextBufferInput.value = textBuffer;
        }
    }

    function appendCharacterToBuffer(ch) {
        if (!ch) return;
        if (hasSpokenCurrentBuffer && !continueAfterSpeech) {
            textBuffer = '';
            hasSpokenCurrentBuffer = false;
        }
        // Consecutive identical characters (e.g., L then L in HELLO) MUST be preserved!
        textBuffer += String(ch).toUpperCase();
        hasSpokenCurrentBuffer = false;
        syncTextBufferUI();
        touchActivityForSpeechTimer();
    }

    async function confirmCurrentCharacter(triggerSource = 'button') {
        if (isConfirming) return null;
        finalizeActiveStroke();
        const strokePayload = getCompletedStrokesPayload();
        if (strokePayload.length === 0) {
            if (triggerSource === 'button' && el.airRecognitionStatus) {
                el.airRecognitionStatus.innerHTML = '<span class="text-warning">Canvas is empty. Draw a letter first.</span>';
            }
            return null;
        }
        if (!modelId) {
            showToast('Select a trained Air Writing model first.', 'error');
            return null;
        }

        isConfirming = true;
        cancelPendingSpeechTimer();
        setPenModeDisplay('RECOGNIZING');

        try {
            const resp = await fetch(`/api/air-writing/models/${modelId}/testing/predict`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model_id: modelId,
                    strokes: strokePayload,
                    confidence_threshold: settings.confidenceThreshold,
                    input_source: triggerSource === 'mouse' ? 'mouse' : 'air',
                }),
            });
            const data = await resp.json();

            if (data.preprocessed_preview_base64 && el.airPreprocessPreview) {
                el.airPreprocessPreview.src = data.preprocessed_preview_base64;
                el.airPreprocessPreview.classList.remove('d-none');
            }

            if (!resp.ok || data.status === 'MODEL_NOT_TRAINED') {
                if (el.airRecognitionStatus) {
                    el.airRecognitionStatus.innerHTML = `<span class="text-danger">${escapeHtml(data.message || data.detail || 'Model not trained yet')}</span>`;
                }
                return data;
            }

            if (data.status === 'INVALID_DRAWING') {
                if (el.airLastCharDisplay) el.airLastCharDisplay.textContent = '?';
                if (el.airConfidenceBadge) {
                    el.airConfidenceBadge.className = 'badge bg-warning text-dark';
                    el.airConfidenceBadge.textContent = 'Invalid Drawing';
                }
                if (el.airRecognitionStatus) {
                    el.airRecognitionStatus.innerHTML = `<span class="text-warning">${escapeHtml(data.message)}</span>`;
                }
                if (el.airTop3Container) el.airTop3Container.innerHTML = '';
                clearCurrentCharacter();
                return data;
            }

            renderTop3Alternatives(data.top_predictions || []);

            if (data.status === 'LOW_CONFIDENCE' || !data.recognized) {
                if (el.airLastCharDisplay) el.airLastCharDisplay.textContent = '?';
                if (el.airConfidenceBadge) {
                    el.airConfidenceBadge.className = 'badge bg-warning text-dark';
                    el.airConfidenceBadge.textContent = `Low Confidence (${(data.confidence * 100).toFixed(1)}%)`;
                }
                if (el.airRecognitionStatus) {
                    el.airRecognitionStatus.innerHTML = '<span class="text-warning fw-semibold">Character not recognized — retry or pick an alternative below</span>';
                }
                clearCurrentCharacter();
                return data;
            }

            // Recognized cleanly!
            const ch = data.character;
            if (el.airLastCharDisplay) el.airLastCharDisplay.textContent = ch;
            if (el.airConfidenceBadge) {
                el.airConfidenceBadge.className = 'badge bg-success';
                el.airConfidenceBadge.textContent = `${(data.confidence * 100).toFixed(1)}% (${data.inference_time_ms} ms)`;
            }
            if (el.airRecognitionStatus) {
                el.airRecognitionStatus.innerHTML = `<span class="text-success fw-semibold">Appended '${escapeHtml(ch)}' (${escapeHtml(data.model_version || '')})</span>`;
            }

            appendCharacterToBuffer(ch);
            clearCurrentCharacter();
            return data;
        } catch (err) {
            if (el.airRecognitionStatus) {
                el.airRecognitionStatus.innerHTML = `<span class="text-danger">Inference failed: ${escapeHtml(err.message)}</span>`;
            }
            return null;
        } finally {
            isConfirming = false;
            setPenModeDisplay(lastHandCount > 0 ? 'IDLE' : 'WAITING FOR HAND');
            touchActivityForSpeechTimer();
        }
    }

    function renderTop3Alternatives(top3) {
        if (!el.airTop3Container) return;
        if (!top3 || top3.length === 0) {
            el.airTop3Container.innerHTML = '';
            return;
        }
        el.airTop3Container.innerHTML = top3.map((item) => `
            <button type="button" class="btn btn-sm btn-outline-info d-flex align-items-center gap-1"
                onclick="AirWritingApp.pickAlternative('${escapeHtml(item.label)}')">
                <span class="fw-bold">${escapeHtml(item.label)}</span>
                <span class="small opacity-75">${(item.confidence * 100).toFixed(0)}%</span>
            </button>
        `).join('');
    }

    // -----------------------------------------------------------------------
    // Capture Studio Dataset Sample Saving
    // -----------------------------------------------------------------------

    async function previewCaptureSample() {
        finalizeActiveStroke();
        const strokePayload = getCompletedStrokesPayload();
        if (!strokePayload.length) {
            showToast('Draw the character first before previewing.', 'error');
            return;
        }
        if (!modelId) {
            showToast('Create/select an Air Writing model first.', 'error');
            return;
        }
        const resp = await fetch(`/api/air-writing/models/${modelId}/samples/preview`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model_id: modelId, strokes: strokePayload }),
        });
        const data = await resp.json();
        if (!resp.ok) {
            showToast(data.detail || 'Preview failed', 'error');
            return;
        }
        if (el.airPreprocessPreview) {
            el.airPreprocessPreview.src = data.preprocessed_preview_base64;
            el.airPreprocessPreview.classList.remove('d-none');
        }
        showToast('Preprocessed 64x64 preview ready!', 'success');
    }

    async function saveCapturedSample() {
        finalizeActiveStroke();
        const strokePayload = getCompletedStrokesPayload();
        if (!strokePayload.length) {
            showToast('Canvas is empty. Draw the alphabet character first.', 'error');
            return;
        }
        const classId = el.captureClassSelect?.value;
        const participantId = el.captureParticipantSelect?.value;
        if (!classId || !participantId) {
            showToast('Select both an Alphabet Class and a Participant.', 'error');
            return;
        }

        const btn = el.btnSaveAirSample;
        if (btn) {
            btn.disabled = true;
            btn.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span>Saving...';
        }

        try {
            const fd = new FormData();
            fd.append('class_id', classId);
            fd.append('participant_id', participantId);
            fd.append('strokes_json', JSON.stringify(strokePayload));
            fd.append('handedness', physicalHandedness);
            const hasAir = strokePayload.some((s) => s.source === 'air');
            fd.append('capture_source', hasAir ? 'air' : 'mouse');
            const dur = captureSessionStartMs ? (performance.now() - captureSessionStartMs) : 0;
            fd.append('capture_duration_ms', String(Math.round(dur)));
            fd.append('notes', el.captureNotesInput?.value || '');
            fd.append('canvas_image_base64', getCleanRenderedDataUrl());

            const resp = await fetch(`/api/air-writing/models/${modelId}/samples/capture`, {
                method: 'POST',
                body: fd,
            });
            const data = await resp.json();
            if (!resp.ok) throw new Error(data.detail || 'Save failed');

            showToast(`Saved sample for '${data.label}' (${data.stroke_count} stroke(s))!`, 'success');
            if (data.preprocessed_preview_base64 && el.airPreprocessPreview) {
                el.airPreprocessPreview.src = data.preprocessed_preview_base64;
                el.airPreprocessPreview.classList.remove('d-none');
            }
            clearCurrentCharacter();
            if (typeof window.refreshAirClassCounts === 'function') {
                window.refreshAirClassCounts();
            }
        } catch (err) {
            showToast(err.message, 'error');
        } finally {
            if (btn) {
                btn.disabled = false;
                btn.innerHTML = '<i class="bi bi-cloud-check-fill me-1"></i>Save Sample';
            }
        }
    }

    // -----------------------------------------------------------------------
    // Canvas Controls
    // -----------------------------------------------------------------------

    function undoLastStroke() {
        if (activeStroke) {
            activeStroke = null;
        } else if (strokes.length > 0) {
            strokes.pop();
        }
        redrawStrokeCanvas();
        touchActivityForSpeechTimer();
    }

    function clearCurrentCharacter() {
        strokes = [];
        activeStroke = null;
        captureSessionStartMs = null;
        redrawStrokeCanvas();
        if (mode === 'testing') touchActivityForSpeechTimer();
    }

    function resetWritingSession() {
        clearCurrentCharacter();
        textBuffer = '';
        hasSpokenCurrentBuffer = false;
        continueAfterSpeech = false;
        cancelPendingSpeechTimer();
        syncTextBufferUI();
        if (el.airLastCharDisplay) el.airLastCharDisplay.textContent = '--';
        if (el.airConfidenceBadge) {
            el.airConfidenceBadge.className = 'badge bg-dark border border-secondary text-secondary';
            el.airConfidenceBadge.textContent = 'Ready';
        }
        if (el.airTop3Container) el.airTop3Container.innerHTML = '';
        if (el.airRecognitionStatus) {
            el.airRecognitionStatus.innerHTML = '<span class="text-secondary">Session reset. Draw a character in the air or with your mouse.</span>';
        }
    }

    // -----------------------------------------------------------------------
    // Mouse / Touch Drawing Fallback on Canvas
    // -----------------------------------------------------------------------

    function bindCanvasPointerEvents() {
        const c = el.airCursorCanvas || el.airDrawCanvas;
        if (!c) return;

        function getNormPos(evt) {
            const rect = c.getBoundingClientRect();
            const clientX = evt.touches ? evt.touches[0].clientX : evt.clientX;
            const clientY = evt.touches ? evt.touches[0].clientY : evt.clientY;
            return {
                x: Math.max(0.01, Math.min(0.99, (clientX - rect.left) / rect.width)),
                y: Math.max(0.01, Math.min(0.99, (clientY - rect.top) / rect.height)),
            };
        }

        c.addEventListener('pointerdown', (e) => {
            if (isConfirming) return;
            isMouseDrawing = true;
            c.setPointerCapture(e.pointerId);
            const pos = getNormPos(e);
            addPointToCurrentStroke(pos.x, pos.y, 'mouse');
        });
        c.addEventListener('pointermove', (e) => {
            if (!isMouseDrawing) return;
            const pos = getNormPos(e);
            addPointToCurrentStroke(pos.x, pos.y, 'mouse');
        });
        const endPointer = () => {
            if (!isMouseDrawing) return;
            isMouseDrawing = false;
            finalizeActiveStroke();
            touchActivityForSpeechTimer();
        };
        c.addEventListener('pointerup', endPointer);
        c.addEventListener('pointercancel', endPointer);
    }

    // -----------------------------------------------------------------------
    // MediaPipe Hands Tracking Loop (Real-Time Fingertip + Virtual Pen)
    // -----------------------------------------------------------------------

    function initMediaPipeHands() {
        if (typeof Hands === 'undefined') {
            console.warn('[AirWriting] MediaPipe Hands script unavailable.');
            return false;
        }
        if (handsDetector) return true;
        handsDetector = new Hands({
            locateFile: (file) => `/static/vendor/mediapipe/${file}`,
        });
        handsDetector.setOptions({
            maxNumHands: 1,
            modelComplexity: 0,
            minDetectionConfidence: 0.50,
            minTrackingConfidence: 0.45,
        });
        handsDetector.onResults(onMediaPipeResults);
        return true;
    }

    function onMediaPipeResults(results) {
        const ov = el.airOverlayCanvas;
        if (!ov || !el.airVideo) return;
        const vw = el.airVideo.videoWidth || 640;
        const vh = el.airVideo.videoHeight || 480;
        if (ov.width !== vw || ov.height !== vh) {
            ov.width = vw;
            ov.height = vh;
        }

        const ctx = ov.getContext('2d');
        ctx.clearRect(0, 0, vw, vh);

        const handsList = results.multiHandLandmarks || [];
        lastHandCount = handsList.length;

        if (handsList.length === 0) {
            smoothedTip = null;
            candidateGesture = null;
            candidateFrames = 0;
            palmHoldStart = null;
            if (el.airPalmProgressWrap) el.airPalmProgressWrap.classList.add('d-none');
            finalizeActiveStroke();
            drawCursorOverlay(null, 'WAITING FOR HAND');
            if (el.airHandStatus) {
                el.airHandStatus.className = 'badge bg-secondary';
                el.airHandStatus.textContent = 'No Hand Detected';
            }
            if (el.airTipCoords) el.airTipCoords.textContent = 'Index Tip: --';
            setPenModeDisplay('WAITING FOR HAND');
            touchActivityForSpeechTimer();
            return;
        }

        const lms = handsList[0];
        const rawHand = results.multiHandedness?.[0]?.label || 'Right';
        physicalHandedness = correctPhysicalHand(rawHand);

        // Draw camera landmark overlay (handling selfie mirror cleanly)
        ctx.save();
        if (settings.selfieMirror) {
            ctx.translate(vw, 0);
            ctx.scale(-1, 1);
        }
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.75)';
        ctx.lineWidth = 2;
        HAND_CONNECTIONS.forEach(([i, j]) => {
            const a = lms[i];
            const b = lms[j];
            ctx.beginPath();
            ctx.moveTo(a.x * vw, a.y * vh);
            ctx.lineTo(b.x * vw, b.y * vh);
            ctx.stroke();
        });
        lms.forEach((pt, idx) => {
            ctx.fillStyle = idx === 8 ? '#00ff88' : '#38bdf8';
            ctx.beginPath();
            ctx.arc(pt.x * vw, pt.y * vh, idx === 8 ? 7 : 3, 0, Math.PI * 2);
            ctx.fill();
        });
        ctx.restore();

        // Smooth Index Fingertip (Landmark 8)
        const mappedTip = mapSelfieCoord(lms[8].x, lms[8].y);
        if (!smoothedTip) {
            smoothedTip = mappedTip;
        } else {
            const jump = Math.hypot(mappedTip.x - smoothedTip.x, mappedTip.y - smoothedTip.y);
            // Clamp wild single-frame outlier jump while allowing normal fast writing
            const alpha = jump > 0.25 ? 0.25 : EMA_ALPHA;
            smoothedTip = {
                x: smoothedTip.x + alpha * (mappedTip.x - smoothedTip.x),
                y: smoothedTip.y + alpha * (mappedTip.y - smoothedTip.y),
            };
        }

        if (el.airHandStatus) {
            el.airHandStatus.className = 'badge bg-success';
            el.airHandStatus.textContent = `Hand: ${physicalHandedness}`;
        }
        if (el.airTipCoords) {
            el.airTipCoords.textContent = `Index Tip: (${(smoothedTip.x * 100).toFixed(0)}%, ${(smoothedTip.y * 100).toFixed(0)}%)`;
        }

        // Virtual Pen Gesture Classification with Stability Debounce
        const ext = computeFingerExtensions(lms);
        let rawGesture = 'IDLE';
        const isOpenPalm = ext.index && ext.middle && ext.ring && ext.pinky;
        const hasExistingStrokes = (strokes.length > 0 || (activeStroke && activeStroke.points.length > 0));

        if (mode === 'testing' && isOpenPalm && hasExistingStrokes) {
            rawGesture = 'PALM_CONFIRM';
        } else if (ext.index && !ext.middle) {
            rawGesture = 'DRAWING';
        } else if (ext.index && ext.middle) {
            rawGesture = 'PEN LIFTED';
        }

        if (rawGesture === candidateGesture) {
            candidateFrames++;
        } else {
            candidateGesture = rawGesture;
            candidateFrames = 1;
        }
        if (candidateFrames < GESTURE_DEBOUNCE_FRAMES) {
            drawCursorOverlay(smoothedTip, penMode);
            return;
        }

        // Handle Debounced State Actions
        if (rawGesture === 'PALM_CONFIRM') {
            finalizeActiveStroke();
            drawCursorOverlay(smoothedTip, 'PEN LIFTED');
            setPenModeDisplay('PEN LIFTED');
            cancelPendingSpeechTimer();

            if (!palmConfirmedLocked) {
                if (palmHoldStart === null) palmHoldStart = performance.now();
                const heldMs = performance.now() - palmHoldStart;
                const pct = Math.min(100, (heldMs / settings.openPalmConfirmMs) * 100);
                if (el.airPalmProgressWrap) el.airPalmProgressWrap.classList.remove('d-none');
                if (el.airPalmProgressBar) el.airPalmProgressBar.style.width = `${pct.toFixed(0)}%`;
                if (heldMs >= settings.openPalmConfirmMs) {
                    palmConfirmedLocked = true;
                    palmHoldStart = null;
                    if (el.airPalmProgressWrap) el.airPalmProgressWrap.classList.add('d-none');
                    confirmCurrentCharacter('gesture');
                }
            }
            return;
        }

        palmHoldStart = null;
        if (!isOpenPalm) palmConfirmedLocked = false;
        if (el.airPalmProgressWrap) el.airPalmProgressWrap.classList.add('d-none');

        if (rawGesture === 'DRAWING') {
            setPenModeDisplay('DRAWING');
            drawCursorOverlay(smoothedTip, 'DRAWING');
            addPointToCurrentStroke(smoothedTip.x, smoothedTip.y, 'air');
        } else if (rawGesture === 'PEN LIFTED') {
            finalizeActiveStroke();
            setPenModeDisplay('PEN LIFTED');
            drawCursorOverlay(smoothedTip, 'PEN LIFTED');
            touchActivityForSpeechTimer();
        } else {
            finalizeActiveStroke();
            setPenModeDisplay('IDLE');
            drawCursorOverlay(smoothedTip, 'IDLE');
            touchActivityForSpeechTimer();
        }
    }

    async function detectionTick() {
        if (!mpRunning) return;
        if (el.airVideo && el.airVideo.readyState >= 2 && handsDetector && !isSendingToMp) {
            isSendingToMp = true;
            try {
                await handsDetector.send({ image: el.airVideo });
            } catch (e) {
                console.warn('[AirWriting] MediaPipe frame error:', e);
            } finally {
                isSendingToMp = false;
            }
        }
        animFrameId = requestAnimationFrame(detectionTick);
    }

    async function enumerateCameras() {
        if (!navigator.mediaDevices?.enumerateDevices || !el.airCameraSelect) return;
        const devs = await navigator.mediaDevices.enumerateDevices();
        const vids = devs.filter((d) => d.kind === 'videoinput');
        el.airCameraSelect.innerHTML = '';
        vids.forEach((d, idx) => {
            const opt = document.createElement('option');
            opt.value = d.deviceId;
            opt.textContent = d.label || `Camera ${idx + 1}`;
            el.airCameraSelect.appendChild(opt);
        });
    }

    async function startCamera(deviceId = null) {
        unlockSpeechOnUserGesture();
        stopCamera(false);
        if (el.airCameraErrorOverlay) el.airCameraErrorOverlay.classList.add('d-none');

        try {
            if (!initMediaPipeHands()) {
                throw new Error('MediaPipe Hands script not loaded.');
            }
            const constraints = {
                video: deviceId
                    ? { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
                    : { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
                audio: false,
            };
            mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
            mediaStream.getVideoTracks().forEach((tr) => {
                tr.onended = () => {
                    stopCamera(true);
                    if (el.airCameraErrorOverlay) el.airCameraErrorOverlay.classList.remove('d-none');
                    if (el.airCameraErrorMsg) el.airCameraErrorMsg.textContent = 'Camera disconnected.';
                };
            });

            if (el.airVideo) {
                el.airVideo.srcObject = mediaStream;
                el.airVideo.style.transform = settings.selfieMirror ? 'scaleX(-1)' : 'none';
                await el.airVideo.play();
            }
            await enumerateCameras();
            if (el.airCameraStatus) {
                el.airCameraStatus.className = 'badge bg-success';
                el.airCameraStatus.textContent = 'Camera Active';
            }
            if (el.btnStartCamera) el.btnStartCamera.classList.add('d-none');
            if (el.btnStopCamera) el.btnStopCamera.classList.remove('d-none');
            mpRunning = true;
            setPenModeDisplay('WAITING FOR HAND');
            detectionTick();
        } catch (err) {
            if (el.airCameraStatus) {
                el.airCameraStatus.className = 'badge bg-danger';
                el.airCameraStatus.textContent = 'Camera Error';
            }
            if (el.airCameraErrorOverlay) el.airCameraErrorOverlay.classList.remove('d-none');
            if (el.airCameraErrorMsg) el.airCameraErrorMsg.textContent = err.message || 'Could not access webcam.';
        }
    }

    function stopCamera(updateBadge = true) {
        mpRunning = false;
        if (animFrameId) {
            cancelAnimationFrame(animFrameId);
            animFrameId = null;
        }
        if (mediaStream) {
            mediaStream.getTracks().forEach((t) => t.stop());
            mediaStream = null;
        }
        if (el.airVideo) el.airVideo.srcObject = null;
        if (updateBadge && el.airCameraStatus) {
            el.airCameraStatus.className = 'badge bg-secondary';
            el.airCameraStatus.textContent = 'Camera Off';
        }
        if (el.btnStartCamera) el.btnStartCamera.classList.remove('d-none');
        if (el.btnStopCamera) el.btnStopCamera.classList.add('d-none');
        setPenModeDisplay('WAITING FOR HAND');
    }

    // -----------------------------------------------------------------------
    // Control Bindings & Initialization
    // -----------------------------------------------------------------------

    function bindControls() {
        if (el.airMirrorToggle) {
            settings.selfieMirror = el.airMirrorToggle.checked;
            el.airMirrorToggle.addEventListener('change', (e) => {
                settings.selfieMirror = e.target.checked;
                if (el.airVideo) el.airVideo.style.transform = settings.selfieMirror ? 'scaleX(-1)' : 'none';
            });
        }
        if (el.airThicknessSlider) {
            el.airThicknessSlider.addEventListener('input', (e) => {
                settings.strokeThickness = parseInt(e.target.value, 10) || 12;
                if (el.airThicknessVal) el.airThicknessVal.textContent = `${settings.strokeThickness}px`;
                redrawStrokeCanvas();
            });
        }
        if (el.airSpeechDelaySlider) {
            el.airSpeechDelaySlider.addEventListener('input', (e) => {
                settings.speechDelaySeconds = parseFloat(e.target.value) || 2.0;
                if (el.airSpeechDelayVal) el.airSpeechDelayVal.textContent = `${settings.speechDelaySeconds.toFixed(1)}s`;
            });
        }
        if (el.airAutoSpeakToggle) {
            settings.autoSpeakEnabled = el.airAutoSpeakToggle.checked;
            el.airAutoSpeakToggle.addEventListener('change', (e) => {
                settings.autoSpeakEnabled = e.target.checked;
                touchActivityForSpeechTimer();
            });
        }
        if (el.airAutoConfirmToggle) {
            settings.autoConfirmAfterIdle = el.airAutoConfirmToggle.checked;
            el.airAutoConfirmToggle.addEventListener('change', (e) => {
                settings.autoConfirmAfterIdle = e.target.checked;
            });
        }
        if (el.airRateSlider) {
            el.airRateSlider.addEventListener('input', (e) => {
                settings.speechRate = parseFloat(e.target.value) || 1.0;
                if (el.airRateVal) el.airRateVal.textContent = `${settings.speechRate.toFixed(1)}x`;
            });
        }
        if (el.airVolumeSlider) {
            el.airVolumeSlider.addEventListener('input', (e) => {
                settings.speechVolume = parseFloat(e.target.value);
                if (Number.isNaN(settings.speechVolume)) settings.speechVolume = 1.0;
                if (el.airVolumeVal) el.airVolumeVal.textContent = `${Math.round(settings.speechVolume * 100)}%`;
            });
        }
        if (el.airConfSlider) {
            el.airConfSlider.addEventListener('input', (e) => {
                settings.confidenceThreshold = parseFloat(e.target.value) || 0.45;
                if (el.airConfVal) el.airConfVal.textContent = `${Math.round(settings.confidenceThreshold * 100)}%`;
            });
        }
        if (el.airTextBufferInput) {
            el.airTextBufferInput.addEventListener('input', (e) => {
                textBuffer = e.target.value;
                hasSpokenCurrentBuffer = false;
                touchActivityForSpeechTimer();
            });
        }
    }

    window.AirWritingApp = {
        init(opts = {}) {
            mode = opts.mode || 'testing';
            modelId = opts.modelId || '';
            if (opts.settings) {
                Object.assign(settings, opts.settings);
            }
            cacheElements();
            bindControls();
            bindCanvasPointerEvents();
            redrawStrokeCanvas();
            loadVoices();
            if ('speechSynthesis' in window) {
                window.speechSynthesis.onvoiceschanged = loadVoices;
            }
            if (mode === 'testing') {
                startSpeechTimerLoop();
                renderSessionHistory();
            }
            window.addEventListener('beforeunload', () => stopCamera(false));
        },
        startCamera,
        stopCamera,
        switchCamera(devId) { startCamera(devId); },
        undoStroke: undoLastStroke,
        clearCharacter: clearCurrentCharacter,
        resetSession: resetWritingSession,
        confirmNextCharacter() {
            unlockSpeechOnUserGesture();
            return confirmCurrentCharacter('button');
        },
        addSpace() {
            continueAfterSpeech = true;
            if (!textBuffer.endsWith(' ')) {
                textBuffer += ' ';
            }
            hasSpokenCurrentBuffer = false;
            syncTextBufferUI();
            touchActivityForSpeechTimer();
        },
        backspace() {
            if (!textBuffer.length) return;
            textBuffer = textBuffer.slice(0, -1);
            hasSpokenCurrentBuffer = false;
            syncTextBufferUI();
            touchActivityForSpeechTimer();
        },
        clearText() {
            textBuffer = '';
            hasSpokenCurrentBuffer = false;
            continueAfterSpeech = false;
            cancelPendingSpeechTimer();
            syncTextBufferUI();
        },
        continueText() {
            continueAfterSpeech = true;
            hasSpokenCurrentBuffer = false;
            showToast('Text buffer unlocked to continue extending.', 'info');
            el.airTextBufferInput?.focus();
        },
        speakNow() {
            unlockSpeechOnUserGesture();
            speakTextBuffer(true);
        },
        copyText() {
            const val = (el.airTextBufferInput ? el.airTextBufferInput.value : textBuffer).trim();
            if (!val) {
                showToast('Text buffer is empty.', 'error');
                return;
            }
            navigator.clipboard?.writeText(val);
            showToast(`Copied "${val}" to clipboard.`, 'success');
        },
        pickAlternative(lbl) {
            appendCharacterToBuffer(lbl);
            showToast(`Added alternative '${lbl}'`, 'info');
        },
        replayHistory(idx) {
            const row = sessionHistory[idx];
            if (!row) return;
            const prev = textBuffer;
            textBuffer = row.text;
            speakTextBuffer(true);
            textBuffer = prev;
            syncTextBufferUI();
        },
        previewCapture: previewCaptureSample,
        saveCapture: saveCapturedSample,
        getCompletedStrokes: getCompletedStrokesPayload,
    };
})();
