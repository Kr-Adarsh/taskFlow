/* Browser capture and speech detection. Transcription stays on the TaskFlow server. */
window.TaskFlowVoice = (() => {
  let state = 'idle', runActive = false, enabled = false, generation = 0;
  let recorder, stream, audioContext, animation, stopTimer, controller;
  let speechDetector, vadLibrary, outputState = 'idle';
  let input, button, cancelButton, message, canvas, onBusyChange, getRunActive;
  const maxSeconds = 60, maxBytes = 8 * 1024 * 1024;
  const isBusy = () => state !== 'idle';

  function render() {
    const busy = isBusy();
    const outputActive = !busy && outputState !== 'idle';
    const speaking = outputActive && outputState === 'speaking';
    input.disabled = busy;
    document.querySelectorAll('.example').forEach(item => { item.disabled = busy; });
    button.disabled = !outputActive && (!enabled || runActive || (busy && state !== 'recording'));
    const label = state === 'recording' ? 'Stop recording' : speaking ? 'Stop speaking'
      : outputState === 'synthesizing' ? 'Cancel spoken reply' : outputState === 'reply-ready' ? 'Play reply' : 'Dictate objective';
    button.setAttribute('aria-label', label);
    button.title = label;
    button.dataset.state = outputActive ? outputState : state;
    button.setAttribute('aria-busy', String(['requesting', 'transcribing'].includes(state) || outputState === 'synthesizing'));
    document.getElementById('voice_icon').toggleAttribute('hidden', state === 'recording' || speaking);
    document.getElementById('task_actions').dataset.voiceBusy = String(busy);
    button.setAttribute('aria-pressed', String(state === 'recording' || speaking));
    cancelButton.hidden = !busy && !outputActive;
    canvas.hidden = state !== 'recording' && !speaking;
  }

  function setState(value, text) {
    state = value;
    if (text) message.textContent = text;
    render();
    onBusyChange();
  }

  function releaseMicrophone() {
    clearTimeout(stopTimer);
    cancelAnimationFrame(animation);
    const detector = speechDetector;
    speechDetector = null;
    if (detector) void detector.destroy().catch(error => console.warn('Speech detector cleanup failed', error));
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
    if (audioContext) audioContext.close().catch(() => {});
    audioContext = null;
  }

  function loadScript(url) {
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      const timeout = setTimeout(() => {
        script.remove();
        reject(new Error('Speech detector loading timed out'));
      }, 15000);
      script.src = url;
      script.onload = () => { clearTimeout(timeout); resolve(); };
      script.onerror = () => {
        clearTimeout(timeout);
        script.remove();
        reject(new Error('Speech detector could not load'));
      };
      document.head.append(script);
    });
  }

  async function prepareSpeechDetector(captured, token) {
    try {
      if (!window.vad?.MicVAD) {
        vadLibrary ??= (async () => {
          await loadScript('/static/vendor/vad/ort.wasm.min.js');
          await loadScript('/static/vendor/vad/vad.bundle.min.js');
        })().catch(error => { vadLibrary = null; throw error; });
        await vadLibrary;
      }
      if (token !== generation) return false;
      const detector = await window.vad.MicVAD.new({
        model: 'v5', startOnLoad: false,
        baseAssetPath: '/static/vendor/vad/',
        onnxWASMBasePath: '/static/vendor/vad/',
        ortConfig: ort => { ort.env.wasm.numThreads = 1; },
        getStream: async () => captured,
        // The recorder owns the microphone and releases it on stop/cancel.
        pauseStream: async () => {},
        resumeStream: async () => captured,
        positiveSpeechThreshold: 0.5, negativeSpeechThreshold: 0.35,
        minSpeechMs: 200, preSpeechPadMs: 300,
        submitUserSpeechOnPause: false,
        onSpeechEnd: () => {
          if (token === generation && state === 'recording') stop();
        },
      });
      await detector.start();
      if (token !== generation) {
        await detector.destroy();
        return false;
      }
      speechDetector = detector;
      return true;
    } catch (error) {
      console.warn('Automatic silence detection unavailable; manual recording remains available.', error);
      return false;
    }
  }

  function cancel() {
    if (!isBusy() && outputState !== 'idle') { window.TaskFlowSpeech?.stop(); return; }
    generation++;
    controller?.abort();
    controller = null;
    if (recorder && recorder.state !== 'inactive') recorder.stop();
    recorder = null;
    releaseMicrophone();
    setState('idle', 'Recording cancelled. You can type or record again.');
  }

  function drawWaveform(sourceStream) {
    try {
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      if (!AudioContext) return;
      audioContext = new AudioContext();
      const analyser = audioContext.createAnalyser();
      analyser.fftSize = 256;
      audioContext.createMediaStreamSource(sourceStream).connect(analyser);
      animateWaveform(analyser);
    } catch {
      // Visualization is optional; microphone capture can continue without Web Audio.
    }
  }

  function animateWaveform(analyser) {
    try {
      cancelAnimationFrame(animation);
      const values = new Uint8Array(analyser.fftSize);
      const shape = [0.45, 0.75, 1, 0.75, 0.45];
      const levels = new Float32Array(shape.length);
      const context = canvas.getContext('2d');
      const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      function draw() {
        analyser.getByteTimeDomainData(values);
        let power = 0;
        for (const value of values) power += ((value - 128) / 128) ** 2;
        const volume = Math.min(1, Math.sqrt(power / values.length) * 8);
        context.clearRect(0, 0, canvas.width, canvas.height);
        context.strokeStyle = getComputedStyle(canvas).color;
        context.lineWidth = 9;
        context.lineCap = 'round';
        context.beginPath();
        levels.forEach((previous, index) => {
          const target = volume * shape[index];
          const smoothing = target > previous ? 0.55 : 0.16;
          levels[index] = previous + (target - previous) * smoothing;
          const height = 8 + levels[index] * 64;
          const x = 20 + index * 14;
          context.moveTo(x, (canvas.height - height) / 2);
          context.lineTo(x, (canvas.height + height) / 2);
        });
        context.stroke();
        if (!reducedMotion) animation = requestAnimationFrame(draw);
      }
      draw();
    } catch {
      // Audio remains usable when canvas visualization is unavailable.
    }
  }

  async function sendRecording(blob, token, initialValue) {
    if (token !== generation) return;
    if (!blob.size) {
      setState('idle', 'No audio was captured. Please record again.');
      return;
    }
    setState('transcribing', 'Transcribing… The first recording may take longer while the model loads.');
    controller = new AbortController();
    const timeout = setTimeout(() => controller?.abort(), 120000);
    try {
      const response = await fetch('/api/voice/transcribe', {
        method: 'POST', body: blob, headers: {'Content-Type': blob.type},
        signal: controller.signal,
      });
      const result = await response.json();
      if (token !== generation) return;
      if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Transcription failed. Please try again.');
      if (getRunActive() || input.value !== initialValue) {
        setState('idle', 'The objective changed during recording. Please record again.');
        return;
      }
      const text = typeof result.text === 'string' ? result.text.trim() : '';
      if (!text) {
        setState('idle', 'No clear speech detected. Please try again.');
        return;
      }
      const objective = [initialValue.trim(), text].filter(Boolean).join(' ');
      if (objective.length > input.maxLength) throw new Error('The objective is too long. Shorten it before recording more.');
      input.value = objective;
      setState('idle', 'Transcript added. Review it, then choose Start task.');
      input.dispatchEvent(new Event('input', {bubbles: true}));
      input.focus();
    } catch (error) {
      if (token === generation) setState('idle', error.name === 'AbortError'
        ? 'Transcription timed out. You can try again or type your objective.' : error.message);
    } finally {
      clearTimeout(timeout);
      if (token === generation) controller = null;
    }
  }

  async function start() {
    if (isBusy() || getRunActive() || !enabled) return;
    const token = ++generation;
    const initialValue = input.value;
    setState('requesting', 'Allow microphone access to record your objective.');
    try {
      const captured = await navigator.mediaDevices.getUserMedia({audio: {
        channelCount: 1, echoCancellation: true, noiseSuppression: true,
      }});
      if (token !== generation || getRunActive()) {
        captured.getTracks().forEach(track => track.stop());
        return;
      }
      stream = captured;
      message.textContent = 'Preparing speech detection…';
      const automaticStop = await prepareSpeechDetector(captured, token);
      if (token !== generation) return;
      const mimeType = ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/mp4']
        .find(type => MediaRecorder.isTypeSupported(type));
      const current = new MediaRecorder(stream, mimeType ? {mimeType} : undefined);
      recorder = current;
      const chunks = [];
      let bytes = 0;
      current.ondataavailable = event => {
        if (token !== generation || !event.data.size) return;
        bytes += event.data.size;
        if (bytes > maxBytes) {
          cancel();
          message.textContent = 'The recording is too large. Please record a shorter instruction.';
          return;
        }
        chunks.push(event.data);
      };
      current.onerror = () => {
        if (token !== generation) return;
        cancel();
        message.textContent = 'Recording failed. Check your microphone and try again.';
      };
      current.onstop = () => {
        if (token !== generation) return;
        recorder = null;
        releaseMicrophone();
        void sendRecording(new Blob(chunks, {type: current.mimeType}), token, initialValue);
      };
      stream.getAudioTracks().forEach(track => track.addEventListener('ended', () => {
        if (token === generation && state === 'recording') stop();
      }));
      current.start(250);
      setState('recording', automaticStop
        ? 'Listening… Max: 60 sec.'
        : 'Listening… Automatic silence detection is unavailable. Use Stop recording when finished.');
      drawWaveform(stream);
      // Leave room for browser scheduling and encoder padding at the server limit.
      stopTimer = setTimeout(stop, (maxSeconds - 1) * 1000);
    } catch (error) {
      if (token !== generation) return;
      releaseMicrophone();
      recorder = null;
      const denied = ['NotAllowedError', 'SecurityError'].includes(error.name);
      setState('idle', denied ? 'Microphone permission was denied. You can still type your objective.'
        : 'The microphone could not be started. Check your device or type your objective.');
    }
  }

  function stop() {
    if (state !== 'recording' || !recorder || recorder.state === 'inactive') return;
    setState('transcribing', 'Finishing recording…');
    recorder.stop();
    releaseMicrophone();
  }

  async function init(options) {
    ({onBusyChange, getRunActive} = options);
    input = document.getElementById('objective_input');
    button = document.getElementById('voice_record');
    cancelButton = document.getElementById('voice_cancel');
    message = document.getElementById('voice_status');
    canvas = document.getElementById('voice_waveform');
    runActive = getRunActive();
    button.addEventListener('click', () => outputState !== 'idle' ? void window.TaskFlowSpeech?.toggle()
      : state === 'recording' ? stop() : void start());
    cancelButton.addEventListener('click', cancel);
    window.addEventListener('pagehide', () => { if (isBusy()) cancel(); });
    const supportsCapture = window.isSecureContext && navigator.mediaDevices?.getUserMedia && window.MediaRecorder;
    try {
      const response = await fetch('/api/voice/status', {signal: AbortSignal.timeout(5000)});
      const result = await response.json();
      enabled = response.ok && result.available === true && Boolean(supportsCapture);
      window.TaskFlowSpeech?.configure(response.ok && result.tts_available === true);
      message.textContent = !supportsCapture ? 'Voice input needs a supported browser over HTTPS or localhost. You can still type.'
        : enabled ? '' : 'Voice input is unavailable on this server. You can still type.';
    } catch {
      message.textContent = 'Voice input is unavailable. You can still type.';
    }
    render();
  }

  function setRunActive(value) {
    runActive = value;
    if (!input) return;
    if (value && isBusy()) cancel(); else render();
  }

  function setOutputState(value, text = '', analyser = null) {
    outputState = value;
    if (!input || isBusy()) return;
    cancelAnimationFrame(animation);
    message.textContent = text;
    render();
    if (value === 'speaking' && analyser) animateWaveform(analyser);
  }

  return {init, isBusy, setRunActive, setOutputState};
})();
