/* Conversational replies and spoken final reports. Task execution never waits for audio generation or playback. */
window.TaskFlowSpeech = (() => {
  let enabled = false, runId = null, announced = false, generation = 0;
  let context, source, analyser, controller, buffer;
  let state = 'idle';

  function update(value, text = '') {
    state = value;
    window.TaskFlowVoice?.setOutputState(value, text, value === 'speaking' ? analyser : null);
  }

  function configure(value) {
    enabled = value && Boolean(window.AudioContext || window.webkitAudioContext);
  }

  function audioContext() {
    const Constructor = window.AudioContext || window.webkitAudioContext;
    if (!context || context.state === 'closed') context = new Constructor();
    return context;
  }

  function stop() {
    generation++;
    controller?.abort();
    controller = null;
    if (source) {
      source.onended = null;
      try { source.stop(); } catch {}
      source.disconnect();
      source = null;
    }
    analyser?.disconnect();
    analyser = null;
    buffer = null;
    update('idle');
  }

  function beginRun() {
    stop();
    runId = null;
    announced = false;
    if (enabled) {
      // Resume within the Start task gesture so a later final report can play.
      try { void audioContext().resume().catch(() => {}); } catch {}
    }
  }

  function watchRun(value) {
    if (runId === value) return;
    stop();
    runId = value;
    announced = false;
  }

  function reportText(report) {
    if (report.status === 'failed' && report.provider_error?.message) {
      return (report.provider_error.message + ' The run stopped. Any saved changes remain.').slice(0, 500);
    }
    if (window.interpretationFailure?.(report.verification)?.origin === 'verifier_interpretation') {
      return 'I could not verify the task result. Please check the details on screen.';
    }
    if (report.status === 'completed') return report.verification?.verified === true
      ? 'The task is complete. Please review the result.'
      : 'The task finished, but its verification is unclear. Please review the result.';
    if (report.status === 'waiting_for_clarification') {
      const question = typeof report.question === 'string' ? report.question.trim() : '';
      return question ? ('I need a little more information. ' + question).slice(0, 500)
        : 'I need a little more information. Please check the question on screen.';
    }
    if (report.status === 'failed') return 'I could not complete the task. Please check the details on screen.';
    if (report.status === 'interrupted') return 'The task was interrupted. Please check the details on screen.';
    return '';
  }

  function play(token) {
    if (token !== generation || !buffer) return;
    const ctx = audioContext();
    if (ctx.state !== 'running') {
      update('reply-ready', 'Reply ready. Tap the voice button to listen.');
      return;
    }
    source = ctx.createBufferSource();
    source.buffer = buffer;
    analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    source.connect(analyser);
    analyser.connect(ctx.destination);
    source.onended = () => { if (token === generation) stop(); };
    source.start();
    update('speaking', 'Speaking… Tap the voice button to stop.');
  }

  async function speak(text) {
    stop();
    const token = generation;
    controller = new AbortController();
    const requestController = controller;
    const timeout = setTimeout(() => requestController.abort(), 120000);
    update('synthesizing', 'Preparing spoken reply…');
    try {
      const response = await fetch('/api/voice/speak', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text}), signal: requestController.signal,
      });
      if (!response.ok) throw new Error('Speech generation failed');
      const bytes = await response.arrayBuffer();
      if (token !== generation) return;
      const decoded = await audioContext().decodeAudioData(bytes);
      if (token !== generation) return;
      buffer = decoded;
      play(token);
    } catch {
      if (token === generation) {
        stop();
        update('idle', 'Spoken reply unavailable. The task result is still shown on screen.');
      }
    } finally {
      clearTimeout(timeout);
      if (token === generation) controller = null;
    }
  }

  function onReport(report, reportRunId) {
    if (!enabled || !runId || runId !== reportRunId || announced || window.TaskFlowVoice?.isBusy()) return;
    if (report.run_id && report.run_id !== runId) return;
    const text = reportText(report);
    if (!text) return;
    announced = true;
    void speak(text);
  }

  function reply(text) {
    if (!enabled || window.TaskFlowVoice?.isBusy() || !text.trim()) return;
    runId = null;
    announced = true;
    void speak(text.length > 500 ? text.slice(0, 497) + '…' : text);
  }

  async function toggle() {
    if (state !== 'reply-ready') { stop(); return; }
    const token = generation;
    try {
      await audioContext().resume();
      play(token);
    } catch {
      if (token === generation) update('reply-ready', 'Tap the voice button to play the reply.');
    }
  }

  window.addEventListener('pagehide', () => {
    stop();
    if (context) void context.close().catch(() => {});
  });
  return {configure, beginRun, watchRun, onReport, reply, stop, toggle};
})();
