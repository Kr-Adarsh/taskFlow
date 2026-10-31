"""Exercise browser recording with a synthetic microphone and controlled STT responses."""
import asyncio
import pytest
from playwright.async_api import expect
from test_real_acceptance import real_workspace
from test_dashboard_presentation import dashboard_page

pytestmark = pytest.mark.anyio

MICROPHONE = """() => {
  navigator.mediaDevices.getUserMedia = async () => {
    const context = new AudioContext();
    const destination = context.createMediaStreamDestination();
    const oscillator = context.createOscillator();
    oscillator.connect(destination);
    oscillator.start();
    window.testVoiceTrack = destination.stream.getAudioTracks()[0];
    return destination.stream;
  };
}"""


async def enable_voice(page):
    await page.route('**/api/voice/status', lambda route: route.fulfill(json={'available': True}))
    await page.add_init_script('(' + MICROPHONE + ')()')
    await page.reload()
    await expect(page.locator('#voice_record')).to_be_enabled()


async def record(page):
    await page.locator('#voice_record').click()
    await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Stop recording')
    # Capture enough samples for MediaRecorder to emit a nonempty container.
    await page.wait_for_timeout(350)


async def test_speech_fills_existing_objective_without_starting_task(dashboard_page):
    page, _ = dashboard_page
    starts, audio = [], []
    page.on('request', lambda request: starts.append(request.url) if request.method == 'POST' and request.url.endswith('/api/runs') else None)

    async def transcript(route):
        audio.append(route.request.post_data_buffer)
        await route.fulfill(json={'ok': True, 'text': 'Read invoice 1044.'})

    await page.route('**/api/voice/transcribe', transcript)
    await enable_voice(page)
    await page.locator('#objective_input').fill('Please')
    await record(page)
    assert await page.locator('#btn_execute').is_disabled()
    assert await page.locator('#objective_input').is_disabled()
    assert await page.locator('#voice_icon').is_hidden()
    assert await page.locator('#voice_waveform').is_visible()
    assert await page.locator('#task_actions').get_attribute('data-voice-busy') == 'true'
    await page.locator('#voice_record').click()
    await expect(page.locator('#objective_input')).to_have_value('Please Read invoice 1044.')
    await expect(page.locator('#btn_execute')).to_be_enabled()
    assert await page.evaluate("testVoiceTrack.readyState") == 'ended'
    assert audio and len(audio[0]) > 0
    assert starts == []
    await page.locator('#objective_input').fill('Typed objective still works')
    assert await page.locator('#btn_execute').is_enabled()
    await page.set_viewport_size({'width': 390, 'height': 844})
    assert await page.evaluate('document.documentElement.scrollWidth <= innerWidth')


async def test_microphone_denied_preserves_typing(dashboard_page):
    page, _ = dashboard_page
    await enable_voice(page)
    await page.evaluate("() => { navigator.mediaDevices.getUserMedia = async () => { throw new DOMException('denied', 'NotAllowedError'); }; }")
    await page.locator('#objective_input').fill('Keep this objective')
    await page.locator('#voice_record').click()
    await expect(page.locator('#voice_status')).to_contain_text('permission was denied')
    await expect(page.locator('#objective_input')).to_have_value('Keep this objective')
    assert await page.locator('#btn_execute').is_enabled()


async def test_cancel_recording_discards_audio_and_releases_microphone(dashboard_page):
    page, _ = dashboard_page
    uploads = []
    page.on('request', lambda request: uploads.append(request.url) if request.url.endswith('/api/voice/transcribe') else None)
    await enable_voice(page)
    await page.locator('#objective_input').fill('Keep this objective')
    await record(page)
    await page.locator('#voice_cancel').click()
    await expect(page.locator('#voice_status')).to_contain_text('cancelled')
    assert await page.evaluate("testVoiceTrack.readyState") == 'ended'
    assert await page.locator('#objective_input').input_value() == 'Keep this objective'
    assert await page.locator('#btn_execute').is_enabled()
    assert uploads == []


@pytest.mark.parametrize('response,status,expected', [
    ({'ok': True, 'text': ''}, 200, 'No clear speech'),
    ({'detail': 'Voice input is busy. Please try again shortly.'}, 429, 'Voice input is busy'),
    ({'detail': 'The speech model is unavailable. You can still type.'}, 503, 'speech model is unavailable'),
])
async def test_empty_and_failed_transcripts_preserve_objective(dashboard_page, response, status, expected):
    page, _ = dashboard_page
    await page.route('**/api/voice/transcribe', lambda route: route.fulfill(status=status, json=response))
    await enable_voice(page)
    await page.locator('#objective_input').fill('Keep this objective')
    await record(page)
    await page.locator('#voice_record').click()
    await expect(page.locator('#voice_status')).to_contain_text(expected)
    assert await page.locator('#objective_input').input_value() == 'Keep this objective'
    assert await page.locator('#btn_execute').is_enabled()
    assert await page.locator('#voice_record').is_enabled()


async def test_reviewed_transcript_uses_existing_task_endpoint(dashboard_page):
    page, _ = dashboard_page
    import json
    starts = []
    await page.route('**/api/voice/transcribe', lambda route: route.fulfill(json={'ok': True, 'text': 'Read complaint 4821.'}))

    async def start_task(route):
        starts.append(json.loads(route.request.post_data))
        await route.fulfill(status=503, json={'detail': 'Test task was intentionally not executed.'})

    await page.route('**/api/runs', start_task)
    await enable_voice(page)
    await record(page)
    await page.locator('#voice_record').click()
    await expect(page.locator('#objective_input')).to_have_value('Read complaint 4821.')
    assert starts == []
    await page.locator('#btn_execute').click()
    await expect(page.locator('#activity_text')).to_have_text('Test task was intentionally not executed.')
    assert starts == [{'objective': 'Read complaint 4821.'}]


async def test_cancel_pending_transcript_does_not_apply_late_result(dashboard_page):
    page, _ = dashboard_page
    started, finish = asyncio.Event(), asyncio.Event()

    async def delayed(route):
        started.set()
        await finish.wait()
        await route.fulfill(json={'ok': True, 'text': 'Late transcript'})

    await page.route('**/api/voice/transcribe', delayed)
    await enable_voice(page)
    await page.locator('#objective_input').fill('Keep this objective')
    try:
        await record(page)
        await page.locator('#voice_record').click()
        await asyncio.wait_for(started.wait(), 5)
        await page.locator('#voice_cancel').click()
    finally:
        finish.set()
    await expect(page.locator('#voice_status')).to_contain_text('cancelled')
    assert await page.locator('#objective_input').input_value() == 'Keep this objective'
    assert await page.locator('#btn_execute').is_enabled()


async def test_disabled_speech_leaves_original_controls_available(dashboard_page):
    page, _ = dashboard_page
    await page.route('**/api/voice/status', lambda route: route.fulfill(json={'available': False}))
    await page.reload()
    await expect(page.locator('#voice_status')).to_contain_text('unavailable')
    assert await page.locator('#voice_record').is_disabled()
    await page.locator('.example').first.click()
    assert await page.locator('#btn_execute').is_enabled()


VAD_STUB = """() => {
  window.testVadOptions = [];
  window.testVadDestroyed = 0;
  window.vad = {MicVAD: {new: async options => {
    testVadOptions.push(options);
    return {start: async () => {}, destroy: async () => { testVadDestroyed++; }};
  }}};
}"""


async def test_vad_speech_end_stops_recording_without_starting_task(dashboard_page):
    page, _ = dashboard_page
    await page.add_init_script('(' + VAD_STUB + ')()')
    await page.route('**/api/voice/transcribe', lambda route: route.fulfill(json={'ok': True, 'text': 'Read complaint 4821.'}))
    starts = []
    page.on('request', lambda request: starts.append(request.url) if request.method == 'POST' and request.url.endswith('/api/runs') else None)
    await enable_voice(page)
    await record(page)
    assert await page.locator('#voice_status').inner_text() == 'Listening… Max: 60 sec.'
    assert await page.evaluate("'redemptionMs' in testVadOptions[0]") is False
    assert await page.evaluate('testVadOptions[0].submitUserSpeechOnPause') is False
    await page.evaluate('testVadOptions[0].onSpeechEnd(new Float32Array(16000))')
    await expect(page.locator('#objective_input')).to_have_value('Read complaint 4821.')
    assert await page.evaluate('testVoiceTrack.readyState') == 'ended'
    assert await page.evaluate('testVadDestroyed') == 1
    assert starts == []


async def test_vad_failure_keeps_manual_stop_working(dashboard_page):
    page, _ = dashboard_page
    await page.add_init_script("window.vad = {MicVAD: {new: async () => { throw new Error('missing VAD model'); }}};")
    await page.route('**/api/voice/transcribe', lambda route: route.fulfill(json={'ok': True, 'text': 'Manual dictation.'}))
    await enable_voice(page)
    await record(page)
    assert 'silence detection is unavailable' in await page.locator('#voice_status').inner_text()
    await page.locator('#voice_record').click()
    await expect(page.locator('#objective_input')).to_have_value('Manual dictation.')


async def test_cancel_while_vad_loads_discards_late_initialization(dashboard_page):
    page, _ = dashboard_page
    await page.add_init_script("""window.testVadDestroyed = 0;
      window.vad = {MicVAD: {new: options => new Promise(resolve => {
        window.finishVad = () => resolve({start: async () => {},
          destroy: async () => { testVadDestroyed++; }});
      })}};""")
    uploads = []
    page.on('request', lambda request: uploads.append(request.url) if request.url.endswith('/api/voice/transcribe') else None)
    await enable_voice(page)
    await page.locator('#voice_record').click()
    await page.wait_for_function('typeof finishVad === "function"')
    await page.locator('#voice_cancel').click()
    await page.evaluate('finishVad()')
    await page.wait_for_function('testVadDestroyed === 1')
    assert await page.evaluate('testVoiceTrack.readyState') == 'ended'
    assert await page.locator('#voice_record').get_attribute('aria-label') == 'Dictate objective'
    assert uploads == []


async def test_old_vad_callback_cannot_stop_a_new_recording(dashboard_page):
    page, _ = dashboard_page
    await page.add_init_script('(' + VAD_STUB + ')()')
    await enable_voice(page)
    await record(page)
    await page.locator('#voice_cancel').click()
    await record(page)
    await page.evaluate('testVadOptions[0].onSpeechEnd(new Float32Array(16000))')
    assert await page.locator('#voice_record').get_attribute('aria-label') == 'Stop recording'
    await page.locator('#voice_cancel').click()
    assert await page.evaluate('testVadDestroyed') == 2
