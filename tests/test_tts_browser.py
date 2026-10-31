"""Final-report speech, playback controls and failure isolation without model calls."""
import asyncio
from io import BytesIO
import json
import wave

import numpy as np
import pytest
from playwright.async_api import expect
from test_real_acceptance import real_workspace
from test_dashboard_presentation import dashboard_page

pytestmark = pytest.mark.anyio
RUN = 'run_speech_test'


def audio():
    output = BytesIO()
    with wave.open(output, 'wb') as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(24000)
        samples = np.sin(np.arange(24000 * 4) * 2 * np.pi * 220 / 24000) * 2000
        writer.writeframes(samples.astype('<i2').tobytes())
    return output.getvalue()


async def setup(page):
    await page.route('**/api/voice/status', lambda route: route.fulfill(json={'available': True, 'tts_available': True}))
    await page.route('**/api/runs', lambda route: route.fulfill(json={'ok': True, 'run_id': RUN, 'status': 'planning'}))
    await page.route('**/api/runs/' + RUN + '/stream', lambda route: route.fulfill(content_type='text/event-stream', body=': waiting\n\n'))
    await page.reload()
    await expect(page.locator('#voice_record')).to_be_enabled()
    await page.locator('#objective_input').fill('Read the source and verify the outcome.')
    await page.locator('#btn_execute').click()
    await page.wait_for_function('(id) => currentRunId === id', arg=RUN)


async def report(page, status='completed', event_id=900, **extra):
    payload = {'run_id': RUN, 'status': status, 'steps': 1, 'verification': {'verified': status == 'completed'}, **extra}
    await page.evaluate('evt => handleEvent(evt)', {'id': event_id, 'event_type': 'FINAL_REPORT', 'payload': payload})
    return payload


async def test_verified_report_speaks_once_and_same_button_stops(dashboard_page):
    page, _ = dashboard_page
    requests = []
    async def speech(route):
        requests.append(json.loads(route.request.post_data))
        await route.fulfill(content_type='audio/wav', body=audio())
    await page.route('**/api/voice/speak', speech)
    await setup(page)
    await report(page)
    await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Stop speaking')
    assert requests == [{'text': 'The task is complete. Please review the result.'}]
    assert await page.locator('#voice_waveform').is_visible()
    assert await page.locator('#btn_execute').is_enabled()
    assert await page.locator('#objective_input').is_enabled()
    await report(page, event_id=901)
    assert len(requests) == 1
    await page.locator('#voice_record').click()
    await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Dictate objective')
    assert await page.locator('#system_status').inner_text() == 'Completed'


@pytest.mark.parametrize('status,extra,expected', [
    ('failed', {}, 'I could not complete the task.'),
    ('waiting_for_clarification', {'question': 'Which source should I use?'}, 'Which source should I use?'),
    ('completed', {'verification': {'verified': False}}, 'its verification is unclear'),
    ('waiting_for_clarification', {'question': 'Missing interpretation', 'verification': {
        'verified': False, 'evidence': {'interpretation_failure': {'origin': 'verifier_interpretation'}}}},
     'I could not verify the task result.'),
])
async def test_spoken_message_matches_actual_outcome(dashboard_page, status, extra, expected):
    page, _ = dashboard_page
    requests = []
    async def speech(route):
        requests.append(json.loads(route.request.post_data)['text'])
        await route.fulfill(content_type='audio/wav', body=audio())
    await page.route('**/api/voice/speak', speech)
    await setup(page)
    await report(page, status, **extra)
    await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Stop speaking')
    assert expected in requests[0]
    await page.locator('#voice_cancel').click()


async def test_audio_failure_does_not_change_verified_task(dashboard_page):
    page, _ = dashboard_page
    await page.route('**/api/voice/speak', lambda route: route.fulfill(status=503, json={'detail': 'model unavailable'}))
    await setup(page)
    await report(page)
    await expect(page.locator('#voice_status')).to_contain_text('Spoken reply unavailable')
    assert await page.locator('#system_status').inner_text() == 'Completed'
    assert await page.locator('#verif_status').text_content() == 'Passed'
    assert await page.locator('#btn_execute').is_enabled()
    assert await page.locator('#voice_record').is_enabled()


async def test_cancel_generation_discards_late_audio(dashboard_page):
    page, _ = dashboard_page
    started, finish = asyncio.Event(), asyncio.Event()
    async def delayed(route):
        started.set()
        await finish.wait()
        await route.fulfill(content_type='audio/wav', body=audio())
    await page.route('**/api/voice/speak', delayed)
    await setup(page)
    try:
        await report(page)
        await asyncio.wait_for(started.wait(), 5)
        await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Cancel spoken reply')
        await page.locator('#voice_cancel').click()
    finally:
        finish.set()
    await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Dictate objective')
    assert await page.locator('#system_status').inner_text() == 'Completed'


async def test_history_and_stale_runs_are_not_announced(dashboard_page):
    page, _ = dashboard_page
    requests = []
    await page.route('**/api/voice/speak', lambda route: requests.append(route.request.url))
    await page.route('**/api/voice/status', lambda route: route.fulfill(json={'available': True, 'tts_available': True}))
    await page.reload()
    await expect(page.locator('#voice_record')).to_be_enabled()
    await report(page)
    assert requests == []
    await setup(page)
    await report(page, run_id='old_run')
    assert requests == []


async def test_playback_blocked_reply_can_be_started_from_voice_button(dashboard_page):
    page, _ = dashboard_page
    await page.add_init_script('''(() => {
      const Original = window.AudioContext;
      window.testPlaybackBlocked = true;
      window.AudioContext = function(...args) {
        const ctx = new Original(...args);
        const getter = Object.getOwnPropertyDescriptor(BaseAudioContext.prototype, 'state').get;
        const resume = ctx.resume.bind(ctx);
        Object.defineProperty(ctx, 'state', {get: () => window.testPlaybackBlocked ? 'suspended' : getter.call(ctx)});
        ctx.resume = () => window.testPlaybackBlocked ? Promise.resolve() : resume();
        return ctx;
      };
    })();''')
    await page.route('**/api/voice/speak', lambda route: route.fulfill(content_type='audio/wav', body=audio()))
    await setup(page)
    await report(page)
    await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Play reply')
    assert await page.locator('#btn_execute').is_enabled()
    await page.evaluate('window.testPlaybackBlocked = false')
    await page.locator('#voice_record').click()
    await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Stop speaking')
    await page.locator('#voice_record').click()


async def test_new_task_stops_previous_spoken_reply(dashboard_page):
    page, _ = dashboard_page
    await page.route('**/api/voice/speak', lambda route: route.fulfill(content_type='audio/wav', body=audio()))
    await setup(page)
    await report(page)
    await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Stop speaking')
    await page.locator('#btn_execute').click()
    await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Dictate objective')
    assert await page.locator('#voice_waveform').is_hidden()
