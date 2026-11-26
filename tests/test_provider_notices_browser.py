"""Provider notices are visible and spoken through the existing speech control."""
import json

import pytest
from playwright.async_api import expect
from test_real_acceptance import real_workspace
from test_dashboard_presentation import dashboard_page
from test_tts_browser import audio, setup, report

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize('code,status,message', [
    ('daily_quota', 429, "Gemini's daily request limit has been reached. Please try again once the quota resets."),
    ('rate_limit', 429, "Gemini's request limit has been reached. Please try again later."),
    ('provider_timeout', 504, 'Gemini took too long to respond. Please try again.'),
    ('provider_unavailable', 503, 'Gemini is temporarily unavailable. Please try again.'),
])
async def test_intake_notice_is_visible_spoken_once_and_does_not_start_task(dashboard_page, code, status, message):
    page, _ = dashboard_page
    speech, starts = [], []
    await page.route('**/api/voice/status', lambda route: route.fulfill(json={'available': True, 'tts_available': True}))
    await page.route('**/api/conversation', lambda route: route.fulfill(status=status, json={
        'detail': message + ' No task was started.', 'provider_error': {'code': code, 'message': message}}))
    async def speak(route):
        speech.append(json.loads(route.request.post_data))
        await route.fulfill(content_type='audio/wav', body=audio())
    await page.route('**/api/voice/speak', speak)
    page.on('request', lambda request: starts.append(request.url) if request.url.endswith('/api/runs') else None)
    await page.reload()
    await expect(page.locator('#voice_record')).to_be_enabled()
    await page.locator('#objective_input').fill('What can you do?')
    await page.locator('#btn_execute').click()
    await expect(page.locator('#final_report')).to_have_text(message + ' No task was started.')
    await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Stop speaking')
    assert speech == [{'text': message + ' No task was started.'}]
    assert starts == []
    await expect(page.locator('#btn_execute')).to_be_enabled()
    await page.locator('#voice_record').click()
    await expect(page.locator('#voice_waveform')).to_be_hidden()


@pytest.mark.parametrize('code,message', [
    ('rate_limit', "Gemini's request limit has been reached. Please try again later."),
    ('provider_unavailable', 'Gemini is temporarily unavailable. Please try again.'),
])
async def test_running_task_notice_is_spoken_with_saved_changes_explanation(dashboard_page, code, message):
    page, _ = dashboard_page
    speech = []
    async def speak(route):
        speech.append(json.loads(route.request.post_data))
        await route.fulfill(content_type='audio/wav', body=audio())
    await page.route('**/api/voice/speak', speak)
    await setup(page)
    warning = ' The run stopped. Any saved changes remain.'
    payload = {'error': message + warning, 'provider_error': {'code': code, 'message': message}}
    await report(page, status='failed', **payload)
    await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Stop speaking')
    await expect(page.locator('#final_report')).to_contain_text(message + warning)
    assert speech == [{'text': message + warning}]
    await report(page, status='failed', event_id=901, **payload)
    assert len(speech) == 1
    await page.locator('#voice_record').click()


async def test_quota_notice_stays_visible_when_optional_speech_fails(dashboard_page):
    page, _ = dashboard_page
    message = "Gemini's request limit has been reached. Please try again later."
    await page.route('**/api/voice/status', lambda route: route.fulfill(json={'available': True, 'tts_available': True}))
    await page.route('**/api/conversation', lambda route: route.fulfill(status=429, json={
        'detail': message + ' No task was started.', 'provider_error': {'code': 'rate_limit', 'message': message}}))
    await page.route('**/api/voice/speak', lambda route: route.fulfill(status=503, json={'detail': 'Speech unavailable'}))
    await page.reload()
    await expect(page.locator('#voice_record')).to_be_enabled()
    await page.locator('#objective_input').fill('What files are available?')
    await page.locator('#btn_execute').click()
    await expect(page.locator('#voice_status')).to_contain_text('Spoken reply unavailable')
    await expect(page.locator('#final_report')).to_have_text(message + ' No task was started.')
    await expect(page.locator('#btn_execute')).to_be_enabled()
