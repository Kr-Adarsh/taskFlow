"""Conversational replies, task handoff and voice behavior in the real dashboard."""
import asyncio
import json

import pytest
from playwright.async_api import expect
from test_real_acceptance import real_workspace
from test_dashboard_presentation import dashboard_page
from test_tts_browser import audio
from test_voice_browser import enable_voice, record

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize('route,reply,label', [
    ('reply', 'I can read registered files.\n<img src=x onerror=alert(1)>', 'Assistant reply'),
    ('reply', 'I cannot send email from this workspace.', 'Assistant reply'),
    ('clarify', 'Which document should I read?', 'Needs clarification'),
])
async def test_direct_replies_are_safe_text_without_execution_or_verified_status(dashboard_page, route, reply, label):
    page, _ = dashboard_page
    starts = []
    await page.route('**/api/conversation', lambda request: request.fulfill(json={'route': route, 'reply': reply}))
    page.on('request', lambda request: starts.append(request.url) if request.url.endswith('/api/runs') and request.method == 'POST' else None)
    await page.locator('#objective_input').fill('Tell me something about this assistant')
    await page.locator('#btn_execute').click()
    await expect(page.locator('#outcome_label')).to_have_text(label)
    await expect(page.locator('#final_report')).to_contain_text(reply)
    assert await page.locator('#final_report img').count() == 0
    assert await page.locator('#verif_status').text_content() == 'Not applicable'
    assert await page.locator('#event_count').text_content() == '0 events'
    assert starts == []
    assert await page.evaluate("localStorage.getItem('taskflow.run')") is None
    await expect(page.locator('#btn_execute')).to_be_enabled()
    await page.set_viewport_size({'width': 390, 'height': 844})
    assert await page.evaluate('document.documentElement.scrollWidth <= innerWidth')


async def test_execute_handoff_preserves_whole_original_objective(dashboard_page):
    page, _ = dashboard_page
    intake, starts = [], []
    objective = 'List available files, then analyze sales.csv and save the results.'
    async def route_request(route):
        intake.append(json.loads(route.request.post_data))
        await route.fulfill(json={'route': 'execute', 'reply': ''})
    async def start(route):
        starts.append(json.loads(route.request.post_data))
        await route.fulfill(status=503, json={'detail': 'Execution reached the existing run API.'})
    await page.route('**/api/conversation', route_request)
    await page.route('**/api/runs', start)
    await page.locator('#objective_input').fill(objective)
    await page.locator('#btn_execute').click()
    await expect(page.locator('#activity_text')).to_have_text('Execution reached the existing run API.')
    assert intake == [{'message': objective}]
    assert starts == [{'objective': objective}]


async def test_intake_failure_does_not_execute_and_user_can_retry(dashboard_page):
    page, _ = dashboard_page
    starts = []
    await page.route('**/api/conversation', lambda route: route.fulfill(status=503, json={'detail': 'No task was started. Please try again.'}))
    page.on('request', lambda request: starts.append(request.url) if request.url.endswith('/api/runs') else None)
    await page.locator('#objective_input').fill('Read my document')
    await page.locator('#btn_execute').click()
    await expect(page.locator('#activity_text')).to_have_text('No task was started. Please try again.')
    await expect(page.locator('#btn_execute')).to_be_enabled()
    assert starts == []
    assert await page.locator('#objective_input').input_value() == 'Read my document'
    await page.route('**/api/conversation', lambda route: route.fulfill(json={'route': 'reply', 'reply': 'Ready to help.'}))
    await page.locator('#btn_execute').click()
    await expect(page.locator('#final_report')).to_contain_text('Ready to help.')


async def test_pending_intake_disables_duplicate_submit_and_late_reply_is_discarded(dashboard_page):
    page, _ = dashboard_page
    started, finish = asyncio.Event(), asyncio.Event()
    requests = []
    async def delayed(route):
        requests.append(route.request.post_data)
        started.set()
        await finish.wait()
        await route.fulfill(json={'route': 'reply', 'reply': 'Stale reply'})
    await page.route('**/api/conversation', delayed)
    await page.locator('#objective_input').fill('What can you do?')
    await page.locator('#btn_execute').click()
    await asyncio.wait_for(started.wait(), 5)
    try:
        await expect(page.locator('#btn_execute')).to_be_disabled()
        await expect(page.locator('#run_button_label')).to_have_text('Thinking…')
        assert await page.locator('#btn_reset').is_disabled()
        await page.evaluate('startRun()')
        assert len(requests) == 1
        await page.evaluate('clearPresentation()')
    finally:
        finish.set()
    await expect(page.locator('#btn_execute')).to_be_enabled()
    assert 'Stale reply' not in await page.locator('#final_report').inner_text()


async def test_dictated_question_uses_same_intake_and_spoken_reply_control(dashboard_page):
    page, _ = dashboard_page
    replies, starts = [], []
    await enable_voice(page)
    await page.route('**/api/voice/status', lambda route: route.fulfill(json={'available': True, 'tts_available': True}))
    await page.route('**/api/voice/transcribe', lambda route: route.fulfill(json={'ok': True, 'text': 'What can you do?'}))
    await page.route('**/api/conversation', lambda route: route.fulfill(json={'route': 'reply', 'reply': 'I can work with registered documents and company apps.'}))
    async def speech(route):
        replies.append(json.loads(route.request.post_data))
        await route.fulfill(content_type='audio/wav', body=audio())
    await page.route('**/api/voice/speak', speech)
    page.on('request', lambda request: starts.append(request.url) if request.url.endswith('/api/runs') else None)
    await page.reload()
    await expect(page.locator('#voice_record')).to_be_enabled()
    await record(page)
    await page.locator('#voice_record').click()
    await expect(page.locator('#objective_input')).to_have_value('What can you do?')
    assert not replies and not starts
    await page.locator('#btn_execute').click()
    await expect(page.locator('#voice_record')).to_have_attribute('aria-label', 'Stop speaking')
    assert replies == [{'text': 'I can work with registered documents and company apps.'}]
    assert not starts
    await page.locator('#voice_record').click()
    await expect(page.locator('#voice_waveform')).to_be_hidden()
    await expect(page.locator('#btn_execute')).to_be_enabled()


async def test_verified_document_answer_is_visible_as_safe_text(dashboard_page):
    page, _ = dashboard_page
    answer = 'The customer reported a billing problem. <img src=x onerror=alert(1)>'
    await page.evaluate('renderReport', {
        'status': 'completed', 'verification': {'verified': True},
        'tasks': [{'verification_capability': 'documents', 'status': 'COMPLETED',
                   'result': {'answer': answer, 'verification': {'verified': True}}}],
    })
    await expect(page.locator('#final_report > .report-message')).to_have_text(answer)
    assert await page.locator('#final_report img').count() == 0
    await page.evaluate('renderReport', {
        'status': 'failed', 'verification': {'verified': False},
        'tasks': [{'verification_capability': 'documents', 'status': 'FAILED',
                   'result': {'answer': 'An unverified claim', 'verification': {'verified': False}}}],
    })
    assert 'An unverified claim' not in await page.locator('#final_report').inner_text()
