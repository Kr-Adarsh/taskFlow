"""Safe Gemini quota/timeout notices through intake and persisted run failures."""
import json

import httpx
import pytest

from backend.app.agent import provider as providers
from backend.app.agent.provider import GeminiProvider, ProviderError, FakeProvider
from backend.app.agent.verifier import snapshot_state
from backend.app.agent_v2.graph import AgentRunner
from backend.app.api import conversation
from backend.app.conversation import ConversationDecision
from backend.app.main import app
from backend.app.tools.browser_tools import browser_manager
from backend.app.workspace.db import get_db_connection
from backend.app.workspace.models import InvoiceCreate
from backend.app.workspace.seed import reset_demo_env
from backend.app.workspace.service import create_invoice

pytestmark = pytest.mark.anyio
SECRET = 'private-upstream-value'


def quota_body(quota_id):
    return {'error': {'message': SECRET, 'details': [
        {'@type': 'type.googleapis.com/google.rpc.QuotaFailure',
         'violations': [{'quotaId': quota_id}]}]}}


@pytest.mark.parametrize('body,code', [
    (quota_body('GenerateRequestsPerDayPerProjectPerModel'), 'daily_quota'),
    (quota_body('GenerateRequestsPerMinutePerProjectPerModel'), 'rate_limit'),
    ({'error': {'message': SECRET, 'details': None}}, 'rate_limit'),
    ({'error': []}, 'rate_limit'),
    ([], 'rate_limit'),
    (None, 'rate_limit'),
])
async def test_gemini_429_notice_reaches_intake_without_secrets_or_extra_calls(tmp_path, monkeypatch, body, code):
    calls = []
    def send(request):
        calls.append(request)
        return httpx.Response(429, json=body) if body is not None else httpx.Response(429, text=SECRET)
    provider = GeminiProvider(api_key=SECRET, rate_db_path=tmp_path/'limits.db', transport=httpx.MockTransport(send))
    monkeypatch.setattr(conversation, 'get_default_provider', lambda: provider)
    before = snapshot_state()
    with get_db_connection() as connection:
        count = connection.execute('SELECT count(*) FROM runs').fetchone()[0]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/api/conversation', json={'message': 'What can you do?'})
    assert response.status_code == 429
    payload = response.json()
    assert payload['provider_error']['code'] == code
    assert payload['provider_error']['message'] in payload['detail']
    assert 'No task was started' in payload['detail']
    assert 'Gemini' in payload['detail'] and SECRET not in response.text
    assert ('daily' in payload['detail']) == (code == 'daily_quota')
    assert len(calls) == 1 and snapshot_state() == before
    with get_db_connection() as connection:
        assert connection.execute('SELECT count(*) FROM runs').fetchone()[0] == count


async def test_local_daily_guard_also_has_a_public_notice_without_sending_request(tmp_path):
    def unexpected(request):
        pytest.fail('Daily guard sent a provider request')
    provider = GeminiProvider(api_key=SECRET, max_rpd=1, rate_db_path=tmp_path/'limits.db', transport=httpx.MockTransport(unexpected))
    await provider._acquire_rate_limit()
    with pytest.raises(ProviderError, match='daily quota') as failure:
        await provider.generate_structured([], ConversationDecision)
    assert failure.value.notice['code'] == 'daily_quota'
    assert SECRET not in json.dumps(failure.value.notice)
    assert provider.usage_snapshot()['requests'] == 0


@pytest.mark.parametrize('error_type,expected', [(httpx.ReadTimeout, 'provider_timeout'), (httpx.ConnectError, 'provider_unavailable')])
async def test_transport_errors_keep_retry_budget_and_do_not_claim_quota(tmp_path, error_type, expected):
    calls = []
    def send(request):
        calls.append(request)
        raise error_type(SECRET, request=request)
    provider = GeminiProvider(api_key=SECRET, rate_db_path=tmp_path/'limits.db', transport=httpx.MockTransport(send))
    with pytest.raises(ProviderError) as failure:
        await provider.generate_structured([], ConversationDecision)
    assert failure.value.notice['code'] == expected
    assert 'limit' not in failure.value.user_message and 'quota' not in failure.value.user_message
    assert SECRET not in json.dumps(failure.value.notice)
    assert len(calls) == 2


@pytest.mark.parametrize('notice', [
    {'code': 'daily_quota', 'message': "Gemini's daily request limit has been reached. Please try again once the quota resets."},
    {'code': 'provider_unavailable', 'message': 'Gemini is temporarily unavailable. Please try again.'},
])
@pytest.mark.parametrize('saved', [False, True])
async def test_run_failure_persists_notice_and_preserves_saved_changes(monkeypatch, saved, notice):
    reset_demo_env()
    async def noop(*args):
        pass
    monkeypatch.setattr(browser_manager, 'bind_run', noop)
    monkeypatch.setattr(browser_manager, 'close', noop)
    class FailingRun(AgentRunner):
        async def _execute_owned(self, objective, run_id):
            self.pre_state = snapshot_state()
            if saved:
                create_invoice(InvoiceCreate(company='Notice test', invoice_number='NOTICE-1', amount='100', due_date='2026-11-15'))
            raise ProviderError(SECRET, code=notice['code'], user_message=notice['message'])
    result = await FailingRun(provider=FakeProvider()).execute_task('A request interrupted by the provider')
    assert result['status'] == 'failed'
    assert result['report']['provider_error'] == notice
    assert result['report']['error'] == notice['message'] + ' The run stopped. Any saved changes remain.'
    assert SECRET not in json.dumps(result)
    with get_db_connection() as connection:
        count = connection.execute("SELECT count(*) FROM finance_invoices WHERE invoice_number='NOTICE-1'").fetchone()[0]
        event = connection.execute("SELECT payload FROM run_events WHERE run_id=? AND event_type='FINAL_REPORT'", (result['run_id'],)).fetchone()
        assert count == int(saved)
        assert json.loads(event[0])['provider_error'] == notice
        assert connection.execute('SELECT count(*) FROM workspace_lease').fetchone()[0] == 0


async def test_persistent_503_notice_reaches_intake_after_one_retry(tmp_path, monkeypatch):
    calls, waits = [], []
    def send(request):
        calls.append(request)
        return httpx.Response(503, text=SECRET)
    async def sleep(delay):
        waits.append(delay)
    monkeypatch.setattr(providers.asyncio, 'sleep', sleep)
    provider = GeminiProvider(api_key=SECRET, rate_db_path=tmp_path/'limits.db', transport=httpx.MockTransport(send))
    monkeypatch.setattr(conversation, 'get_default_provider', lambda: provider)
    before = snapshot_state()
    with get_db_connection() as connection:
        count = connection.execute('SELECT count(*) FROM runs').fetchone()[0]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/api/conversation', json={'message': 'What can you do?'})
    assert response.status_code == 503
    assert response.json()['provider_error'] == {
        'code': 'provider_unavailable', 'message': 'Gemini is temporarily unavailable. Please try again.'}
    assert 'No task was started' in response.json()['detail'] and SECRET not in response.text
    assert len(calls) == 2 and waits == [1.0] and snapshot_state() == before
    with get_db_connection() as connection:
        assert connection.execute('SELECT count(*) FROM runs').fetchone()[0] == count
