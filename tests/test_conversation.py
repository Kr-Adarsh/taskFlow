"""Read-only LLM intake, routing contracts and provider failure isolation."""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from backend.app.api import conversation as api
from backend.app.agent.provider import FakeProvider, ProviderError
from backend.app.agent.verifier import snapshot_state
from backend.app.conversation import ConversationDecision, conversation_prompt
from backend.app.main import app
from backend.app.workspace.db import get_db_connection

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize('route,reply', [
    ('reply', 'I can use the company apps, read registered documents and run local analysis.'),
    ('reply', 'Email sending is unavailable. I can help prepare a local file instead.'),
    ('execute', ''),
    ('clarify', 'Which document do you mean?'),
])
async def test_intake_uses_llm_without_starting_runs_or_changing_workspace(monkeypatch, route, reply):
    provider = FakeProvider([{'route': route, 'reply': reply}])
    monkeypatch.setattr(api, 'get_default_provider', lambda: provider)
    before = snapshot_state()
    with get_db_connection() as connection:
        runs_before = connection.execute('SELECT count(*) FROM runs').fetchone()[0]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/api/conversation', json={'message': 'A naturally phrased user request'})
    assert response.status_code == 200
    assert response.json()['route'] == route
    assert response.json()['reply'] == reply
    assert len(provider.call_history) == 1
    assert snapshot_state() == before
    with get_db_connection() as connection:
        assert connection.execute('SELECT count(*) FROM runs').fetchone()[0] == runs_before


def test_prompt_uses_current_catalog_and_registry_without_private_paths(monkeypatch):
    from backend.app import conversation
    monkeypatch.setattr(conversation, 'list_documents', lambda: [SimpleNamespace(
        filename='registered.txt', title='Current document', doc_type='text',
        filepath='/private/hidden.txt', content_preview='Private document contents')])
    messages = conversation_prompt('Which files are available?')
    context = json.loads(messages[1]['content'])['application_context']
    assert context['file_catalog'] == [{'document_id': 'registered.txt', 'title': 'Current document', 'type': 'text'}]
    names = {tool['name'] for tool in context['capabilities']}
    assert {'read_document_chunks', 'browser_open', 'execute_python'} <= names
    assert '/private/' not in json.dumps(messages)
    assert 'Private document contents' not in json.dumps(messages)
    assert context['total_files'] == 1 and not context['catalog_truncated']


@pytest.mark.parametrize('decision', [
    {'route': 'execute', 'reply': 'I already saved it.'},
    {'route': 'reply', 'reply': '   '},
    {'route': 'clarify', 'reply': ''},
    {'route': 'browser_open', 'reply': ''},
    {'route': 'reply', 'reply': 'OK', 'tool_args': {'url': '/workspace/finance'}},
])
def test_invalid_intake_cannot_become_a_task_or_empty_reply(decision):
    with pytest.raises(ValidationError):
        ConversationDecision.model_validate(decision)


@pytest.mark.parametrize('invalid', [
    {}, {'message': ''}, {'message': '   '}, {'message': 'x' * 4001},
    {'message': 'Hello', 'route': 'execute'},
])
async def test_bad_requests_do_not_call_provider(monkeypatch, invalid):
    def unexpected():
        pytest.fail('Invalid input reached the provider')
    monkeypatch.setattr(api, 'get_default_provider', unexpected)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        assert (await client.post('/api/conversation', json=invalid)).status_code == 422


@pytest.mark.parametrize('failure', ['provider', 'schema', 'timeout', 'config'])
async def test_intake_failure_stops_without_falling_back_to_execution(monkeypatch, failure):
    class UnavailableProvider(FakeProvider):
        async def generate_structured(self, messages, response_schema, temperature=0):
            if failure == 'provider':
                raise ProviderError('Sensitive transport details must not be returned')
            if failure == 'schema':
                return await super().generate_structured(messages, response_schema)
            await asyncio.sleep(1)
    def factory():
        if failure == 'config':
            raise ValueError('Sensitive configuration details')
        return UnavailableProvider([{'route': 'execute', 'reply': 'unvalidated'}])
    monkeypatch.setattr(api, 'get_default_provider', factory)
    if failure == 'timeout':
        monkeypatch.setattr(api, 'INTAKE_TIMEOUT_SECONDS', 0.01)
    before = snapshot_state()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        result = await client.post('/api/conversation', json={'message': 'Please process my request'})
        assert result.status_code == (504 if failure == 'timeout' else 503)
        assert 'No task was started' in result.json()['detail']
        assert 'Sensitive' not in result.text
        assert (await client.get('/health')).status_code == 200
    assert snapshot_state() == before
