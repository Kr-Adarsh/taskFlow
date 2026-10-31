"""Optional speech generation cannot change task results or workspace records."""
from io import BytesIO
import threading
from types import SimpleNamespace
import wave

import httpx
import numpy as np
import pytest

from backend.app.main import app
from backend.app.voice import tts


@pytest.fixture
def speech_output(monkeypatch):
    monkeypatch.setattr(tts, 'available', lambda: True)
    monkeypatch.setattr(tts, '_engine', None)
    monkeypatch.setattr(tts, '_lock', threading.Lock())


def test_kokoro_reuses_engine_and_returns_pcm(speech_output, monkeypatch):
    calls, loads = [], []
    def create(text, **kwargs):
        calls.append((text, kwargs))
        return np.array([-2, -0.2, 0.2, 2], dtype=np.float32), 24000
    def load():
        loads.append(True)
        return SimpleNamespace(create=create)
    monkeypatch.setattr(tts, '_load_engine', load)
    for _ in range(2):
        with wave.open(BytesIO(tts.synthesize('  Task complete.  '))) as reader:
            assert reader.getframerate() == 24000
            assert reader.getnchannels() == 1 and reader.getsampwidth() == 2
            assert reader.getnframes() == 4
    assert len(loads) == 1
    assert calls[0] == ('Task complete.', {'voice': 'af_heart', 'speed': 1.0, 'lang': 'en-us'})


def test_busy_and_failures_release_lock(speech_output, monkeypatch):
    tts._lock.acquire()
    with pytest.raises(tts.SpeechError) as busy:
        tts.synthesize('Test')
    assert busy.value.status == 429
    tts._lock.release()
    monkeypatch.setattr(tts, '_load_engine', lambda: (_ for _ in ()).throw(RuntimeError('private-path')))
    with pytest.raises(tts.SpeechError) as failure:
        tts.synthesize('Test')
    assert failure.value.status == 503
    assert 'private-path' not in failure.value.detail
    assert not tts._lock.locked()


def test_availability_requires_local_assets_and_can_be_disabled(tmp_path, monkeypatch):
    model, voices = tmp_path / 'model.onnx', tmp_path / 'voices.bin'
    monkeypatch.setattr(tts, 'find_spec', lambda name: object())
    monkeypatch.setattr(tts, 'asset_paths', lambda: (model, voices))
    monkeypatch.setenv('TASKFLOW_TTS_ENABLED', '1')
    assert not tts.available()
    model.write_bytes(b'model')
    assert not tts.available()
    voices.write_bytes(b'voices')
    assert tts.available()
    monkeypatch.setenv('TASKFLOW_TTS_ENABLED', '0')
    assert not tts.available()


@pytest.mark.parametrize('text', ['', ' ', 'x' * 501])
def test_text_limits(speech_output, text):
    with pytest.raises(tts.SpeechError) as failure:
        tts.synthesize(text)
    assert failure.value.status == 422


@pytest.mark.parametrize('samples,rate', [(np.array([np.nan]), 24000), (np.array([]), 24000), (np.zeros(4), 16000)])
def test_invalid_audio_is_rejected(speech_output, monkeypatch, samples, rate):
    monkeypatch.setattr(tts, '_engine', SimpleNamespace(create=lambda *a, **k: (samples, rate)))
    with pytest.raises(tts.SpeechError) as failure:
        tts.synthesize('Test')
    assert failure.value.status == 503
    assert not tts._lock.locked()


@pytest.mark.anyio
async def test_speech_endpoint_never_writes_workspace(speech_output, monkeypatch):
    from backend.app.agent.verifier import snapshot_state
    from backend.app.workspace.db import get_db_connection
    before = snapshot_state()
    with get_db_connection() as connection:
        runs = connection.execute('SELECT count(*) FROM runs').fetchone()[0]
    monkeypatch.setattr(tts, '_load_engine', lambda: SimpleNamespace(create=lambda *a, **k: (np.zeros(24000), 24000)))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/api/voice/speak', json={'text': 'The task is complete.'})
        assert response.status_code == 200
        assert response.headers['content-type'] == 'audio/wav'
        assert response.headers['cache-control'] == 'no-store'
        with wave.open(BytesIO(response.content)) as reader:
            assert reader.getnframes() == 24000
        for body in [{'text': ''}, {'text': ' '}, {'text': 'x' * 501}, {'text': 'test', 'voice': 'unknown'}]:
            assert (await client.post('/api/voice/speak', json=body)).status_code == 422
        monkeypatch.setattr(tts, 'available', lambda: False)
        assert (await client.post('/api/voice/speak', json={'text': 'test'})).status_code == 503
        assert (await client.get('/health')).status_code == 200
    assert snapshot_state() == before
    with get_db_connection() as connection:
        assert connection.execute('SELECT count(*) FROM runs').fetchone()[0] == runs


@pytest.mark.anyio
async def test_generation_keeps_health_responsive(speech_output, monkeypatch):
    import asyncio
    started, finish = threading.Event(), threading.Event()
    def slow(text):
        started.set()
        assert finish.wait(5)
        return b'audio'
    monkeypatch.setattr(tts, 'synthesize', slow)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        task = asyncio.create_task(client.post('/api/voice/speak', json={'text': 'test'}))
        try:
            for _ in range(100):
                if started.is_set(): break
                await asyncio.sleep(0.01)
            assert started.is_set()
            assert (await asyncio.wait_for(client.get('/health'), 1)).status_code == 200
        finally:
            finish.set()
            await task
