"""Speech is optional, bounded, and cannot start tasks or mutate the workspace."""
from io import BytesIO
import threading
from types import SimpleNamespace
import wave

import httpx
import numpy as np
import pytest

from backend.app.main import app
from backend.app.voice import stt


@pytest.fixture
def speech(monkeypatch):
    monkeypatch.setattr(stt, "available", lambda: True)
    monkeypatch.setattr(stt, "_model", None)
    monkeypatch.setattr(stt, "_inference_lock", threading.Lock())
    monkeypatch.setattr(stt, "_decode_audio", lambda payload: np.full(16000, 0.05, dtype=np.float32))


def segment(text, **overrides):
    return SimpleNamespace(text=text, compression_ratio=overrides.get('compression_ratio', 1.0),
                           no_speech_prob=overrides.get('no_speech_prob', 0.1),
                           avg_logprob=overrides.get('avg_logprob', -0.2))


def test_reuses_model_and_dictation_filters(speech, monkeypatch):
    loads, options = [], []

    class Model:
        def transcribe(self, audio, **kwargs):
            options.append(kwargs)
            return iter([segment('Read invoice 1044.'), segment('noise', no_speech_prob=0.9),
                         segment('repeated', compression_ratio=3), segment('???'),
                         segment('bad', avg_logprob=-2)]), SimpleNamespace(language='en')

    def load(settings):
        loads.append(settings)
        return Model()

    monkeypatch.setattr(stt, '_load_model', load)
    for _ in range(2):
        assert stt.transcribe(b'audio')['text'] == 'Read invoice 1044.'
    assert len(loads) == 1
    assert options[0]['beam_size'] == options[0]['best_of'] == 1
    assert options[0]['condition_on_previous_text'] is False
    assert options[0]['vad_filter'] is True


def test_silence_does_not_load_model(speech, monkeypatch):
    monkeypatch.setattr(stt, '_decode_audio', lambda payload: np.zeros(16000, dtype=np.float32))
    monkeypatch.setattr(stt, '_load_model', lambda settings: pytest.fail('Silence loaded the model'))
    assert stt.transcribe(b'audio')['text'] == ''


def test_busy_and_failures_release_worker(speech, monkeypatch):
    stt._inference_lock.acquire()
    with pytest.raises(stt.SpeechError) as busy:
        stt.transcribe(b'audio')
    assert busy.value.status == 429
    stt._inference_lock.release()
    monkeypatch.setattr(stt, '_load_model', lambda settings: (_ for _ in ()).throw(RuntimeError('private path')))
    with pytest.raises(stt.SpeechError) as missing:
        stt.transcribe(b'audio')
    assert missing.value.status == 503
    assert 'private path' not in missing.value.detail
    assert not stt._inference_lock.locked()


def test_generator_failure_releases_worker(speech, monkeypatch):
    def segments():
        yield segment('partial')
        raise RuntimeError('decoder failed')
    model = SimpleNamespace(transcribe=lambda *args, **kwargs: (segments(), SimpleNamespace(language='en')))
    monkeypatch.setattr(stt, '_model', model)
    with pytest.raises(stt.SpeechError) as failure:
        stt.transcribe(b'audio')
    assert failure.value.status == 503
    assert not stt._inference_lock.locked()


@pytest.mark.anyio
async def test_endpoint_is_only_transcription_and_typed_routes_survive(speech, monkeypatch):
    from backend.app.agent.verifier import snapshot_state
    from backend.app.workspace.db import get_db_connection
    before = snapshot_state()
    with get_db_connection() as connection:
        before_runs = connection.execute('SELECT count(*) FROM runs').fetchone()[0]
    monkeypatch.setattr(stt, '_load_model', lambda settings: SimpleNamespace(
        transcribe=lambda *a, **k: (iter([segment('Read invoice 1044.')]), SimpleNamespace(language='en'))))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post('/api/voice/transcribe', content=b'audio', headers={'content-type': 'audio/webm;codecs=opus'})
        assert response.status_code == 200
        assert response.json()['text'] == 'Read invoice 1044.'
        assert (await client.get('/health')).status_code == 200
        assert (await client.get('/dashboard')).status_code == 200
        monkeypatch.setattr(stt, 'available', lambda: False)
        assert (await client.get('/api/voice/status')).json()['available'] is False
        assert (await client.post('/api/voice/transcribe', content=b'audio')).status_code == 503
        assert (await client.get('/dashboard')).status_code == 200
        assert (await client.get('/api/runs/missing')).status_code == 404
    assert snapshot_state() == before
    with get_db_connection() as connection:
        assert connection.execute('SELECT count(*) FROM runs').fetchone()[0] == before_runs


@pytest.mark.anyio
async def test_upload_validation(speech, monkeypatch):
    monkeypatch.setattr(stt, 'MAX_UPLOAD_BYTES', 8)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        assert (await client.post('/api/voice/transcribe', content=b'text', headers={'content-type': 'text/plain'})).status_code == 415
        assert (await client.post('/api/voice/transcribe', content=b'', headers={'content-type': 'audio/wav'})).status_code == 422
        async def chunks():
            yield b'12345'
            yield b'67890'
        assert (await client.post('/api/voice/transcribe', content=chunks(), headers={'content-type': 'audio/wav'})).status_code == 413


@pytest.mark.anyio
async def test_transcription_does_not_block_health(speech, monkeypatch):
    import asyncio
    started, finish = threading.Event(), threading.Event()

    def slow(payload):
        started.set()
        assert finish.wait(5)
        return {'text': 'test', 'language': 'en', 'duration_seconds': 1}

    monkeypatch.setattr(stt, 'transcribe', slow)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        task = asyncio.create_task(client.post('/api/voice/transcribe', content=b'audio', headers={'content-type': 'audio/wav'}))
        try:
            for _ in range(100):
                if started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert started.is_set()
            assert (await asyncio.wait_for(client.get('/health'), 1)).status_code == 200
        finally:
            finish.set()
            await task


def wav(seconds=1, rate=48000):
    out = BytesIO()
    with wave.open(out, 'wb') as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(np.zeros((int(seconds * rate), 2), dtype=np.int16).tobytes())
    return out.getvalue()


def test_real_decode_resamples_and_bounds_duration():
    pytest.importorskip('av')
    audio = stt._decode_audio(wav())
    assert audio.dtype == np.float32 and len(audio) == 16000
    with pytest.raises(stt.SpeechError) as long:
        stt._decode_audio(wav(61, rate=16000))
    assert long.value.status == 413
    for payload in (b'garbage', b'RIFF0000WAVEbroken', b'#EXTM3U\nhttp://example.com/test'):
        with pytest.raises(stt.SpeechError) as invalid:
            stt._decode_audio(payload)
        assert invalid.value.status == 422
