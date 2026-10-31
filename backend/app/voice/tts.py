"""Optional CPU Kokoro speech generation; no desktop audio device is required."""
from importlib.util import find_spec
from io import BytesIO
import logging
import os
from pathlib import Path
from threading import Lock
import wave

MAX_TEXT_CHARS = 500
MAX_AUDIO_SECONDS = 45
ASSET_HASHES = {
    "kokoro-v1.0.onnx": "beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
_engine = None
_lock = Lock()
logger = logging.getLogger(__name__)


class SpeechError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def asset_paths() -> tuple[Path, Path]:
    root = Path(os.getenv("TASKFLOW_TTS_MODEL_DIR", str(Path.home() / ".cache/taskflow/tts")))
    return root / "kokoro-v1.0.onnx", root / "voices-v1.0.bin"


def available() -> bool:
    return (
        os.getenv("TASKFLOW_TTS_ENABLED", "1").lower() in {"1", "true", "yes"}
        and find_spec("kokoro_onnx") is not None
        and all(path.is_file() and path.stat().st_size > 0 for path in asset_paths())
    )


def _load_engine():
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    model, voices = asset_paths()
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, int(os.getenv("TASKFLOW_TTS_CPU_THREADS", "2")))
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    return Kokoro.from_session(session, str(voices))


def synthesize(text: str) -> bytes:
    global _engine
    text = text.strip()
    if not text or len(text) > MAX_TEXT_CHARS:
        raise SpeechError(422, "Speech text must contain between 1 and 500 characters.")
    if not available():
        raise SpeechError(503, "Spoken replies are unavailable. The task result is still shown on screen.")
    if not _lock.acquire(blocking=False):
        raise SpeechError(429, "Speech generation is busy. The task result is still shown on screen.")
    try:
        import numpy as np

        try:
            if _engine is None:
                _engine = _load_engine()
            samples, rate = _engine.create(
                text, voice=os.getenv("TASKFLOW_TTS_VOICE", "af_heart"),
                speed=float(os.getenv("TASKFLOW_TTS_SPEED", "1.0")), lang="en-us",
            )
            samples = np.asarray(samples, dtype=np.float32).reshape(-1)
            if rate != 24000 or not len(samples) or not np.isfinite(samples).all():
                raise ValueError("Invalid speech audio")
            if len(samples) > MAX_AUDIO_SECONDS * rate:
                raise ValueError("Speech audio exceeds duration limit")
            pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
            output = BytesIO()
            with wave.open(output, "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(rate)
                writer.writeframes(pcm.tobytes())
            return output.getvalue()
        except Exception as error:
            logger.exception("Kokoro speech generation failed")
            raise SpeechError(503, "Speech generation failed. The task result is still shown on screen.") from error
    finally:
        _lock.release()


if __name__ == "__main__":
    import argparse
    import hashlib
    import urllib.request

    parser = argparse.ArgumentParser(description="Cache the Kokoro model and voice pack for offline serving.")
    parser.add_argument("--download-model", required=True, action="store_true")
    parser.parse_args()
    def digest(path):
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    for path in asset_paths():
        expected = ASSET_HASHES[path.name]
        if path.is_file():
            if digest(path) != expected:
                raise SystemExit(f"Existing {path.name} does not match the official model; it was left unchanged.")
            print(f"Already cached: {path.name}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        if not partial.is_file() or digest(partial) != expected:
            urllib.request.urlretrieve(
                "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/" + path.name,
                partial,
            )
        if digest(partial) != expected:
            raise SystemExit(f"Checksum mismatch for {path.name}; incomplete file was not activated.")
        partial.replace(path)
        print(f"Cached: {path.name}")
