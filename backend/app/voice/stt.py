"""Whisper dictation settings adapted from the author's whisper-dictate project."""
from dataclasses import dataclass
from importlib.util import find_spec
from io import BytesIO
import logging
import os
from threading import Lock

SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 60
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
_inference_lock = Lock()
_model = None
logger = logging.getLogger(__name__)


class SpeechError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


@dataclass(frozen=True)
class Settings:
    model: str
    language: str | None
    device: str
    compute_type: str
    cpu_threads: int

    @classmethod
    def from_env(cls):
        device = os.getenv("TASKFLOW_STT_DEVICE", "cpu")
        language = os.getenv("TASKFLOW_STT_LANGUAGE", "en")
        return cls(
            model=os.getenv("TASKFLOW_STT_MODEL", "small.en"),
            language=None if language == "auto" else language,
            device=device,
            compute_type=os.getenv("TASKFLOW_STT_COMPUTE_TYPE", "float16" if device == "cuda" else "int8"),
            cpu_threads=max(1, int(os.getenv("TASKFLOW_STT_CPU_THREADS", "2"))),
        )


def available() -> bool:
    return os.getenv("TASKFLOW_STT_ENABLED", "1").lower() in {"1", "true", "yes"} and all(
        find_spec(name) is not None for name in ("faster_whisper", "av")
    )


def _load_model(settings: Settings, *, download: bool = False):
    from faster_whisper import WhisperModel

    return WhisperModel(
        settings.model, device=settings.device, compute_type=settings.compute_type,
        cpu_threads=settings.cpu_threads, num_workers=1,
        # Serving requests must not initiate model downloads or depend on network access.
        local_files_only=not download,
    )


def _decode_audio(payload: bytes):
    import av
    import numpy as np

    chunks = []
    samples = 0
    try:
        if payload.startswith(b"RIFF") and payload[8:12] == b"WAVE":
            container_format = "wav"
        elif payload.startswith(b"OggS"):
            container_format = "ogg"
        elif payload.startswith(b"\x1a\x45\xdf\xa3"):
            container_format = "matroska"
        elif payload[4:8] == b"ftyp":
            container_format = "mov"
        else:
            raise SpeechError(422, "The recording is not a supported audio file.")
        with av.open(BytesIO(payload), format=container_format) as container:
            if not container.streams.audio:
                raise SpeechError(422, "The recording contains no audio.")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
            for frame in container.decode(audio=0):
                for output in resampler.resample(frame):
                    samples += output.samples
                    if samples > MAX_AUDIO_SECONDS * SAMPLE_RATE:
                        raise SpeechError(413, "Recordings must be 60 seconds or shorter.")
                    chunks.append(output.to_ndarray().reshape(-1))
            for output in resampler.resample(None):
                samples += output.samples
                if samples > MAX_AUDIO_SECONDS * SAMPLE_RATE:
                    raise SpeechError(413, "Recordings must be 60 seconds or shorter.")
                chunks.append(output.to_ndarray().reshape(-1))
    except SpeechError:
        raise
    except (av.FFmpegError, ValueError, EOFError) as error:
        raise SpeechError(422, "The recording could not be decoded. Please record again.") from error
    if not chunks:
        raise SpeechError(422, "The recording is empty. Please record again.")
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def transcribe(payload: bytes) -> dict:
    global _model
    if not available():
        raise SpeechError(503, "Voice input is unavailable on this server. You can still type.")
    if not payload:
        raise SpeechError(422, "The recording is empty. Please record again.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise SpeechError(413, "The recording is too large. Please record a shorter instruction.")
    if not _inference_lock.acquire(blocking=False):
        raise SpeechError(429, "Voice input is busy. Please try again shortly.")
    try:
        import numpy as np

        audio = _decode_audio(payload)
        duration = len(audio) / SAMPLE_RATE
        if duration < 0.2 or np.sqrt(np.mean(audio * audio)) <= 0.0015:
            return {"text": "", "language": None, "duration_seconds": round(duration, 3)}
        settings = Settings.from_env()
        if _model is None:
            try:
                _model = _load_model(settings)
            except Exception as error:
                logger.exception("Could not load the configured speech model")
                raise SpeechError(503, "The speech model is unavailable. You can still type.") from error
        try:
            segments, info = _model.transcribe(
                audio,
                language=settings.language,
                initial_prompt="Standard conversational English, including Indian English terms and natural punctuation.",
                condition_on_previous_text=False,
                temperature=0.0, beam_size=1, best_of=1,
                repetition_penalty=1.1, no_repeat_ngram_size=3,
                compression_ratio_threshold=2.4, no_speech_threshold=0.6,
                log_prob_threshold=-1.0,
                # Bundled Silero replaces desktop Torch VAD for complete browser recordings.
                vad_filter=True,
                vad_parameters={"threshold": 0.35, "min_speech_duration_ms": 200,
                                "min_silence_duration_ms": 700, "speech_pad_ms": 300},
            )
            text = " ".join(
                segment.text.strip() for segment in segments
                if segment.compression_ratio <= 2.4 and segment.no_speech_prob <= 0.6
                and segment.avg_logprob >= -1.0 and any(c.isalnum() for c in segment.text)
            )
        except Exception as error:
            logger.exception("Speech transcription failed")
            raise SpeechError(503, "Transcription failed. Please try again or type your objective.") from error
        if len(text) > 4000:
            raise SpeechError(422, "The transcript is too long. Please record a shorter objective.")
        return {"text": text, "language": info.language, "duration_seconds": round(duration, 3)}
    finally:
        _inference_lock.release()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare the configured local speech model.")
    parser.add_argument("--download-model", action="store_true", required=True)
    parser.parse_args()
    _load_model(Settings.from_env(), download=True)
    print("Speech model cached. Restart the server after changing speech settings.")
