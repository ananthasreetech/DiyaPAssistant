import io
import os
import tempfile
import wave

import groq as groq_sdk

from config import (
    AVG_LOGPROB_THRESHOLD,
    NO_SPEECH_PROB_THRESHOLD,
    WHISPER_HALLUCINATIONS,
    WHISPER_MODEL,
)

def _is_hallucination(text: str) -> bool:
    cleaned = text.strip().lower().rstrip(".")
    if cleaned in WHISPER_HALLUCINATIONS:
        return True
    if len(cleaned) <= 2:
        return True
    if all(char in "., !?-_" for char in cleaned):
        return True
    return False


def _has_non_ascii(text: str) -> bool:
    try:
        text.encode("ascii")
        return False
    except UnicodeEncodeError:
        return True


def _wav_duration_seconds(audio_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
            frame_rate = wav_file.getframerate()
            if frame_rate <= 0:
                return 0.0
            return wav_file.getnframes() / frame_rate
    except (EOFError, wave.Error):
        return 0.0


def transcribe(audio_bytes: bytes, api_key: str, client=None) -> str:
    if not audio_bytes:
        return ""
    if _wav_duration_seconds(audio_bytes) < 0.01:
        return ""
    client = client or groq_sdk.Groq(api_key=api_key)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        with open(tmp_path, "rb") as f:
            result = client.audio.transcriptions.create(
                model=WHISPER_MODEL,
                file=f,
                response_format="verbose_json",
                language="en",
            )

        no_speech = getattr(result, "no_speech_prob", None)
        if no_speech is None:
            segs = getattr(result, "segments", []) or []
            if segs:
                no_speech = max(
                    (segment.get("no_speech_prob", 0) for segment in segs),
                    default=0,
                )
        if no_speech is not None and no_speech >= NO_SPEECH_PROB_THRESHOLD:
            return ""

        segments = getattr(result, "segments", []) or []
        if segments:
            average_log_probability = sum(
                segment.get("avg_logprob", 0) for segment in segments
            ) / len(segments)
            if average_log_probability < AVG_LOGPROB_THRESHOLD:
                return ""

        text = (getattr(result, "text", "") or "").strip()
        if _has_non_ascii(text) or _is_hallucination(text):
            return ""
        return text
    finally:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass