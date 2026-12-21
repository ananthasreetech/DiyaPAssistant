import asyncio
import concurrent.futures
import io

import edge_tts
from mutagen.mp3 import MP3

from config import TTS_VOICE


async def _tts_async(text: str) -> tuple[bytes, float]:
    communicate = edge_tts.Communicate(text, TTS_VOICE)
    chunks: list[bytes] = []
    last_word_end_s = 0.0
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
        elif chunk["type"] == "WordBoundary":
            end_s = (chunk["offset"] + chunk["duration"]) / 10_000_000
            last_word_end_s = max(last_word_end_s, end_s)
    return b"".join(chunks), last_word_end_s


def _estimate_audio_duration(audio_bytes: bytes, text: str) -> float:
    try:
        return max(1.0, MP3(io.BytesIO(audio_bytes)).info.length)
    except Exception:
        return max(1.0, len(text.split()) / 2.5)


def synthesize(text: str) -> tuple[bytes, float, float]:
    if not text.strip():
        return b"", 0.0, 0.0

    def run() -> tuple[bytes, float]:
        return asyncio.run(_tts_async(text))

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        audio_bytes, word_end_s = pool.submit(run).result(timeout=300)

    mp3_duration = _estimate_audio_duration(audio_bytes, text)
    word_duration = word_end_s + 0.25 if word_end_s > 0 else 0.0
    actual_duration = max(mp3_duration, word_duration)
    return audio_bytes, actual_duration + 1.0, actual_duration