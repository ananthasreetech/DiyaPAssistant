import io
import wave
from unittest.mock import Mock

from services.stt_services import transcribe


def _wav_bytes(frame_count: int) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00" * frame_count)
    return output.getvalue()


def test_transcribe_rejects_header_only_wav_before_api_call():
    client = Mock()

    assert transcribe(_wav_bytes(0), "test-key", client) == ""
    client.audio.transcriptions.create.assert_not_called()
