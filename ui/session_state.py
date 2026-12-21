from __future__ import annotations

import time
from typing import Any, MutableMapping


def initialize_session_state(state: MutableMapping[str, Any]) -> None:
    defaults: dict[str, Any] = {
        "chat_history": [],
        "playing_tts": None,
        "audio_b64": None,
        "last_summary": None,
        "last_error": None,
        "pending_text": None,
        "speech_end_time": None,
        "avatar_stop_time": 0.0,
        "api_key": "",
        "tavily_key": "",
        "recorder_key": 0,
        "diya_state": "ready",
        "memory": None,
        "continuous": False,
        "last_activity": time.time(),
        "thinking_start_time": 0.0,
        "last_audio_hash": None,
    }
    for key, value in defaults.items():
        if key not in state:
            state[key] = value