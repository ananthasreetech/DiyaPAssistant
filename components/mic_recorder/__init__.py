import base64
import os

import streamlit as st
from streamlit.components.v1 import declare_component


_FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")
_mic_recorder = declare_component("diya_mic_recorder", path=_FRONTEND_DIR)


def mic_recorder(
    start_prompt: str = "Tap to record",
    stop_prompt: str = "Tap to stop",
    auto_start: bool = False,
    silence_timeout: float = 2.2,
    max_duration: float = 8.0,
    key: str | None = None,
) -> dict | None:
    if "_last_diya_mic_recorder_id" not in st.session_state:
        st.session_state._last_diya_mic_recorder_id = 0

    component_value = _mic_recorder(
        start_prompt=start_prompt,
        stop_prompt=stop_prompt,
        auto_start=auto_start,
        silence_timeout=silence_timeout,
        max_duration=max_duration,
        key=key,
        default=None,
    )
    if component_value is None:
        return None

    recording_id = component_value["id"]
    if recording_id <= st.session_state._last_diya_mic_recorder_id:
        return None

    st.session_state._last_diya_mic_recorder_id = recording_id
    return {
        "bytes": base64.b64decode(component_value["audio_base64"]),
        "sample_rate": component_value["sample_rate"],
        "sample_width": component_value["sample_width"],
        "format": component_value["format"],
        "id": recording_id,
    }
