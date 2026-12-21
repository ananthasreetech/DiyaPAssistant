from __future__ import annotations

import time

import streamlit as st
import streamlit.components.v1 as components

from config import BASE_DIR

AVATAR_IDLE = BASE_DIR / "diya_idle.png"
AVATAR_TALKING = BASE_DIR / "diya_talking.mp4"
AVATAR_SPEAKING = BASE_DIR / "diya_speaking.png"


def _render_idle_avatar() -> None:
    try:
        st.image(AVATAR_IDLE.read_bytes(), width="stretch")
    except OSError:
        st.markdown(
            "<p style='text-align:center;font-size:3rem;margin:0'>🪔</p>",
            unsafe_allow_html=True,
        )


def render_avatar_and_audio(
    state: str,
    audio_b64: str | None,
    avatar_stop_time: float,
) -> None:
    """Render the current avatar and, while speaking, the synthesized audio."""
    if state != "speaking" or not audio_b64:
        _render_idle_avatar()
        return

    try:
        if avatar_stop_time > 0 and time.time() >= avatar_stop_time:
            _render_idle_avatar()
        elif AVATAR_TALKING.exists():
            st.video(
                AVATAR_TALKING.read_bytes(),
                format="video/mp4",
                autoplay=True,
                loop=True,
                muted=True,
            )
        else:
            avatar_path = AVATAR_SPEAKING if AVATAR_SPEAKING.exists() else AVATAR_IDLE
            st.image(avatar_path.read_bytes(), width="stretch")
    except OSError:
        st.markdown(
            "<p style='text-align:center;font-size:3rem;margin:0'>🔊</p>",
            unsafe_allow_html=True,
        )

    components.html(
        f"""<html><body style="margin:0;padding:0;background:transparent">
        <audio id="diya-audio" controls autoplay playsinline
               style="width:100%;height:44px"></audio>
        <div id="playback-status" style="font:12px sans-serif;color:#666"></div>
        <script>
        (function(){{
          var binary=atob("{audio_b64}"),bytes=new Uint8Array(binary.length);
          for(var i=0;i<binary.length;i++)bytes[i]=binary.charCodeAt(i);
          var audio=document.getElementById("diya-audio");
          audio.src=URL.createObjectURL(new Blob([bytes],{{type:"audio/mpeg"}}));
          audio.play().then(function(){{
            document.getElementById("playback-status").textContent="";
          }}).catch(function(){{
            document.getElementById("playback-status").textContent=
              "Autoplay was blocked — tap Play to hear Diya.";
          }});
        }})();
        </script>
        </body></html>""",
        height=70,
    )