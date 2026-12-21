import json

from core.memory import (
    _default_memory,
    build_memory_context,
    load_memory,
    save_memory,
    update_memory_bg,
)
from core.prompts import build_system_prompt


class FakeLLM:
    def __init__(self, content: str) -> None:
        self.content = content

    def invoke(self, _prompt: str):
        return type("Response", (), {"content": self.content})()


def test_memory_round_trips_as_utf8_json(tmp_path):
    path = tmp_path / "memory.json"
    memory = _default_memory()
    memory["user_name"] = "Diya"
    memory["current_speaker"] = "Diya"
    memory["preferences"] = {"language": "English"}

    save_memory(memory, path)

    assert load_memory(path) == memory
    assert json.loads(path.read_text(encoding="utf-8"))["user_name"] == "Diya"


def test_load_memory_recovers_from_invalid_json(tmp_path):
    path = tmp_path / "memory.json"
    path.write_text("{not valid json", encoding="utf-8")

    assert load_memory(path) == _default_memory()


def test_memory_update_merges_and_persists(tmp_path):
    path = tmp_path / "memory.json"
    memory = _default_memory()
    llm = FakeLLM(
        '{"user_name":"Asha","preferences":{"drink":"chai"},'
        '"relationships":{},"past_topics":["music"]}'
    )

    update_memory_bg(memory, "My name is Asha", "Nice to meet you", llm, path)

    saved = load_memory(path)
    assert saved["user_name"] == "Asha"
    assert saved["primary_user"] == "Asha"
    assert saved["current_speaker"] == "Asha"
    assert saved["preferences"] == {"drink": "chai"}
    assert saved["past_topics"] == ["music"]
    assert saved["conversation_count"] == 1
    assert saved["last_seen"]


def test_prompt_includes_known_user_context():
    memory = _default_memory()
    memory["user_name"] = "Asha"
    memory["preferences"] = {"drink": "chai"}
    memory["past_topics"] = ["music"]

    context = build_memory_context(memory)
    prompt = build_system_prompt(memory)

    assert "User name: Asha" in context
    assert "Known preferences" in context
    assert "Asha" in prompt
    assert "music" in prompt