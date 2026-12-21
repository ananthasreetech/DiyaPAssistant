from __future__ import annotations

import datetime
import json
import logging
import os
import tempfile
from pathlib import Path
from threading import RLock
from typing import Any

from config import MEMORY_FILE

_MEMORY_LOCK = RLock()


def _default_memory() -> dict[str, Any]:
    return {
        "primary_user": None,
        "current_speaker": None,
        "user_name": None,
        "preferences": {},
        "relationships": {},
        "past_topics": [],
        "conversation_count": 0,
        "last_seen": None,
    }


def load_memory(path: Path = MEMORY_FILE) -> dict[str, Any]:
    try:
        with _MEMORY_LOCK, path.open("r", encoding="utf-8") as memory_file:
            data = json.load(memory_file)
        if not isinstance(data, dict):
            raise ValueError("Memory document must contain a JSON object")
        memory = _default_memory()
        memory.update(data)
        if not memory.get("current_speaker") and memory.get("user_name"):
            memory["current_speaker"] = memory["user_name"]
        return memory
    except FileNotFoundError:
        return _default_memory()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        logging.warning("Could not load memory from %s: %s", path, exc)
        return _default_memory()


def save_memory(memory: dict[str, Any], path: Path = MEMORY_FILE) -> None:
    """Persist memory atomically to avoid leaving a truncated JSON file."""
    temporary_path: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _MEMORY_LOCK:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as memory_file:
                temporary_path = memory_file.name
                json.dump(memory, memory_file, indent=2, ensure_ascii=False)
                memory_file.flush()
                os.fsync(memory_file.fileno())
            os.replace(temporary_path, path)
    except (OSError, TypeError, ValueError) as exc:
        logging.warning("Could not save memory to %s: %s", path, exc)
        if temporary_path:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass


def _safe_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False).replace("{", "(").replace("}", ")")


def build_memory_context(memory: dict[str, Any]) -> str:
    lines: list[str] = []
    if memory.get("user_name"):
        lines.append(f"User name: {memory['user_name']}")
    if memory.get("preferences"):
        lines.append(f"Known preferences: {_safe_json(memory['preferences'])}")
    if memory.get("relationships"):
        lines.append(f"Known relationships: {_safe_json(memory['relationships'])}")
    recent_topics = memory.get("past_topics", [])[-8:]
    if recent_topics:
        lines.append(f"Topics discussed recently: {', '.join(recent_topics)}")
    if memory.get("last_seen"):
        lines.append(f"Last conversation: {memory['last_seen']}")
    return "\n".join(lines)


def _parse_updates(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```")
        cleaned = cleaned.removesuffix("```").strip()
    updates = json.loads(cleaned)
    if not isinstance(updates, dict):
        raise ValueError("Memory update must be a JSON object")
    return updates


def update_memory_bg(
    memory: dict[str, Any],
    user_query: str,
    response: str,
    llm,
    path: Path = MEMORY_FILE,
) -> None:
    prompt = (
        "Extract NEW personal information, relationships, and topics from this conversation.\n"
        "Already known: " + _safe_json(memory) + "\n"
        "User said: " + user_query + "\nAssistant said: " + response + "\n\n"
        "Return ONLY a JSON object with keys: user_name (string), preferences (dict), "
        "relationships (dict), past_topics (list).\n"
        "Only identify a user's name when explicitly stated. Do not invent identity or relationship details.\n"
        "Add short conversation topics. If nothing is new, return exactly: {}"
    )
    try:
        updates = _parse_updates(llm.invoke(prompt).content)
        name = updates.get("user_name")
        if isinstance(name, str) and name.strip() and not memory.get("primary_user"):
            memory["primary_user"] = name.strip()
            memory["current_speaker"] = name.strip()
            memory["user_name"] = name.strip()

        for field in ("preferences", "relationships"):
            values = updates.get(field)
            if isinstance(values, dict):
                memory.setdefault(field, {}).update(values)

        topics = updates.get("past_topics")
        if isinstance(topics, list):
            existing = set(memory.get("past_topics", []))
            for topic in topics:
                if isinstance(topic, str) and topic.strip() and topic not in existing:
                    memory.setdefault("past_topics", []).append(topic.strip())
                    existing.add(topic.strip())

        memory["conversation_count"] = int(memory.get("conversation_count", 0)) + 1
        memory["last_seen"] = datetime.datetime.now().strftime("%B %d, %Y %H:%M")
        save_memory(memory, path)
    except Exception as exc:
        logging.debug("Memory extraction skipped: %s", exc)