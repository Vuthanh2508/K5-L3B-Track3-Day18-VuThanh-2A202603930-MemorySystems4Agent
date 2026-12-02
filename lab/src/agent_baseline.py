from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    looks_like_question,
)
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _answer_within_thread(messages: list[dict[str, str]], question: str) -> str:
    """Answer strictly from prior messages inside the same thread."""

    facts: dict[str, str] = {}
    for msg in messages[:-1]:
        if msg.get("role") == "user":
            facts.update(extract_profile_updates(msg.get("content", "")))
    return answer_from_facts(
        question,
        facts,
        fallback="Mình chưa có thông tin này trong phiên trò chuyện hiện tại.",
    )


class BaselineAgent:
    """Agent A: within-session memory only, no persistent User.md, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        del user_id  # Baseline không lưu hay chia sẻ hồ sơ theo user_id qua các thread.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline xử lý lại toàn bộ lịch sử trong thread hiện tại (gồm cả lượt user vừa gửi).
        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += turn_prompt_tokens

        if looks_like_question(message):
            response_text = _answer_within_thread(session.messages, message)
        else:
            response_text = "Đã ghi nhận trong phiên hiện tại."

        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""

        raise NotImplementedError
