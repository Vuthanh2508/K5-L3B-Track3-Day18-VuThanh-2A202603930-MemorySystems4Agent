from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    looks_like_question,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: short-term recent messages + persistent User.md + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, list[str]] = {}
        self.langchain_agent = None

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        """Isolate compact-memory threads per user even if raw thread_id collides."""

        scoped = f"{user_id}\x00{thread_id}"
        scopes = self._thread_scopes.setdefault(thread_id, [])
        if scoped not in scopes:
            scopes.append(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id, [])
        return sum(self.compact_memory.compaction_count(scoped) for scoped in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        scoped_thread = self._scoped_thread_id(user_id, thread_id)

        # 1-2. Trích fact ổn định và ghi/cập nhật vào User.md.
        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        # 3. Đưa tin nhắn hiện tại của user vào compact memory (nén nếu vượt ngưỡng).
        self.compact_memory.append(scoped_thread, "user", message)

        # 4. Đo prompt context thực sự dùng cho lượt này (User.md + summary + recent).
        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        # 5. Sinh câu trả lời xác định dựa trên bộ nhớ bền vững + ngữ cảnh thread.
        response_text = self._offline_response(user_id, thread_id, message)

        # 6. Lưu phản hồi assistant vào compact memory và cộng token hội thoại.
        self.compact_memory.append(scoped_thread, "assistant", response_text)
        turn_agent_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_agent_tokens

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        scoped_thread = self._scoped_thread_id(user_id, thread_id)
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped_thread)
        summary_text = str(ctx["summary"])
        recent_messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]
        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary_text)
            + sum(estimate_tokens(m["content"]) for m in recent_messages)
        )

    def _collect_user_facts(self, user_id: str, thread_id: str) -> dict[str, str]:
        scoped_thread = self._scoped_thread_id(user_id, thread_id)
        facts: dict[str, str] = {}

        # Ưu tiên bổ sung từ summary/recent trước, sau đó ghi đè bằng User.md (nguồn bền vững chuẩn).
        ctx = self.compact_memory.context(scoped_thread)
        summary_text = str(ctx["summary"])
        for line in summary_text.splitlines():
            match = re.match(r"^\s*-\s*\[fact\]\s*([a-z_]+):\s*(.+?)\s*$", line)
            if match:
                facts[match.group(1)] = match.group(2)

        recent_messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]
        for msg in recent_messages[:-1]:
            if msg.get("role") == "user":
                facts.update(extract_profile_updates(msg.get("content", "")))

        profile_text = self.profile_store.read_text(user_id)
        structured = self.profile_store.read_facts(user_id)
        if structured:
            facts.update(structured)
        elif profile_text:
            facts.update(extract_profile_updates(profile_text))
        return facts

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self._collect_user_facts(user_id, thread_id)
        if looks_like_question(message):
            return answer_from_facts(
                message,
                facts,
                fallback="Mình chưa có thông tin đó trong hồ sơ hoặc ngữ cảnh hiện tại.",
            )
        if facts:
            return "Đã cập nhật hồ sơ và ghi nhận ngữ cảnh."
        return "Đã ghi nhận thông tin trong phiên hiện tại."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""

        raise NotImplementedError
