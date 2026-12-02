from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_UNSAFE_USER_CHARS = ("/", "\\", "..", ":", "\x00")

_QUESTION_PATTERNS = (
    r"\b(?:là gì|tên gì|ở đâu|nghề gì|con gì|như thế nào|ra sao|phải không|đúng không)\b",
    r"\b(?:có|đã)\s+[^?!.]{1,40}\s+không\b",
    r"\bnhắc lại\b.*\?",
    r"^bạn có biết\b",
)

_NOISE_MARKERS = (
    "câu đùa",
    "nói đùa",
    "đùa với",
    "đùa thôi",
    "đi họp",
    "công tác",
    "ghé qua",
    "du lịch",
    "không sống ở",
    "không còn ở",
    "không còn làm",
    "không phải nơi ở",
    "tạm thời",
    "ví dụ cũ",
    "đừng lấy",
    "đừng nói",
    "thông tin cũ",
    "thay cho",
)

_LOCATION_RESIDENCY_CUES = (
    "ở ",
    "sống ở",
    "làm việc ở",
    "chuyển sang",
    "nơi ở",
)

_CONTRAST_NEGATION_RE = re.compile(
    r"\b(?:chứ không|không còn|thay vì|dù trước đó|nhưng đó chỉ)\b",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized text length."""

    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


def _safe_user_folder(user_id: str) -> str:
    """Validate and map a user_id to a unique, root-contained directory name."""

    if not isinstance(user_id, str):
        raise ValueError("user_id must be a string")
    normalized = normalize_text(user_id)
    if not normalized or any(token in normalized for token in _UNSAFE_USER_CHARS):
        raise ValueError(f"Unsafe or empty user_id: {user_id!r}")
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", normalized).strip("_") or "user"
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8]
    return f"{slug}-{digest}"


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        folder = _safe_user_folder(user_id)
        root_resolved = self.root_dir.resolve()
        candidate = (root_resolved / folder / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"Resolved path escapes root_dir for user_id={user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        path = self.path_for(user_id)
        if not path.exists() or not search_text:
            return False
        current = path.read_text(encoding="utf-8")
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        if updated == current:
            return False
        path.write_text(updated, encoding="utf-8")
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse structured key-value facts from `User.md`."""

        text = self.read_text(user_id)
        facts: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s*\*\*([a-z_]+)\*\*:\s*(.+?)\s*$", line)
            if match:
                facts[match.group(1)] = match.group(2)
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        """Merge new/corrected facts into `User.md` and persist as Markdown."""

        existing = self.read_facts(user_id)
        merged = {**existing}
        for key, value in updates.items():
            cleaned_val = normalize_text(value)
            if not cleaned_val:
                continue
            if key == "interests" and key in merged:
                merged[key] = _merge_comma_items(merged[key], cleaned_val)
            elif key == "response_style" and key in merged:
                merged[key] = _merge_style(merged[key], cleaned_val)
            else:
                merged[key] = cleaned_val

        lines = [f"# User Profile ({normalize_text(user_id)})", ""]
        for field_key in PROFILE_FIELDS:
            if field_key in merged:
                lines.append(f"- **{field_key}**: {merged[field_key]}")
        for extra_key, extra_val in merged.items():
            if extra_key not in PROFILE_FIELDS:
                lines.append(f"- **{extra_key}**: {extra_val}")
        lines.append("")
        return self.write_text(user_id, "\n".join(lines))


def _merge_comma_items(old: str, new: str) -> str:
    items: list[str] = []
    seen: set[str] = set()
    for part in [*old.split(","), *new.split(",")]:
        item = normalize_text(part)
        if item and item.casefold() not in seen:
            seen.add(item.casefold())
            items.append(item)
    return ", ".join(items)


def _merge_style(old: str, new: str) -> str:
    merged = _merge_comma_items(old, new)
    parts = [p.strip() for p in merged.split(",") if p.strip()]
    # Loại các mô tả chung chung nếu đã có mô tả cụ thể hơn (vd: "bullet ngắn" nằm trong "3 bullet ngắn").
    filtered = [
        p
        for p in parts
        if not any(
            other != p and other.casefold().endswith(p.casefold())
            for other in parts
        )
    ]
    return ", ".join(filtered)


def _is_question(sentence: str) -> bool:
    if sentence.rstrip().endswith("?"):
        return True
    lowered = sentence.casefold()
    return any(re.search(pattern, lowered) for pattern in _QUESTION_PATTERNS)


def _positive_portion(clause: str) -> str:
    """Keep the affirmative part of a clause before contrast/negation markers."""

    lowered = clause.casefold()
    if any(marker in lowered for marker in ("nếu sau này", "ví dụ cũ", "đừng lấy")):
        return ""
    if "nhưng thực ra" in lowered:
        clause = re.split(r"\bnhưng thực ra\b", clause, maxsplit=1, flags=re.IGNORECASE)[1]
    parts = _CONTRAST_NEGATION_RE.split(clause, maxsplit=1)
    return normalize_text(parts[0])


def _clause_is_noise(clause: str) -> bool:
    lowered = clause.casefold()
    return any(marker in lowered for marker in _NOISE_MARKERS)


def _clean_captured_value(value: str) -> str:
    cleaned = re.split(
        r"\b(?:chứ không|không còn|nhưng|để|vì|cho (?:một|nhóm|team|công ty|dự án|startup)|như cũ|khi có thể|nữa)\b",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return normalize_text(cleaned).strip(" .,:;\"'")


def _extract_location(clause: str) -> str | None:
    positive = _positive_portion(clause)
    if not positive or _clause_is_noise(positive):
        return None
    lowered = positive.casefold()
    if not any(cue in lowered for cue in _LOCATION_RESIDENCY_CUES):
        return None
    matches = find_known_locations(positive)
    if not matches:
        return None
    return matches[-1][0]


def _extract_profession(clause: str) -> str | None:
    positive = _positive_portion(clause)
    if not positive or _clause_is_noise(positive):
        return None
    patterns = (
        r"(?:nghề nghiệp hiện tại(?: của mình)?|nghề(?: của mình)?)\s*(?:vẫn\s+)?(?:là|:)\s+([^.;!\n]+)",
        r"(?:chuyển sang làm|chuyển sang)\s+([^.;!\n]+)",
        r"(?:mình đang làm|mình làm|đang làm nghề|làm nghề|hiện làm|(?<!compact )(?<!agent )đang làm)\s+([^.;!\n]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, positive, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = _clean_captured_value(match.group(1))
        if not candidate:
            continue
        candidate_cf = candidate.casefold()
        if candidate_cf.startswith(("việc ", "sạch ", "thêm ", "quen ", "bài ", "đúng ")):
            continue
        if any(w in candidate_cf for w in ("sống ở", "việc ở", "việc tại", "việc từ xa", "đúng việc")):
            continue
        return candidate
    return None


def _extract_name(clause: str) -> str | None:
    lowered = clause.casefold()
    if any(pet_cue in lowered for pet_cue in ("con ", "corgi", "chó ", "mèo ", "bé ")):
        if "mình tên" not in lowered and "tên mình" not in lowered:
            return None
    match = re.search(
        r"(?:mình tên(?: là)?|tên mình(?: là)?|(?:^|[:,\s])tên(?: là)?)\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
        clause,
    )
    if not match:
        return None
    candidate = _clean_captured_value(match.group(1))
    if candidate.casefold() in {"gì", "cũ", "mới"}:
        return None
    return candidate


def _extract_response_style(clause: str) -> str | None:
    lowered = clause.casefold()
    style_cues = (
        "trả lời",
        "style",
        "giải thích",
        "bullet",
        "ngắn gọn",
        "lan man",
        "ví dụ thực",
        "trade-off",
    )
    if not any(cue in lowered for cue in style_cues):
        return None
    if "nếu " in lowered and "nhắc lại" in lowered and "ngắn gọn" not in lowered:
        return None
    if "hãy trả lời" not in lowered and "muốn" not in lowered and "style" not in lowered and "thích cách giải thích" not in lowered and "ưu tiên" not in lowered:
        return None

    tags: list[str] = []
    bullet_match = re.search(r"\b(\d+)\s*bullet\b", lowered)
    if bullet_match:
        tags.append(f"{bullet_match.group(1)} bullet ngắn")
    elif "bullet" in lowered:
        tags.append("bullet ngắn")
    if "ngắn gọn" in lowered or "gọn" in lowered or "không thích câu trả lời quá lan man" in lowered or "đừng lan man" in lowered:
        tags.append("ngắn gọn")
    example_match = re.search(r"ví dụ\s+([a-zA-ZÀ-ỹ0-9_-]+(?:\s+[a-zA-ZÀ-ỹ0-9_-]+)?)", lowered)
    if example_match and example_match.group(1) not in {"cũ", "từ"}:
        tags.append(f"có ví dụ {example_match.group(1)}")
    elif "ví dụ" in lowered and "lấy ví dụ" not in lowered:
        tags.append("có ví dụ")
    if "trade-off" in lowered:
        tags.append("nhấn mạnh trade-off")
    if not tags:
        return None
    return ", ".join(dict.fromkeys(tags))


_NON_TOPIC_PREFIXES = (
    "cách ",
    "kiểu ",
    "câu trả lời",
    "các câu ",
    "trả lời",
    "tin ",
    "góc nhìn",
    "nêu ",
    "so sánh",
    "hơn là",
    "bạn ",
    "điều ",
    "uống ",
    "hay uống ",
    "vẫn uống ",
    "thường uống ",
    "ăn ",
    "hay ăn ",
)


def _extract_interests(clause: str) -> str | None:
    lowered = clause.casefold()
    if "tạm thời" in lowered or "không thích" in lowered or _clause_is_noise(clause):
        return None
    match = re.search(
        r"(?:\bquan tâm(?:\s+nhiều)?\s+(?:đến|tới)|\bhứng thú\s+với|\b(?:mình|tôi)\s+(?:rất\s+|còn\s+|vẫn\s+)?thích\b(?!\s+hơn\b))\s+([^.;!\n]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    raw_tail = _clean_captured_value(match.group(1))
    if not raw_tail or raw_tail.casefold().startswith(_NON_TOPIC_PREFIXES):
        return None

    parts = re.split(r"\s*(?:,|\bvà\b)\s*", raw_tail, flags=re.IGNORECASE)
    topics: list[str] = []
    seen: set[str] = set()
    for part in parts:
        item = normalize_text(part).strip(" .,:;\"'")
        item_cf = item.casefold()
        if not item or len(item) < 2:
            continue
        if item_cf.startswith(_NON_TOPIC_PREFIXES) or item_cf.endswith(("này", "đó", "hơn")):
            continue
        if any(marker in item_cf for marker in ("bullet", "ngắn gọn", "trình bày", "giải thích", "trade-off", "ví dụ", "định lượng")):
            continue
        if item_cf not in seen:
            seen.add(item_cf)
            topics.append(item)
    return ", ".join(topics) if topics else None


def _extract_drink(clause: str) -> str | None:
    match = re.search(
        r"(?:đồ uống|thức uống)\s*(?:yêu thích|ưa thích|ruột)?(?: của mình)?\s*(?:là|:)\s+([^.;!\n]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if match:
        candidate = _clean_captured_value(match.group(1))
        if candidate and not candidate.casefold().startswith("và "):
            return candidate
    habit_match = re.search(
        r"(?:mình\s+)?(?:vẫn|thích|hay|thường)\s+uống\s+([^.;!\n]+?)(?=\s+(?:như cũ|mỗi ngày|hàng ngày|buổi sáng|buổi tối)\b|[.;!\n]|$)",
        clause,
        flags=re.IGNORECASE,
    )
    if habit_match:
        candidate = _clean_captured_value(habit_match.group(1))
        if candidate and candidate.casefold() not in {"gì", "nước", "một ly", "nhiều"}:
            return candidate
    return None


def _extract_food(clause: str) -> str | None:
    match = re.search(
        r"(?:món ăn|món)\s*(?:yêu thích|ưa thích|ruột)(?: của mình)?(?:\s*(?:là|:))?\s+([^.;!\n]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if match:
        return _clean_captured_value(match.group(1))
    match_ruot = re.search(
        r"\băn\s+([^.;!\n]+?)\s+(?:và thấy đúng là |là )?món ruột\b",
        clause,
        flags=re.IGNORECASE,
    )
    if match_ruot:
        return _clean_captured_value(match_ruot.group(1))
    return None


def _extract_pet(clause: str) -> str | None:
    match = re.search(
        r"nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?([^.;!\n]+)",
        clause,
        flags=re.IGNORECASE,
    )
    if match:
        return _clean_captured_value(match.group(1))
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts, ignoring questions and noise."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        clauses = [normalize_text(part) for part in re.split(r"[,;]+", sentence) if part.strip()]
        # Cũng kiểm tra toàn câu cho các mẫu có dấu phẩy bên trong (ví dụ style / contrast)
        candidates = [*clauses, sentence] if len(clauses) > 1 else clauses
        for clause in clauses:
            if name := _extract_name(clause):
                updates["name"] = name
            if location := _extract_location(clause):
                updates["location"] = location
            if profession := _extract_profession(clause):
                updates["profession"] = profession
            if drink := _extract_drink(clause):
                updates["favorite_drink"] = drink
            if food := _extract_food(clause):
                updates["favorite_food"] = food
            if pet := _extract_pet(clause):
                updates["pet"] = pet
        for segment in candidates:
            if style := _extract_response_style(segment):
                updates["response_style"] = (
                    _merge_style(updates["response_style"], style)
                    if "response_style" in updates
                    else style
                )
            if interests := _extract_interests(segment):
                updates["interests"] = (
                    _merge_comma_items(updates["interests"], interests)
                    if "interests" in updates
                    else interests
                )
    return updates


def _clip_excerpt(text: str, limit: int = 110) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages preserving stable facts."""

    if not messages or max_items <= 0:
        return ""

    fact_lines: list[str] = []
    fact_keys: dict[str, str] = {}
    excerpts: list[str] = []
    seen_excerpts: set[str] = set()

    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        if role == "user":
            extracted = extract_profile_updates(content)
            for k, v in extracted.items():
                fact_keys[k] = v
        excerpt = f"{role}: {_clip_excerpt(content)}"
        excerpt_key = excerpt.casefold()
        if excerpt_key not in seen_excerpts:
            seen_excerpts.add(excerpt_key)
            excerpts.append(excerpt)

    for k, v in fact_keys.items():
        fact_lines.append(f"[fact] {k}: {v}")

    remaining_slots = max(1, max_items - len(fact_lines))
    selected_excerpts = excerpts[-remaining_slots:] if excerpts else []
    combined = [*fact_lines, *selected_excerpts][: max(max_items, len(fact_lines))]
    return "\n".join(f"- {item}" for item in combined)


def _merge_summaries(previous_summary: str, new_chunk_summary: str, max_items: int = 6) -> str:
    """Carry forward existing stable facts/summary lines while keeping summary compact."""

    if not previous_summary:
        return new_chunk_summary
    if not new_chunk_summary:
        return previous_summary

    fact_map: dict[str, str] = {}
    other_lines: list[str] = []
    seen_other: set[str] = set()

    for block in (previous_summary, new_chunk_summary):
        for raw_line in block.splitlines():
            line = normalize_text(raw_line).lstrip("- ").strip()
            if not line:
                continue
            fact_match = re.match(r"^\[fact\]\s*([a-z_]+):\s*(.+)$", line)
            if fact_match:
                fact_map[fact_match.group(1)] = fact_match.group(2)
            elif line.casefold() not in seen_other:
                seen_other.add(line.casefold())
                other_lines.append(line)

    merged_facts = [f"[fact] {k}: {v}" for k, v in fact_map.items()]
    remaining = max(1, max_items - len(merged_facts))
    # Giữ ít nhất 1 ý neo sớm nếu có, cộng các ý mới nhất để tổng độ dài luôn gọn.
    if len(other_lines) > remaining:
        kept_others = [other_lines[0], *other_lines[-(remaining - 1) :]] if remaining > 1 else [other_lines[-1]]
    else:
        kept_others = other_lines
    return "\n".join(f"- {item}" for item in [*merged_facts, *kept_others])


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary_text = str(entry["summary"])
        total_tokens = estimate_tokens(summary_text) + sum(
            estimate_tokens(m["content"]) for m in messages
        )
        keep = max(0, self.keep_messages)
        if total_tokens > self.threshold_tokens and len(messages) > keep:
            if keep == 0:
                older = list(messages)
                recent: list[dict[str, str]] = []
            else:
                older = messages[:-keep]
                recent = messages[-keep:]
            if older:
                chunk_summary = summarize_messages(older)
                entry["summary"] = _merge_summaries(summary_text, chunk_summary)
                entry["messages"] = recent
                entry["compactions"] = int(entry["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        entry = self.state[thread_id]
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])


def looks_like_question(message: str) -> bool:
    """Detect whether an incoming message is a recall or verification question."""

    cleaned = normalize_text(message)
    if "?" in cleaned:
        return True
    lowered = cleaned.casefold()
    cues = (
        "tên gì",
        "là ai",
        "ở đâu",
        "nơi mình",
        "nghề gì",
        "làm gì",
        "là gì",
        "con gì",
        "như thế nào",
        "nhắc lại",
        "nhắc ngắn gọn",
        "tóm tắt",
        "mối quan tâm",
    )
    return any(cue in lowered for cue in cues)


def answer_from_facts(question: str, facts: dict[str, str], fallback: str) -> str:
    """Format a deterministic Vietnamese recall answer from extracted facts."""

    q = normalize_text(question).casefold()
    matched: list[str] = []

    if ("có sống ở" in q or "còn ở" in q) and "location" in facts:
        asked_locs = find_known_locations(question)
        current_loc = facts["location"]
        if asked_locs:
            asked_name = asked_locs[0][0]
            if asked_name.casefold() == current_loc.casefold():
                matched.append(f"Đúng, hiện tại bạn đang ở {current_loc}")
            else:
                matched.append(f"Không, hiện tại bạn đang ở {current_loc}")

    if ("tên" in q or "là ai" in q) and "name" in facts:
        matched.append(f"Tên bạn là {facts['name']}")
    if (
        any(cue in q for cue in ("ở đâu", "nơi ở", "sống ở", "đang sống", "nơi mình"))
        and "location" in facts
        and not any("đang ở" in part for part in matched)
    ):
        matched.append(f"Bạn đang ở {facts['location']}")
    if ("nghề" in q or "làm gì" in q or "công việc" in q) and "profession" in facts:
        matched.append(f"Nghề nghiệp hiện tại là {facts['profession']}")
    if ("style" in q or "kiểu trả lời" in q) and "response_style" in facts:
        matched.append(f"Style bạn thích là {facts['response_style']}")
    if ("thích" in q or "quan tâm" in q) and "interests" in facts and "style" not in q and "đồ uống" not in q and "món ăn" not in q:
        matched.append(f"Bạn quan tâm đến {facts['interests']}")
    elif "mối quan tâm" in q and "interests" in facts:
        matched.append(f"Bạn quan tâm đến {facts['interests']}")
    if "đồ uống" in q and "favorite_drink" in facts:
        matched.append(f"Đồ uống yêu thích là {facts['favorite_drink']}")
    if "món ăn" in q and "favorite_food" in facts:
        matched.append(f"Món ăn yêu thích là {facts['favorite_food']}")
    if ("nuôi" in q or "con gì" in q or "thú cưng" in q) and "pet" in facts:
        matched.append(f"Bạn nuôi {facts['pet']}")

    if matched:
        return ". ".join(matched) + "."
    return fallback
