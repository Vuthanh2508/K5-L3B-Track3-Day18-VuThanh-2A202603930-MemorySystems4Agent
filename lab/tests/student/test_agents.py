from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline LabConfig pointing state_dir into tmp_path."""

    root = Path(__file__).resolve().parents[3]
    base_cfg = load_config(root)
    return replace(
        base_cfg,
        state_dir=tmp_path,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify User.md supports create, read, single-occurrence edit, and user isolation."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    written = store.write_text("alice", "Quy Nhơn và Quy Nhơn")
    store.write_text("bob", "Cần Thơ")

    assert written == store.path_for("alice")
    assert store.read_text("alice") == "Quy Nhơn và Quy Nhơn"
    assert store.edit_text("alice", "Quy Nhơn", "Nha Trang") is True
    assert store.read_text("alice") == "Nha Trang và Quy Nhơn"
    assert store.edit_text("alice", "không tồn tại", "Huế") is False
    assert store.read_text("bob") == "Cần Thơ"
    assert store.file_size("alice") == len("Nha Trang và Quy Nhơn".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, preserve recent messages, and keep summary."""

    del tmp_path
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("thread-a", "user", "Mình tên là Minh Anh.")
    for idx in range(12):
        manager.append(
            "thread-a",
            "user",
            ("Ghi chú lịch sử dài để kiểm tra nén ngữ cảnh tự động. " * 10) + f"#{idx}",
        )

    ctx = manager.context("thread-a")
    assert manager.compaction_count("thread-a") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread-a")
    assert len(ctx["messages"]) == 2
    assert ctx["messages"][-1]["content"].endswith("#11")
    assert "minh anh" in _norm(str(ctx["summary"]))

    manager.append("thread-b", "user", "Tin nhắn độc lập")
    assert manager.compaction_count("thread-b") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across instances and handles correction/noise while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    turns = [
        "Mình tên là Minh Anh. Mình đang sống ở Cần Thơ. Mình làm data engineer.",
        "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Quy Nhơn.",
        "Hải Phòng chỉ là nơi đi họp, mình không sống ở đó.",
        "Mình có sống ở Cần Thơ không?",
    ]
    for turn in turns:
        baseline.reply("minhanh", "train", turn)
        advanced.reply("minhanh", "train", turn)

    question = "Hiện tại mình tên gì, đang ở đâu và làm nghề gì?"
    base_fresh = _norm(baseline.reply("minhanh", "fresh-base", question)["response"])
    assert "quy nhơn" not in base_fresh and "minh anh" not in base_fresh
    assert baseline.memory_file_size("minhanh") == 0

    restarted = AdvancedAgent(cfg, force_offline=True)
    adv_fresh = _norm(restarted.reply("minhanh", "fresh-adv", question)["response"])
    assert "minh anh" in adv_fresh
    assert "quy nhơn" in adv_fresh
    assert "data engineer" in adv_fresh
    assert "cần thơ" not in adv_fresh and "hải phòng" not in adv_fresh


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt tokens processed of Baseline vs Advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(30):
        text = ("Bối cảnh dự án dài về kiến trúc hệ thống và kiểm thử tự động. " * 8) + f"turn-{idx}"
        baseline.reply("reader", "long-thread", text)
        advanced.reply("reader", "long-thread", text)

    assert advanced.compaction_count("long-thread") > 0
    assert baseline.compaction_count("long-thread") == 0
    assert 0 < advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")
    assert advanced.token_usage("long-thread") > 0


def test_user_isolation_with_shared_thread_id(tmp_path: Path) -> None:
    """Extra check outside dataset: two users sharing the same thread_id stay isolated."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.reply("user_one", "shared", "Mình tên là Bảo Ngọc. Mình ở Đà Lạt.")
    agent.reply("user_two", "shared", "Mình tên là Quốc Huy. Mình ở Vũng Tàu.")

    ans_one = _norm(agent.reply("user_one", "new-check", "Mình tên gì và ở đâu?")["response"])
    ans_two = _norm(agent.reply("user_two", "new-check", "Mình tên gì và ở đâu?")["response"])
    assert "bảo ngọc" in ans_one and "đà lạt" in ans_one
    assert "quốc huy" not in ans_one and "vũng tàu" not in ans_one
    assert "quốc huy" in ans_two and "vũng tàu" in ans_two
    assert "bảo ngọc" not in ans_two and "đà lạt" not in ans_two


def test_general_extraction_with_unseen_values(tmp_path: Path) -> None:
    """Verify extraction generalizes to unseen topics, drinks, foods, pets, and bullet counts."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.reply("custom_u", "t1", "Mình tên là Hải Đăng. Mình ở Cần Thơ và làm data analyst.")
    agent.reply("custom_u", "t1", "Mình thích Rust, Kubernetes và hay uống trà sữa. Món ăn yêu thích là bún chả.")
    agent.reply("custom_u", "t1", "Mình nuôi một bé mèo Anh. Hãy trả lời ngắn gọn thành 2 bullet.")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = _norm(
        restarted.reply(
            "custom_u",
            "t2",
            "Nhắc lại tên, mối quan tâm, đồ uống yêu thích, món ăn yêu thích, thú cưng và style trả lời.",
        )["response"]
    )
    assert "hải đăng" in ans
    assert "rust" in ans and "kubernetes" in ans
    assert "trà sữa" in ans
    assert "bún chả" in ans
    assert "mèo anh" in ans
    assert "2 bullet" in ans
