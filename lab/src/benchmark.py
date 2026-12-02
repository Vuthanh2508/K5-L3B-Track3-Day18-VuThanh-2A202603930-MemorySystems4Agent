from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm_cf(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected substrings appear."""

    if not expected:
        return 0.0
    norm_answer = _norm_cf(answer)
    hits = sum(1 for item in expected if _norm_cf(item) in norm_answer)
    if hits == 0:
        return 0.0
    if hits == len(expected):
        return 1.0
    return 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight offline quality heuristic in [0.0, 5.0].

    Formula:
    - Empty/whitespace answer -> 0.0
    - Non-empty (+0.5) + concise length in [3, 400] chars (+0.5) -> up to 1.0
    - Expected fact coverage: 4.0 * (hits / len(expected)) if expected else 2.0
    """

    stripped = (answer or "").strip()
    if not stripped:
        return 0.0
    score = 0.5
    if 3 <= len(stripped) <= 400:
        score += 0.5
    if expected:
        norm_answer = _norm_cf(stripped)
        hits = sum(1 for item in expected if _norm_cf(item) in norm_answer)
        score += 4.0 * (hits / len(expected))
    else:
        score += 2.0
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(
    agent_name: str,
    agent: Any,
    conversations: list[dict[str, Any]],
    config: LabConfig,
) -> BenchmarkRow:
    """Evaluate one agent over conversations using fresh threads for every recall question."""

    del config
    seen_users = sorted({str(conv["user_id"]) for conv in conversations})
    initial_memory_bytes = sum(agent.memory_file_size(uid) for uid in seen_users)

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{conv_id}-train-{conv_idx}"
        if conv.get("turns"):
            used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, rq in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{conv_idx}-{q_idx}"
            used_threads.append(recall_thread)
            question = str(rq["question"])
            expected = [str(item) for item in rq.get("expected_contains", [])]
            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", ""))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in used_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in used_threads)
    compactions = sum(agent.compaction_count(tid) for tid in used_threads)
    final_memory_bytes = sum(agent.memory_file_size(uid) for uid in seen_users)
    memory_growth_bytes = final_memory_bytes - initial_memory_bytes

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored Markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def _run_suite(suite_title: str, conversations: list[dict[str, Any]], base_config: LabConfig) -> str:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        baseline_cfg = replace(base_config, state_dir=tmp_root / "baseline")
        advanced_cfg = replace(base_config, state_dir=tmp_root / "advanced")
        baseline_cfg.state_dir.mkdir(parents=True, exist_ok=True)
        advanced_cfg.state_dir.mkdir(parents=True, exist_ok=True)

        baseline = BaselineAgent(baseline_cfg, force_offline=True)
        advanced = AdvancedAgent(advanced_cfg, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, baseline_cfg),
            run_agent_benchmark("Advanced", advanced, conversations, advanced_cfg),
        ]
        return f"## {suite_title}\n\n{format_rows(rows)}"


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    total_std_turns = sum(len(c.get("turns", [])) for c in standard)
    total_std_recalls = sum(len(c.get("recall_questions", [])) for c in standard)
    total_stress_turns = sum(len(c.get("turns", [])) for c in stress)
    total_stress_recalls = sum(len(c.get("recall_questions", [])) for c in stress)

    print(
        _run_suite(
            f"Standard ({len(standard)} conversations, {total_std_turns} turns, {total_std_recalls} recall questions)",
            standard,
            config,
        )
    )
    print()
    print(
        _run_suite(
            f"Long-Context Stress ({len(stress)} conversation, {total_stress_turns} turns, {total_stress_recalls} recall questions)",
            stress,
            config,
        )
    )


if __name__ == "__main__":
    main()
