"""Load and parse the medical consultation dataset from the Excel file.

The raw dataset (原始数据.xlsx) contains 2233 consultation sessions from
深圳市龙岗区人民医院. Each row is one session with a multi-turn dialogue
between a patient and the GPT-based triage assistant.

Content format per row:
    患者:(性别,年龄)主诉;\ngpt:追问或推荐;\n患者:(性别,年龄)回答;\ngpt:...

Columns used:
    session_time       - timestamp
    content            - raw multi-turn dialogue text
    userId             - WeChat-style user identifier
    his_dep_name       - department the patient actually visited (ground truth)
    recommend_depart   - departments recommended by the system (+ click feedback)
    mqzd               - final diagnosis recorded in HIS
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass
class Turn:
    role: str    # "user" | "assistant"
    content: str


@dataclass
class Session:
    session_id: str
    user_id: str
    session_time: str
    turns: list[Turn]
    actual_department: str
    recommended_department: str
    diagnosis: str

    @property
    def num_turns(self) -> int:
        return len(self.turns)

    @property
    def patient_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == "user"]

    @property
    def assistant_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == "assistant"]

    def prefix_turns(self, up_to_turn: int) -> list[Turn]:
        """Return the first `up_to_turn` turns (used to build incremental prompts)."""
        return self.turns[:up_to_turn]


# ── Parsing helpers ──────────────────────────────────────────────────────────

# Pattern: 患者:(男,24)实际消息内容
_PATIENT_PREFIX = re.compile(r"^患者:\([^)]*\)")
# Pattern: （是否点赞）：默认 at the end of gpt turns
_LIKE_SUFFIX = re.compile(r"（是否点赞）：.*$")
# Pattern: ### 推荐科室 section that ends the final assistant turn
_RECOMMENDATION_HEADER = re.compile(r"###\s*推荐科室")


def _clean_patient_msg(raw: str) -> str:
    """Strip the gender/age prefix from a patient turn."""
    msg = _PATIENT_PREFIX.sub("", raw).strip()
    return msg.rstrip(";").strip()


def _clean_assistant_msg(raw: str) -> str:
    """Strip the 点赞 suffix from an assistant turn."""
    msg = raw[len("gpt:"):].strip() if raw.startswith("gpt:") else raw
    msg = _LIKE_SUFFIX.sub("", msg).strip()
    return msg.rstrip(";").strip()


def _parse_turns(content: str) -> list[Turn]:
    """Parse the raw content field into an ordered list of dialogue turns.

    The last assistant turn (department recommendation) is kept as-is so that
    the full conversation is preserved. Callers that only want the diagnostic
    dialogue can drop the last assistant turn.
    """
    turns: list[Turn] = []
    for part in content.split("\n"):
        part = part.strip()
        if not part:
            continue

        if part.startswith("患者:"):
            msg = _clean_patient_msg(part)
            if msg:
                turns.append(Turn(role="user", content=msg))

        elif part.startswith("gpt:"):
            msg = _clean_assistant_msg(part)
            if msg:
                turns.append(Turn(role="assistant", content=msg))

    return turns


# ── Public API ───────────────────────────────────────────────────────────────

def load_sessions(
    excel_path: str | Path,
    max_sessions: Optional[int] = None,
    min_turns: int = 1,
) -> list[Session]:
    """Load all sessions from the raw Excel file.

    Args:
        excel_path: Path to 原始数据.xlsx.
        max_sessions: If given, stop after loading this many valid sessions.
        min_turns: Skip sessions with fewer turns than this threshold.

    Returns:
        List of :class:`Session` objects, sorted by session_time ascending.
    """
    df = pd.read_excel(excel_path, engine="openpyxl")
    df = df.sort_values("session_time").reset_index(drop=True)

    sessions: list[Session] = []
    for idx, row in df.iterrows():
        if max_sessions is not None and len(sessions) >= max_sessions:
            break

        content = str(row.get("content", "")).strip()
        if not content or content == "nan":
            continue

        turns = _parse_turns(content)
        if len(turns) < min_turns:
            continue

        sessions.append(
            Session(
                session_id=f"session_{idx:05d}",
                user_id=str(row.get("userId", f"user_{idx}")),
                session_time=str(row.get("session_time", "")),
                turns=turns,
                actual_department=str(row.get("his_dep_name", "")).strip(),
                recommended_department=str(row.get("recommend_depart", "")).strip(),
                diagnosis=str(row.get("mqzd", "")).strip(),
            )
        )

    return sessions


def load_multiturn_sessions(
    excel_path: str | Path,
    min_patient_turns: int = 2,
    max_sessions: Optional[int] = None,
) -> list[Session]:
    """Convenience wrapper: only return sessions with >= 2 patient messages.

    These are the sessions best suited for multi-turn prefix caching experiments
    because each successive user turn shares a growing common prefix.
    """
    sessions = load_sessions(excel_path, min_turns=min_patient_turns * 2 - 1)
    patient_multi = [
        s for s in sessions if len(s.patient_turns) >= min_patient_turns
    ]
    if max_sessions:
        patient_multi = patient_multi[:max_sessions]
    return patient_multi


def session_stats(sessions: list[Session]) -> dict:
    """Return summary statistics for a list of sessions."""
    turns_counts = [s.num_turns for s in sessions]
    dept_counts: dict[str, int] = {}
    for s in sessions:
        d = s.actual_department
        dept_counts[d] = dept_counts.get(d, 0) + 1
    top_depts = sorted(dept_counts.items(), key=lambda x: -x[1])[:10]

    total_chars = sum(sum(len(t.content) for t in s.turns) for s in sessions)
    avg_chars = total_chars / max(len(sessions), 1)

    return {
        "total_sessions": len(sessions),
        "unique_users": len({s.user_id for s in sessions}),
        "avg_turns": sum(turns_counts) / max(len(turns_counts), 1),
        "max_turns": max(turns_counts, default=0),
        "avg_content_chars": round(avg_chars, 1),
        "top_departments": dict(top_depts),
    }
