"""Convert raw sessions into LLM-ready prompts and analyse prefix-sharing patterns.

Key design choice: every conversation shares the same system prompt (the hospital's
triage assistant role). This creates a universal shared prefix across all requests,
which is the primary caching target for Experiment 1.

For multi-turn sessions the prompt for turn k contains all previous k-1 turns,
creating a monotonically growing shared prefix within the session — the primary
caching target for Experiment 2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .loader import Session, Turn

# ── System prompt ────────────────────────────────────────────────────────────
# This prompt is shared across ALL requests. Its KV cache, once computed,
# benefits every subsequent request — regardless of patient or symptom.

SYSTEM_PROMPT = (
    "你是深圳市龙岗区人民医院的智能导诊助手。"
    "你的职责是：\n"
    "1. 根据患者描述的症状，通过简短的追问收集必要的诊断信息；\n"
    "2. 综合信息后，推荐最合适的就诊科室并说明推荐理由；\n"
    "3. 若症状提示紧急情况（如胸痛、呼吸困难、意识障碍），优先建议急诊。\n\n"
    "注意事项：\n"
    "- 不要给出确定性诊断，只负责导诊；\n"
    "- 使用规范的中文，语言简洁、专业、温和；\n"
    "- 每次追问只提一个最关键的问题，避免信息过载。"
)

# Qwen2.5 chat template tokens
_IM_START = "<|im_start|>"
_IM_END = "<|im_end|>"


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class SessionPrompt:
    """All prompt variants derived from one :class:`Session`.

    Attributes:
        session_id: Matches the source Session.
        single_turn_prompt: System prompt + first patient message only.
            Used in Exp1 (system-prompt prefix caching).
        incremental_prompts: One prompt per patient turn, each containing
            all prior conversation history. Used in Exp2 (multi-turn).
        max_history_prompt: Full conversation as a single prompt (last
            patient turn with all history). Used for throughput benchmarks.
    """
    session_id: str
    single_turn_prompt: str
    incremental_prompts: list[str]   # len == number of patient turns
    max_history_prompt: str
    session: Session = field(repr=False)


# ── Prompt formatting (Qwen2.5 chat template) ────────────────────────────────

def _fmt_system(content: str) -> str:
    return f"{_IM_START}system\n{content}{_IM_END}\n"


def _fmt_user(content: str) -> str:
    return f"{_IM_START}user\n{content}{_IM_END}\n"


def _fmt_assistant(content: str) -> str:
    return f"{_IM_START}assistant\n{content}{_IM_END}\n"


def _fmt_assistant_prefix() -> str:
    """Open the assistant turn (model will complete from here)."""
    return f"{_IM_START}assistant\n"


def build_prompt(turns: list[Turn], system: str = SYSTEM_PROMPT) -> str:
    """Format a turn list into a Qwen2.5-style chat prompt.

    The returned string ends with the open assistant prefix so that vLLM
    generates the next assistant response.
    """
    parts = [_fmt_system(system)]
    for turn in turns:
        if turn.role == "user":
            parts.append(_fmt_user(turn.content))
        elif turn.role == "assistant":
            parts.append(_fmt_assistant(turn.content))
    parts.append(_fmt_assistant_prefix())
    return "".join(parts)


def build_session_prompts(
    sessions: list[Session],
    system: str = SYSTEM_PROMPT,
) -> list[SessionPrompt]:
    """Build all prompt variants for a list of sessions."""
    result: list[SessionPrompt] = []

    for session in sessions:
        # 1. Single-turn: system + first patient message only
        first_user = next(
            (t for t in session.turns if t.role == "user"), None
        )
        if first_user is None:
            continue
        single_turn = build_prompt([first_user], system)

        # 2. Incremental: one prompt per patient message, growing prefix
        incremental: list[str] = []
        history: list[Turn] = []
        for turn in session.turns:
            if turn.role == "user":
                # Prompt ends just before the model's response
                incremental.append(build_prompt(history + [turn], system))
                history.append(turn)
            elif turn.role == "assistant":
                history.append(turn)

        if not incremental:
            continue

        # 3. Full history: last incremental prompt == most context
        max_history = incremental[-1]

        result.append(
            SessionPrompt(
                session_id=session.session_id,
                single_turn_prompt=single_turn,
                incremental_prompts=incremental,
                max_history_prompt=max_history,
                session=session,
            )
        )

    return result


# ── Prefix analysis utilities ─────────────────────────────────────────────────

def system_prompt_token_estimate(chars_per_token: float = 1.5) -> int:
    """Rough token count of the system prompt (Chinese ≈ 1.5 chars/token)."""
    return int(len(SYSTEM_PROMPT) / chars_per_token)


def analyse_prefix_sharing(session_prompts: list[SessionPrompt]) -> dict:
    """Estimate the cache hit potential in the dataset.

    The system prompt is the universal shared prefix across all sessions.
    Within a multi-turn session, each turn extends the shared prefix.
    """
    if not session_prompts:
        return {}

    sys_tokens = system_prompt_token_estimate()
    total_prompts = sum(len(sp.incremental_prompts) for sp in session_prompts)

    # Estimate average prompt length in tokens (rough)
    avg_prompt_chars = sum(
        len(p)
        for sp in session_prompts
        for p in sp.incremental_prompts
    ) / max(total_prompts, 1)
    avg_prompt_tokens = int(avg_prompt_chars / 1.5)

    # System prompt hit rate = sys_tokens / avg_prompt_tokens
    sys_hit_rate = min(sys_tokens / max(avg_prompt_tokens, 1), 1.0)

    # Multi-turn prefix hit: sessions with >= 2 turns benefit from within-session caching
    multi_turn = [sp for sp in session_prompts if len(sp.incremental_prompts) >= 2]
    multi_turn_rate = len(multi_turn) / max(len(session_prompts), 1)

    return {
        "total_sessions": len(session_prompts),
        "total_requests": total_prompts,
        "system_prompt_tokens_estimate": sys_tokens,
        "avg_prompt_tokens_estimate": avg_prompt_tokens,
        "system_prompt_cache_hit_rate_upper_bound": round(sys_hit_rate, 3),
        "multi_turn_sessions": len(multi_turn),
        "multi_turn_session_fraction": round(multi_turn_rate, 3),
        "note": (
            "System prompt caching alone can eliminate ~"
            f"{round(sys_hit_rate * 100)}% of prefill tokens for all requests. "
            "Multi-turn sessions additionally benefit from growing within-session prefix."
        ),
    }
