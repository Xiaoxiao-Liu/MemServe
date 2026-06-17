from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SimRequest:
    request_id: str
    tokens: tuple[int, ...]
    session_id: Optional[str] = None
    max_output_tokens: int = 256
    arrival_time_ms: float = 0.0


@dataclass
class WorkloadConfig:
    name: str
    num_requests: int
    arrival_rate_rps: float = 10.0
    seed: int = 42


def generate_long_doc_qa(
    num_documents: int = 10,
    doc_length_range: tuple[int, int] = (32000, 128000),
    questions_per_doc: int = 50,
    question_length: int = 100,
    output_tokens: int = 256,
    seed: int = 42,
) -> list[SimRequest]:
    """Scenario 1: Shared-document QA.

    Modeled after production observation: multiple users upload the same
    document (e.g. policy PDF, technical spec) and ask different questions.
    All questions for a document share the document tokens as a long prefix.
    Without prefix-aware routing, each question triggers full prefill.
    """
    rng = random.Random(seed)
    requests: list[SimRequest] = []
    req_idx = 0

    documents: list[tuple[int, ...]] = []
    for doc_id in range(num_documents):
        doc_len = rng.randint(*doc_length_range)
        doc_tokens = tuple(rng.randint(0, 99999) for _ in range(doc_len))
        documents.append(doc_tokens)

    for doc_id, doc_tokens in enumerate(documents):
        for q in range(questions_per_doc):
            q_tokens = tuple(rng.randint(0, 99999) for _ in range(question_length))
            full_tokens = doc_tokens + q_tokens

            requests.append(SimRequest(
                request_id=f"doc{doc_id}_q{q}",
                tokens=full_tokens,
                session_id=None,
                max_output_tokens=output_tokens,
                arrival_time_ms=req_idx * (1000.0 / 10),  # 10 rps
            ))
            req_idx += 1

    return requests


def generate_multi_turn_chat(
    num_sessions: int = 200,
    turns_range: tuple[int, int] = (5, 20),
    tokens_per_turn: int = 500,
    system_prompt_tokens: int = 1000,
    output_tokens: int = 200,
    seed: int = 42,
) -> list[SimRequest]:
    """Scenario 2: Multi-turn conversations with growing context.

    Modeled after production observation: users conduct multi-turn sessions
    where each request carries the full conversation history as prefix.
    Context grows by ~700 tokens/turn (user + assistant). Without session
    affinity, each turn recomputes the entire history from scratch.
    """
    rng = random.Random(seed)
    requests: list[SimRequest] = []
    req_idx = 0

    for session_id in range(num_sessions):
        num_turns = rng.randint(*turns_range)
        sys_prompt = tuple(rng.randint(0, 99999) for _ in range(system_prompt_tokens))
        conversation: tuple[int, ...] = sys_prompt

        for turn in range(num_turns):
            user_msg = tuple(rng.randint(0, 99999) for _ in range(tokens_per_turn))
            conversation = conversation + user_msg

            requests.append(SimRequest(
                request_id=f"s{session_id}_t{turn}",
                tokens=conversation,
                session_id=f"session_{session_id}",
                max_output_tokens=output_tokens,
                arrival_time_ms=req_idx * (1000.0 / 20),  # 20 rps
            ))
            req_idx += 1

            assistant_reply = tuple(rng.randint(0, 99999) for _ in range(output_tokens))
            conversation = conversation + assistant_reply

    return requests


def generate_multi_tenant_agent(
    num_agents: int = 50,
    num_shared_prefixes: int = 5,
    shared_prefix_tokens: int = 4000,
    per_agent_tokens: int = 2000,
    requests_per_agent: int = 20,
    output_tokens: int = 300,
    seed: int = 42,
) -> list[SimRequest]:
    """Scenario 3: Multi-tenant agent platform.

    Multiple agents share common system prompts and tool definitions
    (the shared prefix) but have per-agent customization. This creates
    partial prefix overlap across agents, stressing the eviction policy
    under high concurrency and memory pressure.
    """
    rng = random.Random(seed)
    requests: list[SimRequest] = []
    req_idx = 0

    shared_prefixes = []
    for _ in range(num_shared_prefixes):
        prefix = tuple(rng.randint(0, 99999) for _ in range(shared_prefix_tokens))
        shared_prefixes.append(prefix)

    for agent_id in range(num_agents):
        shared = shared_prefixes[agent_id % num_shared_prefixes]
        agent_specific = tuple(rng.randint(0, 99999) for _ in range(per_agent_tokens))
        agent_prefix = shared + agent_specific

        for req in range(requests_per_agent):
            user_query = tuple(rng.randint(0, 99999) for _ in range(200))
            full_tokens = agent_prefix + user_query

            requests.append(SimRequest(
                request_id=f"agent{agent_id}_r{req}",
                tokens=full_tokens,
                session_id=f"agent_{agent_id}",
                max_output_tokens=output_tokens,
                arrival_time_ms=req_idx * (1000.0 / 30),  # 30 rps
            ))
            req_idx += 1

    return requests
