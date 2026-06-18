# Interview Strategy Summary

## Core Message (反复传达)
"Background started from LLM applications, but recent work has moved toward LLM systems — distributed training, vLLM serving, long-context inference, KV cache scheduling, and production deployment. Built and validated a complete prefix-aware serving middleware with real GPU experiments."

## Emphasize
- MemServe project (最对口)
- KV cache scheduling + long-context inference
- Real A800 experiments with hospital dataset (not just simulation)
- Full serving stack: FastAPI + vLLM + prefix router + session manager + admission control
- End-to-end API integration (Exp4: remote client/server architecture)
- vLLM deployment experience
- DeepSpeed distributed training
- Production-facing LLM system (SRIBD)
- Research-driven engineering mindset
- Willingness to deepen systems + C++ skills

## Avoid
- Over-claiming OS/systems expertise
- Over-claiming C++ proficiency
- Over-claiming vLLM kernel-level modification (integration is API-level)
- Framing as medical NLP researcher
- Over-emphasizing healthcare AI
- Saying "simulator-based only" — now have real GPU experiments

## How to Handle Weaknesses
- Acknowledge non-traditional systems PhD path honestly
- Redirect to concrete LLM systems experience (real GPU experiments, not just simulation)
- Frame the role as a natural next step into AI infrastructure
