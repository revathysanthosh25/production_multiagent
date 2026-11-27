# Production Multi-Agent System

A production-style multi-agent system built with LangGraph, featuring supervised routing, guardrails, monitoring, and containerized deployment behind a FastAPI service.

## Architecture / Flow

```
START → Input Guardrail → Triager → (Coder | Writer) → Output Guardrail → END
```

- **Input Guardrail** — scans incoming requests for PII (email, phone, SSN patterns) and short-circuits straight to `END` if anything is detected, blocking the request before it reaches any agent.
- **Triager** — an LLM-based classifier node that reads the request and routes it to the right specialist via `add_conditional_edges` (real StateGraph branching, not an in-code if/else).
- **Coder** — a specialist agent for coding questions, with a system prompt tuned for clear, concise answers with code examples.
- **Writer** — a specialist agent for writing/editing/drafting tasks.
- **Output Guardrail** — a basic sanity check that catches empty or too-short responses before they're returned.

## Features

- Multi-agent supervisor pattern with LLM-based task routing
- Input guardrails (regex-based PII detection: email, phone, SSN)
- Output guardrails (empty/too-short response detection)
- Request/response monitoring: latency, routing decision, input/output length, and token usage logged on every call
- FastAPI service with `/chat` (POST) and `/health` (GET) endpoints
- Fully containerized with Docker

## Tech Stack

- LangGraph (`StateGraph`, conditional edges)
- LangChain + Groq (`openai/gpt-oss-20b` via Groq's OpenAI-compatible endpoint)
- FastAPI + Pydantic
- Python `logging` for monitoring
- Docker, `uv` for dependency management

## Setup

1. Clone the repo and install dependencies:
uv sync - 
2. Create a `.env` file with: 
GROQ_API_KEY=your_key_here
3. Run locally:
uv run uvicorn main:app --reload --port 8000


## Running with Docker
docker build -t production-multiagent .
docker run --env-file .env -p 8000:8000 production-multiagent

## API Usage

**Health check:**
curl http://localhost:8000/health

**Chat:**
curl -X POST http://localhost:8000/chat
-H "Content-Type: application/json"
-d '{"message": "Write a function to check if a number is prime"}'

Response includes the answer, which specialist handled it (`routed_to`), and the latency in seconds.

## Guardrails in Action

Sending a message containing PII (e.g. an email address) returns a blocked response instead of reaching the agents:

curl -X POST http://localhost:8000/chat
-H "Content-Type: application/json"
-d '{"message": "My email is test@example.com, help me write code"}'

→ `"Input blocked: possible email detected."`