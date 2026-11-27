import time
import logging
from fastapi import FastAPI
from pydantic import BaseModel
from agent import app_graph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("production_multiagent")

app = FastAPI(title="Production Multi-Agent", version="0.1.0")


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str
    routed_to: str
    latency_seconds: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    start = time.time()
    try:
        result = app_graph.invoke(
            {"messages": [("user", request.message)], "task_type": ""}
        )
        latency = time.time() - start
        answer_msg = result["messages"][-1]
        answer = answer_msg.content
        routed_to = result.get("task_type", "unknown")
        usage = getattr(answer_msg, "usage_metadata", None)

        logger.info(
            f"request_handled routed_to={routed_to} latency={latency:.2f}s "
            f"input_len={len(request.message)} output_len={len(answer)} tokens={usage}"
        )

        return ChatResponse(response=answer, routed_to=routed_to, latency_seconds=round(latency, 2))
    except Exception as e:
        latency = time.time() - start
        logger.error(f"request_failed error={str(e)} latency={latency:.2f}s")
        raise