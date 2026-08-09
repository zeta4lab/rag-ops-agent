from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Protocol

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag_ops_agent.agent import AgentResult


class AgentProtocol(Protocol):
    async def run(self, query: str) -> AgentResult: ...


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False


def _last_user_message(request: ChatCompletionRequest) -> str:
    for message in reversed(request.messages):
        if message.role == "user":
            return message.content
    raise HTTPException(status_code=400, detail="At least one user message is required")


def _response_payload(result: AgentResult, model: str) -> dict[str, object]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.answer},
                "finish_reason": "stop",
            }
        ],
        "sources": result.sources,
        "tool_events": [
            {"name": event.name, "arguments": event.arguments, "result": event.result}
            for event in result.tool_events
        ],
    }


async def _stream_payload(result: AgentResult, model: str) -> AsyncIterator[str]:
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    words = result.answer.split(" ")
    for index, word in enumerate(words):
        content = word if index == len(words) - 1 else f"{word} "
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


def create_app(agent: AgentProtocol, *, model_name: str = "rag-ops-agent") -> FastAPI:
    app = FastAPI(title="rag-ops-agent", version="0.1.0")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        request: ChatCompletionRequest,
    ) -> dict[str, object] | StreamingResponse:
        query = _last_user_message(request)
        result = await agent.run(query)
        model = request.model or model_name
        if request.stream:
            return StreamingResponse(
                _stream_payload(result, model), media_type="text/event-stream"
            )
        return _response_payload(result, model)

    return app
