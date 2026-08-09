import httpx
import pytest

from rag_ops_agent.agent import AgentResult
from rag_ops_agent.api import create_app


class StubAgent:
    async def run(self, query: str) -> AgentResult:
        return AgentResult(answer=f"answer: {query}", sources=["demo.md"])


@pytest.mark.asyncio
async def test_health() -> None:
    transport = httpx.ASGITransport(app=create_app(StubAgent()))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_chat_completion_shape() -> None:
    transport = httpx.ASGITransport(app=create_app(StubAgent()))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hello"}]},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["choices"][0]["message"]["content"] == "answer: hello"
    assert payload["sources"] == ["demo.md"]
