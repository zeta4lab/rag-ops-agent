import pytest

from rag_ops_agent.retrieval import Document, HybridRetriever
from rag_ops_agent.tools import ToolNotFoundError, build_default_tools


@pytest.mark.asyncio
async def test_unknown_tool_is_rejected() -> None:
    registry = build_default_tools(HybridRetriever([]))

    with pytest.raises(ToolNotFoundError):
        await registry.execute("run_shell", {"command": "whoami"})


@pytest.mark.asyncio
async def test_search_tool_returns_public_document() -> None:
    retriever = HybridRetriever(
        [Document(id="runbook", title="Runbook", text="check service health endpoint")]
    )
    registry = build_default_tools(retriever)

    result = await registry.execute("search_knowledge", {"query": "service health"})

    assert result["results"][0]["id"] == "runbook"
