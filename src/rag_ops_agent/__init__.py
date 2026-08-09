"""Public, vendor-neutral RAG operations agent starter."""

from rag_ops_agent.agent import AgentResult, OpsAgent
from rag_ops_agent.retrieval import Document, HybridRetriever, SearchHit

__all__ = ["AgentResult", "Document", "HybridRetriever", "OpsAgent", "SearchHit"]
__version__ = "0.1.0"
