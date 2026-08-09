from rag_ops_agent.retrieval import Document, HybridRetriever


def test_hybrid_search_prioritizes_relevant_document() -> None:
    retriever = HybridRetriever(
        [
            Document(id="database", title="Database", text="database replication lag"),
            Document(id="web", title="Web", text="frontend asset cache policy"),
        ]
    )

    hits = retriever.search("database replication", limit=1)

    assert hits[0].document.id == "database"


def test_empty_query_returns_no_hits() -> None:
    retriever = HybridRetriever([Document(id="one", title="One", text="content")])

    assert retriever.search("  ") == []
