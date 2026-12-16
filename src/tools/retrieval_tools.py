from typing import Optional
from langchain_core.tools import tool
from src.retrieval.hybrid_store import HybridRetriever

# Module-level singleton: disk se ChromaDB ek hi baar load hoga
_retriever: Optional[HybridRetriever] = None


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(rebuild_index=False)
    return _retriever


@tool
def search_catalog_and_policies(query: str,doc_type: Optional[str] = None,) -> str:
    """Search the wholesale product catalog and company policies using hybrid semantic + keyword search.

    Args:
        query: Search query describing product attributes, SKU IDs, fabrics, or policy topics (e.g., MOQ, GST, returns).
        doc_type: Optional filter. Use 'catalog' when searching for products/SKUs, 'policy' when searching for business rules/GST/MOQ/shipping, or None to search both.
    """
    if doc_type not in (None, "catalog", "policy"):
        doc_type = None

    retriever = _get_retriever()
    docs = retriever.search(query=query, doc_type=doc_type, top_n=4)

    if not docs:
        return "No matching catalog items or policy documents found."

    formatted_chunks = []
    for doc in docs:
        doc_id = doc.metadata.get("doc_id", "UNKNOWN")
        dtype = doc.metadata.get("doc_type", "unknown")
        formatted_chunks.append(f"[{dtype.upper()} | {doc_id}]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted_chunks)


RETRIEVAL_TOOLS = [search_catalog_and_policies]