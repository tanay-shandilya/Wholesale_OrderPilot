import json
import re
from pathlib import Path
from typing import List, Dict, Any
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]
CATALOG_PATH = ROOT_DIR / "data" / "catalog.json"
POLICIES_PATH = ROOT_DIR / "data" / "policies.md"
CHROMA_DIR = ROOT_DIR / "data" / "chroma_db"


def _tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return re.findall(r"[a-z0-9\-]+", text.lower())


def build_documents() -> List[Document]:
    """Converts catalog SKUs and policy sections into unified LangChain Documents."""
    docs: List[Document] = []

    # 1. Catalog SKUs
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    for sku in catalog:
        content = (
            f"SKU: {sku['sku_id']} | Title: {sku['title']} | Category: {sku['category']} | "
            f"Fabric: {sku['fabric']} | Color: {sku['color']} | "
            f"Base Price: ₹{sku['base_price']} | 200+ Slab Price: ₹{sku['slab_price_200_plus']} | "
            f"MOQ: {sku['moq']} | Pack Size: {sku['pack_size']} | Stock: {sku['stock_qty']} | "
            f"Tags: {', '.join(sku['season_tags'])} | Description: {sku['description']}"
        )
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "doc_type": "catalog",
                    "doc_id": sku["sku_id"],
                    "sku_id": sku["sku_id"],
                    "category": sku["category"],
                    "base_price": sku["base_price"],
                    "slab_price": sku["slab_price_200_plus"],
                    "stock_qty": sku["stock_qty"],
                },
            )
        )

    # 2. Policy Sections (split by '## POL-')
    with open(POLICIES_PATH, "r", encoding="utf-8") as f:
        policy_text = f.read()

    sections = re.split(r"(?=^## POL-\d+:)", policy_text, flags=re.MULTILINE)
    for sec in sections:
        sec = sec.strip()
        if not sec.startswith("## POL-"):
            continue
        match = re.match(r"^## (POL-\d+):", sec)
        pol_id = match.group(1) if match else "POL-UNKNOWN"
        docs.append(
            Document(
                page_content=sec,
                metadata={
                    "doc_type": "policy",
                    "doc_id": pol_id,
                },
            )
        )

    return docs

def reciprocal_rank_fusion(dense_docs: List[Document],sparse_docs: List[Document],k: int = 60,top_n: int = 4,) -> List[Document]:
    fused: Dict[str, Dict[str, Any]] = {}

# 1. Dense list se scores add karo
    for rank, doc in enumerate(dense_docs, start=1):
        doc_id = doc.metadata["doc_id"]
        if doc_id not in fused:
            fused[doc_id] = {"doc": doc, "score": 0.0}
        fused[doc_id]["score"] += 1.0 / (k + rank)

    # 2. Sparse list se scores add karo (same logic)
    for rank, doc in enumerate(sparse_docs, start=1):
        doc_id = doc.metadata["doc_id"]
        if doc_id not in fused:
            fused[doc_id] = {"doc": doc, "score": 0.0}
        fused[doc_id]["score"] += 1.0 / (k + rank)

    sorted_items = sorted(fused.values(), key=lambda x: x["score"], reverse=True)
    return [item["doc"] for item in sorted_items[:top_n]]



class HybridRetriever:
    def __init__(self, rebuild_index: bool = False):
        self.docs = build_documents()
        self.doc_map = {d.metadata["doc_id"]: d for d in self.docs}

        # Sparse BM25 Index
        tokenized_corpus = [_tokenize(d.page_content) for d in self.docs]
        self.bm25 = BM25Okapi(tokenized_corpus)
    
        # Dense ChromaDB Index
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        if rebuild_index or not CHROMA_DIR.exists():
            self.vectorstore = Chroma.from_documents(
                documents=self.docs,
                embedding=embeddings,
                persist_directory=str(CHROMA_DIR),
                collection_name="wholesale_pilot",
            )
        else:
            self.vectorstore = Chroma(
                persist_directory=str(CHROMA_DIR),
                embedding_function=embeddings,
                collection_name="wholesale_pilot",
            )

    def search(self, query: str, doc_type: str = None, top_n: int = 4) -> List[Document]:
        # 1. Dense search (ChromaDB)
        search_kwargs = {"k": 6}
        if doc_type:
            search_kwargs["filter"] = {"doc_type": doc_type}
        dense_docs = self.vectorstore.similarity_search(query, **search_kwargs)

        # 2. Sparse search (BM25)
        query_tokens = _tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        sparse_docs = []
        for idx in ranked_indices:
            doc = self.docs[idx]
            if doc_type and doc.metadata["doc_type"] != doc_type:
                continue
            if scores[idx] > 0:
                sparse_docs.append(doc)
            if len(sparse_docs) >= 6:
                break

        # 3. Fuse via RRF
        return reciprocal_rank_fusion(dense_docs, sparse_docs, top_n=top_n)


if __name__ == "__main__":
    retriever = HybridRetriever(rebuild_index=True)
    # Test EVAL-10 (Semantic: 'halka aur breathable kapda') -> Should rank KRT-201 #1
    print("EVAL-10 Top Docs:", [d.metadata["doc_id"] for d in retriever.search("Garmi ke liye halka aur breathable kapda, 120 kurtis chahiye", doc_type="catalog")])
    # Test EVAL-11 (Keyword: 'khadi kurti') -> Should rank KRT-203 #1
    print("EVAL-11 Top Docs:", [d.metadata["doc_id"] for d in retriever.search("khadi kurti 36 pieces", doc_type="catalog")])
    # Test EVAL-17 (Policy: GST rules) -> Should rank POL-3 #1
    print("EVAL-17 Top Docs:", [d.metadata["doc_id"] for d in retriever.search("What GST applies to LEH-506 and KRT-202?", doc_type="policy")])