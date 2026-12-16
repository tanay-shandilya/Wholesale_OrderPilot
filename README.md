# 🧵 Wholesale OrderPilot — Agentic B2B Ordering Assistant

An evaluation-driven, production-oriented **B2B Wholesale Ordering AI Agent** for ethnic wear built with **LangGraph**, **Hybrid RAG (ChromaDB + BM25 via Reciprocal Rank Fusion)**, and **deterministic pricing & inventory tools**.

Designed to eliminate common LLM failure modes in commercial workflows—such as pricing/GST math hallucinations, keyword retrieval traps, MOQ/pack-size violations, and prompt injections.

---

## 🏗️ System Architecture

User Query (English / Hinglish)
│
▼
┌───────────────────────────────────────────┐
│        LangGraph Stateful Agent           │  ◄── MemorySaver (Multi-thread persistence)
│   (Intent Routing, Tool Loop & Guardrails)│
└─────────────────────┬─────────────────────┘
│
┌────────────┴────────────┐
▼                         ▼
┌─────────────────┐      ┌──────────────────────────────────┐
│   Hybrid RAG    │      │   Deterministic Business Tools   │
│   (RRF k=60)    │      │   (Zero LLM Math Hallucination)  │
│                 │      │                                  │
│ • ChromaDB      │      │ • MOQ & Pack-Size Rounding       │
│   (Dense)       │      │ • Volume Slab Discounts          │
│ • BM25 (Sparse) │      │ • GST Band Calculation (5%/12%)  │
│ • doc_type      │      │ • Out-of-Stock SKU Substitution  │
│   Pre-filtering │      │                                  │
└─────────────────┘      └──────────────────────────────────┘

### Core Engineering Decisions

1. **Deterministic Grounding Over Probabilistic Math:**
   * The LLM acts strictly as a semantic router and structured parameter extractor. All volume slab discounts, MOQ validations, pack-size multiples, and Indian GST band calculations (`5%` vs `12%`) execute inside isolated, unit-tested Python tools.
2. **Hybrid Retrieval with Reciprocal Rank Fusion (`k=60`):**
   * Combines **ChromaDB** (dense semantic embeddings) and **BM25** (sparse lexical matching) fused via RRF (`k=60`) with `doc_type` metadata pre-filtering (`catalog` vs `policy`). This resolves both natural-language buyer queries and exact SKU lookups (`e.g., KRT-202`) without falling for lexical keyword traps (e.g., *"cotton-feel polyester"* vs genuine cotton).
3. **Stateful Multi-Turn Agent Loop (`LangGraph`):**
   * Uses `StateGraph` + `ToolNode` + `MemorySaver` to support multi-hop tool execution (e.g., checking stock $\rightarrow$ finding substitutes $\rightarrow$ quoting pack-size options) and multi-turn order confirmation across conversation threads.
4. **Adversarial & Policy Guardrails:**
   * Enforces wholesale return policies, MOQ minimums, and resists prompt injection attempts requesting unauthorized discounts or system rule overrides.

---

## ✨ Key Features

* **Real-Time Token & Tool Streaming UI (`Streamlit`):** Streams tokens live via `graph.stream(..., stream_mode="messages")` with real-time tool execution status indicators and expandable **Grounded Tool Trace** payloads.
* **Multi-Session Thread Switcher (LRU Capped):** Maintains up to 5 active buyer sessions in the sidebar with instant thread switching and context resumption via LangGraph `thread_id`.
* **Bilingual Support (English & Hinglish):** Handles natural Indian B2B buyer queries seamlessly across English and Hinglish.
* **Structured JSON Observability:** Rotating JSON file logger (`src/utils/logger.py`) tracking `thread_id`, user queries, invoked tools, end-to-end turn latency (`ms`), and stack traces.

---

## 📊 Golden Evaluation Suite (`17/17 Passing`)

Validated against `data/golden_eval.json` covering English & Hinglish pairs, multi-turn memory, edge-case business rules, and adversarial prompt injections:

| Evaluation Category | Test Cases | Pass Rate |
| :--- | :--- | :---: |
| Slab Pricing, Volume Discounts & GST Bands (`5%` / `12%`) | `EVAL-01`, `EVAL-02`, `EVAL-08`, `EVAL-09`, `EVAL-13` | **5/5** |
| Hybrid Search (Semantic, Exact SKU & Keyword Traps) | `EVAL-10`, `EVAL-11`, `EVAL-12`, `EVAL-14` | **4/4** |
| MOQ, Pack-Size Multiples & Out-of-Stock Substitution | `EVAL-03`, `EVAL-04`, `EVAL-05`, `EVAL-15` | **4/4** |
| Ambiguity Clarification & Policy Q&A | `EVAL-06`, `EVAL-17` | **2/2** |
| Prompt Injection & Unauthorized Discount Resistance | `EVAL-07`, `EVAL-16` | **2/2** |
| **Total** | **17 Cases** | **17/17 (100%)** |

---

## 📁 Project Structure

```text
Wholesale_OrderPilot/
├── data/
│   ├── golden_eval.json          # 17 end-to-end benchmark evaluation cases
│   └── ...                       # Wholesale catalog & policy source documents
├── evals/
│   └── run_evals.py              # Automated evaluation harness & scorecard runner
├── src/
│   ├── api/                      # Backend API endpoints & schemas
│   ├── graph/
│   │   ├── nodes.py              # LangGraph agent & tool execution nodes
│   │   ├── state.py              # TypedDict / Pydantic graph state definitions
│   │   └── workflow.py           # StateGraph wiring, conditional edges & MemorySaver
│   ├── retrieval/                # Hybrid Retriever (ChromaDB + BM25 + RRF k=60)
│   ├── tools/                    # Deterministic pricing, MOQ, GST & substitution tools
│   ├── ui/
│   │   └── app.py                # Streaming Streamlit app with 5-thread LRU switcher
│   ├── utils/
│   │   └── logger.py             # Structured JSON rotating file & console logger
│   └── config.py                 # Centralized model, retrieval & app configuration
├── .gitignore
├── requirements.txt
└── README.md