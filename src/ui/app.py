import sys
import time
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

import streamlit as st
from langchain_core.messages import AIMessageChunk, ToolMessage
from src.graph.workflow import build_graph
from src.utils.logger import get_logger

logger = get_logger("orderpilot.ui")
st.set_page_config(page_title="Wholesale OrderPilot", page_icon="🧵", layout="wide")


@st.cache_resource(show_spinner="Loading Hybrid RAG & LangGraph Agent...")
def get_compiled_graph():
    return build_graph(with_memory=True)


graph = get_compiled_graph()


def create_new_session() -> str:
    # Evict least-recently-used session(s) so total active sessions stay capped at 5 (4 recent + 1 new)
    while len(st.session_state.sessions) >= 5:
        oldest_tid = next(iter(st.session_state.sessions))
        del st.session_state.sessions[oldest_tid]

    tid = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.sessions[tid] = {"title": "New Order Chat", "history": []}
    logger.info("Created new session", extra={"extra_data": {"thread_id": tid}})
    return tid


# Initialize multi-session store
if "sessions" not in st.session_state:
    st.session_state.sessions = {}
if "thread_id" not in st.session_state or st.session_state.thread_id not in st.session_state.sessions:
    st.session_state.thread_id = create_new_session()

active_session = st.session_state.sessions[st.session_state.thread_id]

# Sidebar
with st.sidebar:
    st.title("🧵 Wholesale OrderPilot")
    st.caption("LangGraph + Hybrid RAG (Chroma + BM25) + Deterministic Pricing Engine")
    st.divider()

    if st.button("➕ Start New Order Session", use_container_width=True, type="primary"):
        st.session_state.thread_id = create_new_session()
        st.rerun()

    # Recent 5 Threads Switcher (LRU ordered: newest/most-recently-used at top)
    st.subheader("💬 Active Sessions (Max 5)")
    for tid in reversed(list(st.session_state.sessions.keys())):
        sess = st.session_state.sessions[tid]
        is_active = tid == st.session_state.thread_id
        label = f"{'🟢' if is_active else '⚪'} {sess['title']} (`{tid}`)"
        if st.button(label, key=f"switch_{tid}", use_container_width=True, disabled=is_active):
            # Move selected thread to the end so it becomes most-recently-used
            st.session_state.sessions[tid] = st.session_state.sessions.pop(tid)
            st.session_state.thread_id = tid
            st.rerun()

    st.divider()
    st.subheader("Sample B2B Queries")
    sample_prompts = [
        "Do you have breathable khadi cotton kurtis? Quote me for 220 pieces.",
        "Diwali ke liye 250 cambric cotton kurtis chahiye 450 ke neeche",
        "I want to order 50 pieces of DUP-301.",
        "What are the GST bands and return policy for wholesale orders?",
    ]
    for prompt in sample_prompts:
        if st.button(prompt, use_container_width=True):
            st.session_state.pending_prompt = prompt

st.header("B2B Ethnic-Wear Wholesale Ordering Assistant")
st.caption(f"Active Thread: `{st.session_state.thread_id}`")

# Render active thread conversation
for entry in active_session["history"]:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry.get("tool_traces"):
            with st.expander("🔍 View Executed Tools & Grounded Outputs"):
                for trace in entry["tool_traces"]:
                    st.code(trace, language="json")

user_input = st.chat_input("Ask about catalog SKUs, bulk quotes, MOQ/pack sizes, or policies...")
if "pending_prompt" in st.session_state:
    user_input = st.session_state.pop("pending_prompt")

if user_input:
    # Auto-title thread from its first user message
    if not active_session["history"]:
        active_session["title"] = (user_input[:32] + "...") if len(user_input) > 32 else user_input

    # Bump active thread to most-recently-used position
    st.session_state.sessions[st.session_state.thread_id] = st.session_state.sessions.pop(
        st.session_state.thread_id
    )

    active_session["history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        start_time = time.perf_counter()
        try:
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            tool_traces = []
            status_box = st.status("Thinking & routing tools...", expanded=False)

            def token_generator():
                for msg_chunk, metadata in graph.stream(
                    {"messages": [("user", user_input)]},
                    config=config,
                    stream_mode="messages",
                ):
                    if isinstance(msg_chunk, ToolMessage):
                        status_box.update(label=f"✅ Executed `{msg_chunk.name}`", state="running")
                        tool_traces.append(f"[{msg_chunk.name}]\n{msg_chunk.content}")

                    elif (
                        isinstance(msg_chunk, AIMessageChunk)
                        and metadata.get("langgraph_node") == "agent"
                        and msg_chunk.content
                        and not msg_chunk.tool_call_chunks
                    ):
                        if isinstance(msg_chunk.content, str):
                            yield msg_chunk.content
                        elif isinstance(msg_chunk.content, list):
                            for part in msg_chunk.content:
                                if isinstance(part, dict) and "text" in part:
                                    yield part["text"]

            final_reply = st.write_stream(token_generator())
            status_box.update(label="Done", state="complete", expanded=False)

            if tool_traces:
                with st.expander("🔍 View Executed Tools & Grounded Outputs"):
                    for trace in tool_traces:
                        st.code(trace, language="json")

            active_session["history"].append(
                {"role": "assistant", "content": final_reply, "tool_traces": tool_traces}
            )

            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            tools_called = [t.split("\n")[0].strip("[]") for t in tool_traces]
            logger.info(
                "Turn completed",
                extra={
                    "extra_data": {
                        "thread_id": st.session_state.thread_id,
                        "query": user_input,
                        "tools_called": tools_called,
                        "latency_ms": latency_ms,
                    }
                },
            )
            st.rerun()
        except Exception as e:
            logger.exception(
                "Turn failed",
                extra={
                    "extra_data": {
                        "thread_id": st.session_state.thread_id,
                        "query": user_input,
                    }
                },
            )
            st.error(f"Agent execution failed: {e}")
            st.exception(e)