from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import tools_condition

from src.graph.nodes import agent_node, tool_node
from src.graph.state import AgentState


def build_graph(with_memory: bool = True):
    builder = StateGraph(AgentState)

    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    checkpointer = MemorySaver() if with_memory else None
    return builder.compile(checkpointer=checkpointer)


graph = build_graph(with_memory=True)


if __name__ == "__main__":
    # Multi-turn conversation test using a single thread_id
    config = {"configurable": {"thread_id": "order-session-001"}}

    multi_turn_queries = [
        "Do you have breathable khadi cotton kurtis? Quote me for 220 pieces of the best match.",
        "Okay, let's lock in the 222 pieces option. Also, what is your return policy on wholesale orders?",
    ]

    for q in multi_turn_queries:
        print(f"\n{'='*60}\nUSER: {q}\n{'='*60}")
        result = graph.invoke({"messages": [("user", q)]}, config=config)
        print("ASSISTANT:\n", result["messages"][-1].content)