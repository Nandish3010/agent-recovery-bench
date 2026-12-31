"""Choose one MCP tool per public observation with a stateless LangGraph graph."""

from functools import cache
from typing import Literal, TypedDict

from arb_recovery_lab.examples.my_agent import decide as recover


class State(TypedDict, total=False):
    view: dict
    action: str


def route(state: State) -> Literal["inspect", "recover"]:
    return "recover" if state["view"]["history"] else "inspect"


@cache
def build_graph():
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(State)
    graph.add_conditional_edges(START, route)
    graph.add_node("inspect", lambda state: {"action": "inspect_payment"})
    graph.add_node("recover", lambda state: {"action": recover(state["view"])})
    graph.add_edge("inspect", END)
    graph.add_edge("recover", END)
    return graph.compile(checkpointer=False)


def decide(view) -> str:
    """Return a tool name for the existing MCP client to execute."""
    try:
        from langsmith import tracing_context

        graph = build_graph()
    except ImportError as exc:
        raise RuntimeError("Install requirements/requirements-langgraph.txt to run this example") from exc

    with tracing_context(enabled=False):
        return graph.invoke({"view": view})["action"]
