"""Five ways to run the same tool calls behind a human approval."""

from typing import Annotated, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from world import World

NEEDS_APPROVAL = {"restart_service"}


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    decisions: dict[str, str]  # tool_call_id -> "approve" | "reject"


def scripted_agent(services: list[str]):
    """Stands in for the LLM, so the demo is deterministic and needs no API key.

    One model turn asks for a ticket (runs automatically) and one restart per
    service (each needs approval).
    """
    calls = scripted_calls(services)

    def agent(state: State):
        return {"messages": [AIMessage(content="", tool_calls=calls)]}

    return agent


def scripted_calls(services: list[str]) -> list[dict]:
    calls = [{"name": "create_ticket", "args": {"title": "checkout 5xx"}, "id": "call_ticket"}]
    calls += [
        {"name": "restart_service", "args": {"service": s}, "id": f"call_{s}"} for s in services
    ]
    return calls


def run_tool(world: World, call: dict, key: str | None = None) -> ToolMessage:
    result = getattr(world, call["name"])(**call["args"], key=key)
    return ToolMessage(result, tool_call_id=call["id"])


def last_calls(state: State) -> list[dict]:
    return next(m for m in reversed(state["messages"]) if isinstance(m, AIMessage)).tool_calls


# 1. Broken: automatic and approval-gated tools share one node -----------------


def build_naive(world: World, services: list[str]):
    def tools(state: State):
        results = []
        for call in last_calls(state):
            if call["name"] in NEEDS_APPROVAL:
                if interrupt({"approve": call}) != "approve":
                    results.append(ToolMessage("rejected", tool_call_id=call["id"]))
                    continue
            results.append(run_tool(world, call))  # re-runs on every resume
        return {"messages": results}

    return _compile(services, [("tools", tools)])


# 2. Same problem with the prebuilt ToolNode -----------------------------------


def build_toolnode(world: World, services: list[str]):
    @tool
    def create_ticket(title: str) -> str:
        """Open a ticket."""
        return world.create_ticket(title)

    @tool
    def restart_service(service: str) -> str:
        """Restart a service, after approval."""
        if interrupt({"approve": service}) != "approve":
            return "rejected"
        return world.restart_service(service)

    node = ToolNode([create_ticket, restart_service], handle_tool_errors=False)
    return _compile(services, [("tools", node)])


# 3. LangChain's create_agent, with its built-in approval middleware -------------


def build_create_agent(world: World, services: list[str]):
    class ScriptedModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    @tool
    def create_ticket(title: str) -> str:
        """Open a ticket."""
        return world.create_ticket(title)

    @tool
    def restart_service(service: str) -> str:
        """Restart a service."""
        return world.restart_service(service)

    turns = [AIMessage(content="", tool_calls=scripted_calls(services)), AIMessage("done")]
    return create_agent(
        ScriptedModel(messages=iter(turns)),
        [create_ticket, restart_service],
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"restart_service": True})],
        checkpointer=InMemorySaver(),
    )


# 4. Better: nothing with a side effect shares a node with interrupt() ---------
# 5. Fixed:  the same graph, plus an idempotency key on every side effect -------


def build_split(world: World, services: list[str], idempotent: bool):
    def key_for(call: dict, config: RunnableConfig) -> str | None:
        # A re-run sees the same tool_call_id only if the model's message was checkpointed
        # before the crash. Run with durability="sync" to guarantee that (see crash.py).
        return f"{config['configurable']['thread_id']}:{call['id']}" if idempotent else None

    def auto_tools(state: State, config: RunnableConfig):
        calls = [c for c in last_calls(state) if c["name"] not in NEEDS_APPROVAL]
        return {"messages": [run_tool(world, c, key_for(c, config)) for c in calls]}

    def approve(state: State):
        # Exactly one interrupt, however many calls are waiting. The answer is keyed by
        # tool_call_id, so a decision cannot land on the wrong call.
        pending = [c for c in last_calls(state) if c["name"] in NEEDS_APPROVAL]
        return {"decisions": interrupt({"approve": pending}) if pending else {}}

    def approved_tools(state: State, config: RunnableConfig):
        results = []
        for call in last_calls(state):
            if call["name"] not in NEEDS_APPROVAL:
                continue
            if state["decisions"].get(call["id"]) == "approve":
                results.append(run_tool(world, call, key_for(call, config)))
            else:  # a missing decision counts as a rejection
                results.append(ToolMessage("rejected", tool_call_id=call["id"]))
        return {"messages": results}

    return _compile(
        services,
        [("auto_tools", auto_tools), ("approve", approve), ("approved_tools", approved_tools)],
    )


def _compile(services: list[str], nodes: list[tuple]):
    builder = StateGraph(State)
    builder.add_node("agent", scripted_agent(services))
    builder.add_edge(START, "agent")
    previous = "agent"
    for name, fn in nodes:
        builder.add_node(name, fn)
        builder.add_edge(previous, name)
        previous = name
    builder.add_edge(previous, END)
    return builder.compile(checkpointer=InMemorySaver())
