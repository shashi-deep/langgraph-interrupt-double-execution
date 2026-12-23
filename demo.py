"""Run every variant and count what really happened outside the graph."""

from dataclasses import dataclass

from langchain_core.messages import ToolMessage
from langgraph.types import Command

from graphs import build_create_agent, build_naive, build_split, build_toolnode
from world import World

VARIANTS = {
    "one node (hand-written loop)": build_naive,
    "one node (prebuilt ToolNode)": build_toolnode,
    "create_agent + approval middleware": build_create_agent,
    "split nodes": lambda w, s: build_split(w, s, idempotent=False),
    "split nodes + idempotency key": lambda w, s: build_split(w, s, idempotent=True),
}


@dataclass
class Outcome:
    tickets: int  # rows in the ticket system
    tickets_in_chat: int  # what the message history claims
    restarts: int


def answer(value):
    """Approve whatever is being asked, in the shape that the graph expects."""
    if "action_requests" in value:  # LangChain's approval middleware
        return {"decisions": [{"type": "approve"}] * len(value["action_requests"])}
    pending = value["approve"]
    if isinstance(pending, list):
        return {call["id"]: "approve" for call in pending}
    return "approve"


def run(build, services: list[str], timeout: bool = False) -> Outcome:
    world = World(timeout_after_first_ticket=timeout)
    graph = build(world, services)
    config = {"configurable": {"thread_id": "incident-1"}}

    step = {"messages": [], "decisions": {}}
    for _ in range(20):
        try:
            graph.invoke(step, config)
        except TimeoutError:
            step = None  # the documented way to resume after a failure
            continue
        waiting = graph.get_state(config).interrupts
        if not waiting:
            break
        # Answer one interrupt at a time, addressed by its id.
        step = Command(resume={waiting[0].id: answer(waiting[0].value)})
    else:
        raise RuntimeError("graph did not finish")

    messages = graph.get_state(config).values["messages"]
    in_chat = [m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == "call_ticket"]
    return Outcome(world.count("tickets"), len(in_chat), world.count("restarts"))


SCENARIOS = {
    "1 approval": dict(services=["checkout"]),
    "3 approvals": dict(services=["checkout", "cart", "search"]),
    "1 approval + API timeout": dict(services=["checkout"], timeout=True),
}

if __name__ == "__main__":
    print("The model asked for ONE ticket and ONE restart per service.\n")
    for scenario, kwargs in SCENARIOS.items():
        print(f"{scenario} (expected: 1 ticket, {len(kwargs['services'])} restart(s))")
        for label, build in VARIANTS.items():
            o = run(build, **kwargs)
            ok = (o.tickets, o.restarts) == (1, len(kwargs["services"]))
            print(
                f"  {'ok ' if ok else 'BAD'} {label:35} tickets={o.tickets} "
                f"(chat shows {o.tickets_in_chat})  restarts={o.restarts}"
            )
        print()
