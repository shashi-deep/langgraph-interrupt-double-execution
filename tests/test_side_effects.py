import pytest
from langgraph.types import Command

from crash import crash_and_resume
from demo import run
from graphs import build_create_agent, build_naive, build_split, build_toolnode
from world import World

ONE_NODE = [build_naive, build_toolnode]
RUNS_ONCE = [
    pytest.param(build_create_agent, id="create_agent"),
    pytest.param(lambda w, s: build_split(w, s, idempotent=False), id="split"),
    pytest.param(lambda w, s: build_split(w, s, idempotent=True), id="split+key"),
]


@pytest.mark.parametrize("build", ONE_NODE)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_one_node_repeats_side_effects(build, n):
    o = run(build, [f"svc{i}" for i in range(n)])
    assert o.tickets == n + 1  # the first run, plus once per resume
    assert o.restarts == n * (n + 1) // 2  # approved calls repeat as well
    assert o.tickets_in_chat == 1  # and the chat history hides all of it


@pytest.mark.parametrize("build", RUNS_ONCE)
@pytest.mark.parametrize("n", [1, 2, 3])
def test_separate_nodes_run_each_call_once(build, n):
    o = run(build, [f"svc{i}" for i in range(n)])
    assert (o.tickets, o.restarts) == (1, n)


@pytest.mark.parametrize("build", RUNS_ONCE[:2])
def test_without_a_key_a_timeout_still_duplicates(build):
    assert run(build, ["svc"], timeout=True).tickets == 2


@pytest.mark.parametrize(
    ("durability", "key", "tickets"),
    [("async", "tool_call", 2), ("sync", "tool_call", 1), ("async", "business", 1)],
)
def test_process_killed_after_the_side_effect(durability, key, tickets):
    assert crash_and_resume(durability, key) == tickets


def test_a_worker_that_fails_early_is_not_taken_for_the_kill(monkeypatch, tmp_path):
    broken = tmp_path / "broken.py"
    broken.write_text("raise ValueError")  # exits with 1, before any ticket is written
    monkeypatch.setattr("crash.__file__", str(broken))
    with pytest.raises(RuntimeError, match="crash run exited"):
        crash_and_resume("sync", "tool_call")


def test_idempotency_key_survives_a_timeout():
    o = run(lambda w, s: build_split(w, s, idempotent=True), ["svc"], timeout=True)
    assert (o.tickets, o.tickets_in_chat, o.restarts) == (1, 1, 1)


def test_only_explicitly_approved_calls_run():
    world = World()
    graph = build_split(world, ["a", "b", "c"], idempotent=True)
    config = {"configurable": {"thread_id": "t"}}
    graph.invoke({"messages": [], "decisions": {}}, config)
    # "c" gets no decision, which must mean no restart.
    graph.invoke(Command(resume={"call_a": "approve", "call_b": "reject"}), config)
    assert [r[0] for r in world.db.execute("SELECT service FROM restarts")] == ["a"]
