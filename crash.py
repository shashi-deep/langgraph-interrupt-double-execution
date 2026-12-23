"""Kill the process right after the side effect, then resume in a new process.

Checks whether the re-run sends the same idempotency key. LangGraph's default is
durability="async", which saves a checkpoint while the next step is already running.
If the process dies before that save lands, the model's message is lost, the model
runs again, and it makes a new tool_call_id. Checkpoint writes are slowed to 300 ms
here so that the window is hit every time. On a fast database it is much smaller.
"""

import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph

INCIDENT = "INC-42"
KILLED = 42  # an exit code that an ordinary Python error does not give
CASES = [("async", "tool_call"), ("sync", "tool_call"), ("async", "business")]


class SlowSaver(SqliteSaver):
    def put(self, *args, **kwargs):
        time.sleep(0.3)
        return super().put(*args, **kwargs)


def worker(folder: str, durability: str, key_kind: str, crash: bool) -> None:
    world = sqlite3.connect(Path(folder, "world.db"))
    world.execute("CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY, idem_key TEXT UNIQUE)")

    def agent(state):
        # A real model returns a new tool_call_id every time it runs.
        call = {"name": "create_ticket", "args": {}, "id": uuid.uuid4().hex}
        return {"messages": [AIMessage(content="", tool_calls=[call])]}

    def tools(state):
        call = state["messages"][-1].tool_calls[0]
        key = f"{INCIDENT}:create_ticket" if key_kind == "business" else f"{INCIDENT}:{call['id']}"
        with world:
            world.execute(
                "INSERT INTO tickets (idem_key) VALUES (?) ON CONFLICT (idem_key) DO NOTHING", (key,)
            )
        if crash:
            os._exit(KILLED)  # no cleanup, like an OOM kill
        return {"messages": [ToolMessage("created", tool_call_id=call["id"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", tools)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", "tools")
    builder.add_edge("tools", END)

    with SlowSaver.from_conn_string(str(Path(folder, "checkpoints.db"))) as saver:
        graph = builder.compile(checkpointer=saver)
        config = {"configurable": {"thread_id": INCIDENT}}
        saved = graph.get_state(config).next  # empty if no checkpoint survived the crash
        graph.invoke(None if saved else {"messages": []}, config, durability=durability)


def crash_and_resume(durability: str, key_kind: str) -> int:
    """Return how many tickets exist after one crash and one resume."""
    # ignore_cleanup_errors: Windows can hold the database files open for a moment.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for phase, expected_exit in (("crash", KILLED), ("resume", 0)):
            done = subprocess.run([sys.executable, __file__, folder, durability, key_kind, phase])
            if done.returncode != expected_exit:
                raise RuntimeError(f"{phase} run exited with {done.returncode}")
        db = sqlite3.connect(Path(folder, "world.db"))
        try:
            return db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        finally:
            db.close()


if __name__ == "__main__":
    if len(sys.argv) == 5:
        worker(sys.argv[1], sys.argv[2], sys.argv[3], crash=sys.argv[4] == "crash")
    else:
        print("One ticket requested, process killed right after creating it, then resumed:\n")
        with ThreadPoolExecutor() as pool:
            results = pool.map(lambda case: crash_and_resume(*case), CASES)
            for (durability, key), n in zip(CASES, results):
                print(f"  {'ok ' if n == 1 else 'BAD'} durability={durability:5}  key={key:9}  tickets={n}")
