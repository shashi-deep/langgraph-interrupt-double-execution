# LangGraph `interrupt()`: duplicate side effects on resume

Reproduces how LangGraph's human-in-the-loop `interrupt()` can run the same tool call more than once, and
compares graph designs that prevent it. In the simplest design, one human approval opens two tickets while
the chat history shows one.

The model turn is scripted, so no API key is needed. The services, tickets and incident IDs are invented.

## Run it

```bash
uv sync
uv run python demo.py    # approvals and an API timeout
uv run python crash.py   # a killed process
uv run pytest
```

## Results

In one turn, the model asks for a ticket (runs automatically) and a service restart (needs human
approval). Results with `langgraph==1.3.5` and `langchain==1.7.1`, with approvals in the one-node designs
answered one at a time:

| Design | 1 approval | 3 approvals | 1 approval + API timeout |
| --- | --- | --- | --- |
| **Expected** | 1 ticket, 1 restart | 1 ticket, 3 restarts | 1 ticket, 1 restart |
| One node, custom loop | **2 tickets**, 1 restart | **4 tickets, 6 restarts** | **3 tickets**, 1 restart |
| One node, `ToolNode` with `interrupt()` in the tool | **2 tickets**, 1 restart | **4 tickets, 6 restarts** | **3 tickets**, 1 restart |
| `create_agent` + `HumanInTheLoopMiddleware` | 1 ticket, 1 restart | 1 ticket, 3 restarts | **2 tickets**, 1 restart |
| Split nodes | 1 ticket, 1 restart | 1 ticket, 3 restarts | **2 tickets**, 1 restart |
| Split nodes + idempotency key | 1 ticket, 1 restart | 1 ticket, 3 restarts | 1 ticket, 1 restart |

Bold cells differ from the expected result. In every case the chat history shows exactly one ticket.

## Cause

`interrupt()` does not pause on a line. It raises an exception, and on resume LangGraph runs the whole
node again from the top, with `interrupt()` now returning the human's answer. This is
[documented behaviour](https://docs.langchain.com/oss/python/langgraph/interrupts).

When tools that run automatically share a node with tools that need approval, every resume repeats the
work already done. With N approvals answered one at a time, code before the first `interrupt()` runs N+1
times. The chat history does not show this, because only the final run's return value is saved.

## Prevention

1. Keep side effects out of the node that calls `interrupt()`, as in `auto_tools` → `approve` →
   `approved_tools`. The approval node only asks. It asks once for the whole batch, and the answer is
   keyed by `tool_call_id`, so a decision cannot land on the wrong call. `create_agent` with
   `HumanInTheLoopMiddleware` also avoids the repeat on resume.
2. Give every side effect an idempotency key. Neither design above helps when a tool commits its work and
   then times out, because LangGraph sees a failed step and runs it again. Here the key is a `UNIQUE`
   column, written in the same transaction as the ticket. For an external API, send its idempotency
   header.
3. Make sure the key survives a crash, as described below.

### Keys and crashes

A `tool_call_id` only protects a re-run if the model's message was saved before the crash. LangGraph's
default is `durability="async"`, which saves a checkpoint while the next step is already running. If the
process dies in that window, the model runs again and produces a new ID:

| Durability | Key | Tickets after kill + resume |
| --- | --- | --- |
| `async` (default) | tool call ID | **2** |
| `sync` | tool call ID | 1 |
| `async` | business key (incident + action) | 1 |

[`crash.py`](crash.py) kills the process with `os._exit` right after the ticket is saved, then resumes in
a new process. It slows checkpoint writes to 300 ms so that the window is hit every time. With fast local
SQLite writes, the same kill produced no duplicate, so the outcome depends on timing.

## Limits

- A business key must match the intent. `INC-42:create_ticket` also blocks a second ticket that is
  wanted for the same incident.
- If an external API has no idempotency keys, look the record up before creating it again, and treat a
  timeout as "unknown" rather than "failed".
- The ticket system and the service controller are simulated in SQLite.
- Tested on Windows and Ubuntu with in-memory and SQLite checkpointers. Not tested with Postgres.
- Results are for the versions pinned in `uv.lock`.

## Related work

- [Raed Chammam: LangGraph's HITL Has a Double Execution Problem](https://blog.raed.dev/posts/langgraph-hitl/) describes the mixed-tools case
- [Call4Agents: A "yes" is not exactly-once](https://github.com/salahmakboul/call4agents/tree/main/docs/finding) measures the crash case across several agent frameworks
- [LangGraph docs: rules of interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) and [durability modes](https://docs.langchain.com/oss/python/langgraph/checkpointers#durability-modes)
- [langgraph#6208](https://github.com/langchain-ai/langgraph/issues/6208): a node with two interrupts re-runs after only one resume
- [langgraph#9185](https://github.com/langchain-ai/langgraph/issues/9185): a payment tool runs twice after a timeout
- [langgraph#9240](https://github.com/langchain-ai/langgraph/issues/9240): durability modes do not mean exactly-once side effects
