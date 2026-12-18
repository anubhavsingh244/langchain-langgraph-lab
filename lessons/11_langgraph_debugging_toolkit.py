"""
LESSON 11 - The LangGraph debugging toolkit
===========================================
A tour of every way to see inside a graph, from cheapest to most powerful.

  1. draw_ascii / draw_mermaid       what did I actually build?
  2. stream_mode="debug"             raw task/result events with step numbers
  3. stream_mode="custom"            your own progress events from inside nodes
  4. Tracer callbacks / set_debug    nested view of every LLM and tool call
  5. checkpoint inspection           state at any step (lesson 09)
  6. RetryPolicy                     survive flaky nodes
  7. error handling + pdb            post-mortem on a crashing node
  8. LangSmith / LangGraph Studio    (online) visual traces - set LANGSMITH_TRACING=true + API key

Run:   python lessons/11_langgraph_debugging_toolkit.py
"""
import json
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from lab import banner, pause, show, trace_config

class State(TypedDict):
    n: int
    log: list[str]

def double(state: State) -> dict:
    writer = get_stream_writer()                       # <- emit custom events to the caller
    writer({"progress": "doubling", "from": state["n"]})
    return {"n": state["n"] * 2, "log": state["log"] + ["double"]}

attempts = {"n": 0}
def flaky(state: State) -> dict:
    attempts["n"] += 1
    if attempts["n"] < 3:
        raise ConnectionError(f"simulated network blip (attempt {attempts['n']})")
    return {"n": state["n"] + 1, "log": state["log"] + [f"flaky ok after {attempts['n']} attempts"]}

def build(retry=True):
    b = StateGraph(State)
    b.add_node("double", double)
    b.add_node("flaky", flaky, retry_policy=RetryPolicy(max_attempts=4, initial_interval=0.01, jitter=False) if retry else None)
    b.add_edge(START, "double"); b.add_edge("double", "flaky"); b.add_edge("flaky", END)
    return b.compile(checkpointer=InMemorySaver())

graph = build()

banner("1. Structure: mermaid text (paste into https://mermaid.live)")
print(graph.get_graph().draw_mermaid())
# graph.get_graph().draw_mermaid_png() renders a PNG (needs network or pyppeteer).

banner("2. stream_mode='debug': step-by-step task events")
attempts["n"] = 0
for ev in graph.stream({"n": 5, "log": []}, {"configurable": {"thread_id": "d1"}}, stream_mode="debug"):
    payload = ev["payload"]
    keep = {k: payload[k] for k in ("name", "result", "error") if k in payload}
    print(f"   step {ev['step']:>2} {ev['type']:<12} {json.dumps(keep, default=str)[:110]}")

banner("3. Combine modes: custom events + per-node updates at once")
attempts["n"] = 0
for mode, chunk in graph.stream({"n": 1, "log": []}, {"configurable": {"thread_id": "d2"}}, stream_mode=["custom", "updates"]):
    print(f"   [{mode:<7}] {chunk}")

banner("4. Nested tracer (works on graphs because graphs are Runnables)")
attempts["n"] = 0
graph.invoke({"n": 3, "log": []}, {"configurable": {"thread_id": "d3"}, **trace_config()})

banner("5. Inspect checkpoints after the run")
for snap in graph.get_state_history({"configurable": {"thread_id": "d3"}}):
    print(f"   step {snap.metadata['step']:>2}: n={snap.values.get('n')!s:<4} next={snap.next}")

banner("6. Without RetryPolicy the same node crashes the run")
attempts["n"] = 0
no_retry = build(retry=False)
try:
    no_retry.invoke({"n": 1, "log": []}, {"configurable": {"thread_id": "d4"}})
except ConnectionError as e:
    show("run died with", repr(e))
    # The checkpoint BEFORE the failure survives, so you could fix the bug and resume:
    snap = no_retry.get_state({"configurable": {"thread_id": "d4"}})
    show("state saved before the crash", snap.values)
    show("node waiting to be re-run", snap.next)
    attempts["n"] = 5                                   # 'fix the bug'
    show("resumed with invoke(None)", no_retry.invoke(None, {"configurable": {"thread_id": "d4"}}))

banner("7. Post-mortem debugging with pdb")
# Run this lesson as `PAUSE=1 python lessons/11_...py` to stop here, or use VS Code (see README).
pause("About to leave the lesson. Try: import langgraph; p graph.get_graph().nodes.keys()")

banner("Cheat sheet")
print("""   Symptom                               Try
   ------------------------------------  ---------------------------------------------
   Wrong route taken                     print state in the router; stream_mode='updates'
   State key not updating                missing in State schema? node returning the right key?
   Parallel nodes clobber each other     add a reducer: Annotated[list, operator.add]
   Infinite loop                         lower recursion_limit; log in router
   LLM sees odd prompt                   Tracer / LangSmith; FakeModel.calls
   Need to see state mid-run             interrupt_before=[node] + get_state() (lesson 10)""")
