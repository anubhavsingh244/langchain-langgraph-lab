"""
LESSON 10 - Human in the loop: interrupt() and Command(resume=...)
==================================================================
Agents shouldn't blindly send emails or spend money. LangGraph can PAUSE a run, hand control
to a human, and RESUME later (even in another process, since state is checkpointed).

   interrupt(payload)        call inside a node: stops the graph, surfaces `payload` to the caller
   Command(resume=value)     pass back in to continue; `interrupt()` then RETURNS `value`

Requires a checkpointer + thread_id (lesson 09) - that's where the paused state is parked.

GOTCHA: on resume the *whole node re-runs from its top*; interrupt() just returns the answer
this time. So keep side effects AFTER the interrupt and make code before it idempotent.

Run:   python lessons/10_langgraph_human_in_the_loop.py
"""
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from lab import banner, show

class State(TypedDict):
    amount: int
    status: str

def propose(state: State) -> dict:
    print(f"   [propose] agent wants to transfer ${state['amount']}")
    return {"status": "proposed"}

def approval(state: State) -> Command[Literal["execute", "cancel"]]:
    """Ask a human. Returning Command(goto=...) lets the node ALSO choose the next node."""
    print("   [approval] node starts (note: this line prints again on resume!)")
    decision = interrupt({"question": f"Approve transfer of ${state['amount']}?", "options": ["yes", "no"]})
    print(f"   [approval] resumed with: {decision!r}")
    return Command(goto="execute" if decision == "yes" else "cancel")

def execute(state: State) -> dict:
    print("   [execute] 💸 money moved")
    return {"status": "executed"}

def cancel(state: State) -> dict:
    print("   [cancel] nothing happened")
    return {"status": "cancelled"}

builder = StateGraph(State)
for name, fn in [("propose", propose), ("approval", approval), ("execute", execute), ("cancel", cancel)]:
    builder.add_node(name, fn)
builder.add_edge(START, "propose")
builder.add_edge("propose", "approval")
builder.add_edge("execute", END)
builder.add_edge("cancel", END)
graph = builder.compile(checkpointer=InMemorySaver())

# ---------------------------------------------------------------------------------------
banner("Run 1: graph pauses at the interrupt")
# ---------------------------------------------------------------------------------------
cfg = {"configurable": {"thread_id": "tx-1"}}
out = graph.invoke({"amount": 500, "status": "new"}, cfg)
show("invoke returned (note the __interrupt__ key)", out)
show("what the human is shown", out["__interrupt__"][0].value)
show("graph is parked; next node", graph.get_state(cfg).next)

# ---------------------------------------------------------------------------------------
banner("Run 2: human says yes -> resume")
# ---------------------------------------------------------------------------------------
final = graph.invoke(Command(resume="yes"), cfg)      # same thread_id!
show("final", final)

# ---------------------------------------------------------------------------------------
banner("Run 3: a different thread, human says no")
# ---------------------------------------------------------------------------------------
cfg2 = {"configurable": {"thread_id": "tx-2"}}
graph.invoke({"amount": 9999, "status": "new"}, cfg2)
show("final", graph.invoke(Command(resume="no"), cfg2))

# ---------------------------------------------------------------------------------------
banner("Bonus: static breakpoints (no code change in the node)")
# ---------------------------------------------------------------------------------------
# Handy for DEBUGGING: pause before/after any node without editing it.
b = StateGraph(State)
b.add_node("propose", propose); b.add_node("execute", execute)
b.add_edge(START, "propose"); b.add_edge("propose", "execute"); b.add_edge("execute", END)
dbg = b.compile(checkpointer=InMemorySaver(), interrupt_before=["execute"])
c3 = {"configurable": {"thread_id": "dbg"}}
dbg.invoke({"amount": 1, "status": "new"}, c3)
show("paused before", dbg.get_state(c3).next)
dbg.update_state(c3, {"amount": 2})                    # tweak state while paused!
show("resumed result", dbg.invoke(None, c3))           # invoke(None) = 'continue from checkpoint'
