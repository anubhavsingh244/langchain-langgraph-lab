"""
LESSON 05 - LangGraph hello world: State, Nodes, Edges
======================================================
LangChain chains are straight lines. LangGraph lets you build *graphs*: with loops, branches,
memory and pauses. Four concepts:

    STATE   a typed dict that flows through the graph (the shared "whiteboard")
    NODE    a Python function: (state) -> partial state update
    EDGE    "after node A, go to node B"
    GRAPH   StateGraph(State) -> add_node / add_edge -> .compile() -> a Runnable

KEY RULE: a node returns only the keys it wants to CHANGE. LangGraph merges that update into
the state (by overwrite, or via a reducer - lesson 07).

Run:   python lessons/05_langgraph_hello.py
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from lab import banner, pause, show
from lab.debug import trace_config

# ---------------------------------------------------------------------------------------
banner("1. Define the State")
# ---------------------------------------------------------------------------------------
class State(TypedDict):
    text: str
    steps: list[str]    # no reducer -> each node's value REPLACES the previous one

# ---------------------------------------------------------------------------------------
banner("2. Define Nodes: plain functions state -> update")
# ---------------------------------------------------------------------------------------
def clean(state: State) -> dict:
    print("   [node clean]    got state:", state)
    return {"text": state["text"].strip().lower(), "steps": state["steps"] + ["clean"]}

def exclaim(state: State) -> dict:
    print("   [node exclaim]  got state:", state)
    pause("Inside a node! `p state` shows the full state at this moment.")
    return {"text": state["text"] + "!!!", "steps": state["steps"] + ["exclaim"]}

# ---------------------------------------------------------------------------------------
banner("3. Wire them up and compile")
# ---------------------------------------------------------------------------------------
builder = StateGraph(State)
builder.add_node("clean", clean)         # name -> function
builder.add_node("exclaim", exclaim)
builder.add_edge(START, "clean")         # START is a virtual entry node
builder.add_edge("clean", "exclaim")
builder.add_edge("exclaim", END)         # END is a virtual exit node
graph = builder.compile()                # validates the graph and returns a Runnable

print(graph.get_graph().draw_ascii())    # picture of what you built

# ---------------------------------------------------------------------------------------
banner("4. Run it: invoke returns the FINAL state")
# ---------------------------------------------------------------------------------------
final = graph.invoke({"text": "  Hello LangGraph  ", "steps": []})
show("final state", final)

# ---------------------------------------------------------------------------------------
banner("5. Watch it run: stream modes")
# ---------------------------------------------------------------------------------------
# stream_mode="updates" -> only what each node returned    {node_name: update}
# stream_mode="values"  -> the full state after each step
inp = {"text": "  Streaming  ", "steps": []}
print("   -- updates")
for chunk in graph.stream(inp, stream_mode="updates"):
    print("   ", chunk)
print("   -- values")
for chunk in graph.stream(inp, stream_mode="values"):
    print("   ", chunk)

# ---------------------------------------------------------------------------------------
banner("6. Same Tracer as LangChain - a graph is a Runnable")
# ---------------------------------------------------------------------------------------
graph.invoke({"text": " traced ", "steps": []}, config=trace_config())

print("\nTakeaway: State + Nodes + Edges -> compile() -> invoke/stream. Next: decisions and loops (06).")
