"""
LESSON 12 - Capstone: a multi-agent "research -> write" team
============================================================
Everything so far, combined:

   +-----------+  goto   +------------+        (a SUBGRAPH: its own ReAct loop with tools)
   | supervisor| ------> | researcher |
   |  (router) | <------ +------------+
   |           | goto    +------------+
   |           | ------> |   writer   |
   +-----------+ <------ +------------+
        | FINISH
        v
       END

Concepts:  * supervisor pattern: one node decides who works next (Command(goto=...))
           * subgraphs: a compiled graph used as a node of a bigger graph
           * checkpointer: the whole team's run is saved and inspectable

Run:   python lessons/12_capstone_multi_agent.py       (TRACE=1 for the nested event tree)
"""
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command

from lab import banner, get_chat_model, show
from lab.debug import maybe_trace

# ---------------------------------------------------------------------------------------
# 1. A tool-using researcher, built as its own compiled graph (the lesson-08 pattern)
# ---------------------------------------------------------------------------------------
@tool
def search_notes(query: str) -> str:
    """Search the team knowledge base."""
    kb = {"langgraph": "LangGraph: stateful, graph-based agent framework; supports loops, persistence, human-in-the-loop."}
    return kb.get(query.lower(), "no notes found")

researcher_llm = get_chat_model(script=[
    AIMessage(content="", tool_calls=[{"name": "search_notes", "args": {"query": "langgraph"}, "id": "r1", "type": "tool_call"}]),
    "RESEARCH: LangGraph is a stateful, graph-based agent framework with loops, persistence and human-in-the-loop.",
]).bind_tools([search_notes])

def researcher_agent(state: MessagesState) -> dict:
    return {"messages": [researcher_llm.invoke(state["messages"])]}

rb = StateGraph(MessagesState)
rb.add_node("agent", researcher_agent)
rb.add_node("tools", ToolNode([search_notes]))
rb.add_edge(START, "agent")
rb.add_conditional_edges("agent", tools_condition)
rb.add_edge("tools", "agent")
researcher = rb.compile()                  # <- a graph...

# ---------------------------------------------------------------------------------------
# 2. A simple writer node
# ---------------------------------------------------------------------------------------
writer_llm = get_chat_model(script=["REPORT: LangGraph lets you build reliable agents as graphs - with loops, memory and human approval."])

def writer(state: MessagesState) -> dict:
    return {"messages": [writer_llm.invoke(state["messages"])]}

# ---------------------------------------------------------------------------------------
# 3. The supervisor: decides who goes next. A real one asks an LLM; ours is rule-based so you
#    can read the logic - swap in `model.with_structured_output(Route)` to make it intelligent.
# ---------------------------------------------------------------------------------------
Next = Literal["researcher", "writer", "__end__"]

def supervisor(state: MessagesState) -> Command[Next]:
    texts = [str(m.content) for m in state["messages"]]
    if not any(t.startswith("RESEARCH:") for t in texts):
        goto = "researcher"
    elif not any(t.startswith("REPORT:") for t in texts):
        goto = "writer"
    else:
        goto = END
    print(f"   [supervisor] -> {goto}")
    return Command(goto=goto)                 # route + (optionally) update={...} in one return

# ---------------------------------------------------------------------------------------
# 4. Assemble: the researcher SUBGRAPH is simply added as a node
# ---------------------------------------------------------------------------------------
tb = StateGraph(MessagesState)
tb.add_node("supervisor", supervisor)
tb.add_node("researcher", researcher)         # ...used as a node (shares the `messages` key)
tb.add_node("writer", writer)
tb.add_edge(START, "supervisor")
tb.add_edge("researcher", "supervisor")       # workers always report back to the boss
tb.add_edge("writer", "supervisor")
team = tb.compile(checkpointer=InMemorySaver())

banner("Team graph (subgraphs can be expanded with xray=True)")
print(team.get_graph(xray=True).draw_ascii())

banner("Run the team")
cfg = {"configurable": {"thread_id": "team-1"}, **maybe_trace()}
for update in team.stream({"messages": [HumanMessage("Write a short report on LangGraph.")]}, cfg, stream_mode="updates", subgraphs=True):
    path, data = update                        # path tells you which (sub)graph emitted it
    for node, out in data.items():
        last = out["messages"][-1] if isinstance(out, dict) and out.get("messages") else None
        print(f"   {'/'.join(p.split(':')[0] for p in path) or 'team':<12} {node:<11} -> {(last.content or last.tool_calls) if last else out}")

final = team.get_state(cfg).values["messages"][-1]
banner("Final report")
show("result", final.content)

print("\nWhere to go next: swap the fake models for a real one (.env), make the supervisor an LLM with")
print("structured output, add interrupt() before the writer, or persist with SqliteSaver.")
