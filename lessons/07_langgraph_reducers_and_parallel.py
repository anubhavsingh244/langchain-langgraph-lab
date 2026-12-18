"""
LESSON 07 - Reducers, parallel branches and map-reduce (Send)
=============================================================
Default merge = overwrite. That breaks when two nodes write the same key in the same step
(parallel branches) or when you want to APPEND (chat history, logs).

A REDUCER says how to combine old + new:    Annotated[list[str], operator.add]

Also here:
  * fan-out / fan-in: one node -> several nodes in parallel -> a join node
  * `Send`: dynamically spawn N parallel runs of a node (map-reduce) with N unknown up front
  * `add_messages`: the built-in reducer for chat history, used by MessagesState

Run:   python lessons/07_langgraph_reducers_and_parallel.py
"""
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send

from lab import banner, show

# ---------------------------------------------------------------------------------------
banner("1. Reducer: append instead of overwrite")
# ---------------------------------------------------------------------------------------
class LogState(TypedDict):
    log: Annotated[list[str], operator.add]    # <- reducer: new list is ADDED to the old one

def a(state): return {"log": ["a ran"]}
def b(state): return {"log": ["b ran"]}

g = StateGraph(LogState)
g.add_node("a", a); g.add_node("b", b)
g.add_edge(START, "a"); g.add_edge("a", "b"); g.add_edge("b", END)
show("log accumulates", g.compile().invoke({"log": ["start"]}))

# ---------------------------------------------------------------------------------------
banner("2. Fan-out / fan-in: parallel nodes in the same superstep")
# ---------------------------------------------------------------------------------------
class ResearchState(TypedDict):
    question: str
    findings: Annotated[list[str], operator.add]   # both researchers append -> needs a reducer
    report: str

def web(s):   return {"findings": [f"web says: {s['question']} is popular"]}
def wiki(s):  return {"findings": [f"wiki says: {s['question']} was released in 2024"]}
def write_report(s):
    # Runs only AFTER both web and wiki finish (LangGraph waits for all incoming edges).
    return {"report": " | ".join(sorted(s["findings"]))}

g = StateGraph(ResearchState)
g.add_node("web", web); g.add_node("wiki", wiki); g.add_node("write_report", write_report)
g.add_edge(START, "web"); g.add_edge(START, "wiki")          # two edges from START = parallel
g.add_edge("web", "write_report"); g.add_edge("wiki", "write_report")
g.add_edge("write_report", END)
graph = g.compile()
print(graph.get_graph().draw_ascii())
show("result", graph.invoke({"question": "LangGraph", "findings": [], "report": ""}))

print("\n   Without the reducer, LangGraph raises InvalidUpdateError - try removing it!")

# ---------------------------------------------------------------------------------------
banner("3. Map-reduce with Send: unknown number of parallel tasks")
# ---------------------------------------------------------------------------------------
class OverallState(TypedDict):
    subjects: list[str]
    jokes: Annotated[list[str], operator.add]

class JokeInput(TypedDict):          # `Send` can hand a node a DIFFERENT private input shape
    subject: str

def fan_out(state: OverallState):
    # Return a list of Send(node_name, payload): one parallel run per subject.
    return [Send("make_joke", {"subject": s}) for s in state["subjects"]]

def make_joke(inp: JokeInput) -> dict:
    return {"jokes": [f"Why did the {inp['subject']} cross the road? Because it was in the graph."]}

g = StateGraph(OverallState)
g.add_node("make_joke", make_joke)
g.add_conditional_edges(START, fan_out, ["make_joke"])
g.add_edge("make_joke", END)
out = g.compile().invoke({"subjects": ["cat", "robot", "agent"], "jokes": []})
show("3 subjects -> 3 parallel runs", out["jokes"])

# ---------------------------------------------------------------------------------------
banner("4. add_messages: the reducer behind every chat agent")
# ---------------------------------------------------------------------------------------
show("manual", add_messages([HumanMessage("hi", id="1")], [AIMessage("hello", id="2")]))
# Same id => REPLACE instead of append (this is how you edit/update a message):
show("same id replaces", add_messages([HumanMessage("hi", id="1")], [HumanMessage("hi (edited)", id="1")]))

# MessagesState is just:  class MessagesState(TypedDict): messages: Annotated[list[AnyMessage], add_messages]
def echo(state: MessagesState):
    return {"messages": [AIMessage(f"you said: {state['messages'][-1].content}")]}

g = StateGraph(MessagesState)
g.add_node("echo", echo); g.add_edge(START, "echo"); g.add_edge("echo", END)
res = g.compile().invoke({"messages": [HumanMessage("ping")]})   # plain tuples/dicts also accepted as input
show("history", [(m.type, m.content) for m in res["messages"]])
