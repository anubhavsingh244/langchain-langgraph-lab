"""
LESSON 08 - Build a ReAct agent from scratch
============================================
ReAct = Reason + Act. The loop from lesson 03, expressed as a graph:

            +-----------+   tool_calls?   +---------+
   START -> |   agent   | --------------> |  tools  |
            |  (LLM)    | <-------------- | (run fn)|
            +-----------+                 +---------+
                  | no tool_calls
                  v
                 END

  * `agent` node : calls the model with the whole message history
  * `tools`  node : prebuilt ToolNode - executes every requested tool call, returns ToolMessages
  * router        : prebuilt `tools_condition` - "tools" if the last AI message has tool_calls else END

Run:   python lessons/08_langgraph_react_agent.py       (TRACE=1 for the full event tree)
"""
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from lab import banner, get_chat_model, show
from lab.debug import maybe_trace

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return {"paris": "18C and cloudy", "tokyo": "26C and sunny"}.get(city.lower(), "unknown")

tools = [multiply, get_weather]

# Scripted "reasoning": ask for TWO tools at once (parallel tool calls), then answer.
SCRIPT = [
    # Message-valued entries let us attach tool calls. A real model decides this itself.
    AIMessage(
        content="I'll look both up.",
        tool_calls=[
            {"name": "multiply", "args": {"a": 6, "b": 7}, "id": "c1", "type": "tool_call"},
            {"name": "get_weather", "args": {"city": "Tokyo"}, "id": "c2", "type": "tool_call"},
        ]),
    "6 x 7 = 42, and Tokyo is currently 26C and sunny.",
]
model = get_chat_model(script=SCRIPT).bind_tools(tools)

# --- nodes -----------------------------------------------------------------------------
def agent(state: MessagesState) -> dict:
    """Call the LLM on the full history; add_messages appends the reply."""
    reply = model.invoke(state["messages"])
    print(f"   [agent] reply has tool_calls={[c['name'] for c in reply.tool_calls]}")
    return {"messages": [reply]}

tool_node = ToolNode(tools)   # reads tool_calls from the last AIMessage, runs them, appends ToolMessages

# --- graph -----------------------------------------------------------------------------
builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("tools", tool_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)   # -> "tools" or END
builder.add_edge("tools", "agent")                        # <- the loop: results go back to the LLM
graph = builder.compile()

banner("Graph")
print(graph.get_graph().draw_ascii())

banner("Run")
result = graph.invoke({"messages": [HumanMessage("What is 6*7, and what's the weather in Tokyo?")]},
                      config=maybe_trace())
for m in result["messages"]:
    body = m.content or [c["name"] + str(c["args"]) for c in getattr(m, "tool_calls", [])]
    print(f"   {m.type:>5}: {body}")

banner("Compare: the prebuilt one-liner")
# LangChain v1 ships the same loop (plus middleware, structured output, ...) as create_agent.
# Knowing the graph above means you can read, debug and customise it.
from langchain.agents import create_agent
model2 = get_chat_model(script=SCRIPT)     # fresh script cursor
prebuilt = create_agent(model2, tools=tools)
res2 = prebuilt.invoke({"messages": [HumanMessage("What is 6*7, and what's the weather in Tokyo?")]})
show("prebuilt agent final answer", res2["messages"][-1].content)
