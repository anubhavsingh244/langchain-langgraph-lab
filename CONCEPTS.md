# Concepts glossary

Plain-English definitions, each pointing to the lesson where you can run and poke at it.
This repo is a **learning lab** (a set of standalone scripts), not an application.

## LangChain (lessons 01-04)

| Term | Meaning | See |
|------|---------|-----|
| **Message** | One turn in a conversation: System (rules), Human (user), AI (model), Tool (tool result). | 01 |
| **Prompt template** | A reusable message layout with `{variables}`. Input: a dict. Output: messages. | 01 |
| **Chat model** | Takes a list of messages, returns an AI message. The LLM itself. | 01 |
| **Output parser** | Converts the model's reply into a `str`, dict or pydantic object. | 01, 04 |
| **Runnable** | The common interface (`invoke`, `stream`, `batch`) shared by prompts, models, parsers, tools and whole graphs. | 02 |
| **LCEL / `\|`** | Chain runnables so each output feeds the next: `prompt \| model \| parser`. | 01, 02 |
| **Tool** | A Python function plus a name, description and argument schema the model can read. | 03 |
| **Tool call** | The model *asking* to run a tool. It never runs it itself; your code does. | 03 |
| **Retriever** | `question -> list of documents`. The "R" in RAG. | 04 |
| **Callback / Tracer** | A hook that receives an event for every step. Used here to print a live trace. | 02, `lab/debug.py` |

## LangGraph (lessons 05-12)

| Term | Meaning | See |
|------|---------|-----|
| **State** | A typed dict shared by the whole graph, like a whiteboard every step reads and writes. | 05 |
| **Node** | A Python function: takes the state, returns the keys to change. Does the work. | 05 |
| **Edge** | "After node A, run node B." Fixed order. | 05 |
| **START / END** | Virtual entry and exit points of a graph. | 05 |
| **Compile** | Validates the graph and turns it into a runnable you can `invoke` or `stream`. | 05 |
| **Conditional edge** | A router function reads the state and returns the next node's name. This is how branches and loops happen. | 06 |
| **Loop** | A conditional edge that points back to an earlier node. Always add an exit condition or rely on `recursion_limit`. | 06 |
| **Reducer** | Rule for merging a node's update into a key: overwrite by default, or e.g. append with `operator.add` / `add_messages`. | 07 |
| **Superstep / parallel branches** | Nodes with no ordering between them run together; a reducer merges their writes. | 07 |
| **Send** | Spawns N parallel runs of a node when N is only known at runtime (map-reduce). | 07 |
| **ReAct agent** | The loop model -> tool calls? -> run tools -> model, repeated until no tool calls. | 08 |
| **Checkpointer** | Saves a snapshot of the state after every step. | 09 |
| **Thread (`thread_id`)** | The identity of one conversation or run. Same id = same saved state. | 09 |
| **Time travel** | Read past snapshots, rewind to one, and fork a new branch from it. | 09 |
| **Interrupt / resume** | Pause a run for a human; `Command(resume=value)` continues it. Needs a checkpointer. | 10 |
| **Command** | A return value that can update state **and** pick the next node (`goto`). | 10, 12 |
| **Stream modes** | `values` (full state), `updates` (per-node changes), `debug`, `custom`. | 05, 11 |
| **Subgraph** | A compiled graph used as a node inside a bigger graph. | 12 |
| **Supervisor** | A node that decides which worker node runs next. | 12 |

## How the pieces fit

```
LangChain  = the parts      (prompts, models, parsers, tools, retrievers)
LangGraph  = the wiring     (state, nodes, edges, loops, memory, pauses)
```

A LangGraph **node** is very often a LangChain chain or model call; that is exactly what lessons 06, 08 and 12 do.
