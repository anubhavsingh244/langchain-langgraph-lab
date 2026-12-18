# LangChain & LangGraph Lab

A hands-on, heavily-commented path from "what is a Runnable?" to a multi-agent system with
memory and human approval. **No API key needed**: a scripted fake model (`lab/llm.py`) makes every
lesson run offline and deterministically. Add a key later to run the same code on a real LLM.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # add '.[anthropic]' or '.[openai]' for a real model
python lessons/01_prompts_models_parsers.py
```

> This repo has two parts: a **learning lab** (the 12 lesson scripts) and a small **web app**, the [LangGraph Playground](#the-app-langgraph-playground), that puts those ideas to work. New to the terms? Read [CONCEPTS.md](CONCEPTS.md) first: a glossary of state, node, edge, reducer, checkpointer and more, linked to the lesson for each.

## Curriculum
Read each file top to bottom: the comments are the textbook. Run it, then break it.

| # | Lesson | You learn |
|---|--------|-----------|
| 01 | `prompts_models_parsers` | messages, prompt templates, chat models, parsers, `\|`, stream/batch |
| 02 | `lcel_runnables` | RunnableLambda / Parallel / Passthrough / Branch, retries, fallbacks, drawing chains |
| 03 | `tools_and_tool_calling` | `@tool`, `bind_tools`, the manual tool loop, ToolMessage |
| 04 | `structured_output_and_retrievers` | pydantic parsing, custom retriever, RAG chain |
| 05 | `langgraph_hello` | State, nodes, edges, compile, invoke, stream modes |
| 06 | `langgraph_routing_and_loops` | conditional edges, write/critique loop, recursion limit |
| 07 | `langgraph_reducers_and_parallel` | reducers, fan-out/fan-in, `Send` map-reduce, `add_messages` |
| 08 | `langgraph_react_agent` | ReAct agent from scratch with `ToolNode`; vs `create_agent` |
| 09 | `langgraph_memory_and_time_travel` | checkpointers, threads, `get_state_history`, forking, `update_state` |
| 10 | `langgraph_human_in_the_loop` | `interrupt`, `Command(resume=)`, static breakpoints |
| 11 | `langgraph_debugging_toolkit` | debug/custom streams, retries, crash recovery, cheat sheet |
| 12 | `capstone_multi_agent` | supervisor, subgraphs, `Command(goto=)` |

## The app: LangGraph Playground
A chat app whose backend is a LangGraph agent (`app/agent.py`, lessons 08-10 combined), with a
FastAPI server (`app/server.py`) and a one-page UI (`app/static/index.html`, no build step).

```bash
uvicorn app.server:app --reload        # then open http://127.0.0.1:8000
```
* **Chat with memory:** each conversation is a `thread_id` saved by a checkpointer.
* **Live trace:** every node that runs appears as it happens (`stream_mode="updates"`).
* **Human approval:** `send_email` is "sensitive", so the graph pauses with `interrupt()` and the UI shows Approve / Deny.
* **Graph + thread state tabs:** the compiled graph drawn as ASCII, and the saved messages / next node.
* Runs offline with a rule-based demo model (try the sample chips). Set an API key in `.env` to use a real LLM.

Reading order: `app/agent.py` (the graph) -> `app/server.py` (streaming it) -> the UI. API tests: `pytest tests/test_app.py`.

## Debugging toggles
| How | What it gives you |
|-----|-------------------|
| `TRACE=1 python lessons/08_*.py` | live tree of every chain / LLM / tool call (`lab/debug.py::Tracer`) |
| `PAUSE=1 python lessons/05_*.py` | drops into `pdb` at marked spots; `p state`, `pp locals()`, `c` |
| VS Code F5 (`.vscode/launch.json`) | real breakpoints, step into LangChain source |
| `model.calls` on the fake model | exactly which messages the LLM received |
| LangSmith (online) | set `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY`; zero code changes |

## Using a real model
`cp .env.example .env`, fill one key, `pip install -e '.[anthropic]'` (or `.[openai]`). Lessons call
`get_chat_model(script=[...])`; with a key set, the script is ignored and the real model answers
(so outputs will differ, and a few lessons whose logic depends on scripted text, like 06's
`APPROVED` check, may behave differently, a good thing to observe).

## Exercises (do these!)
1. 01: add a second `{variable}` to the prompt; what error do you get if you forget to pass it?
2. 03: add a `get_time` tool and script a model reply that calls it.
3. 06: change `MAX_ROUNDS` to 1. Which branch of the router fires?
4. 07: delete the `operator.add` reducer in section 2. Read the error.
5. 08: script a tool call to a tool that raises. What does `ToolNode` do? (Hint: `handle_tool_errors`)
6. 10: add `interrupt()` before the writer in the capstone (12).
7. 12: replace the rule-based supervisor with an LLM + `with_structured_output`.

Run everything: `./run_all.sh --no-pause`, tests: `pytest -q`.
