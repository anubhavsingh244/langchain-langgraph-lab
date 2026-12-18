"""
Debugging helpers used across the lessons.

Three tools, from lightest to heaviest:
  1. `show(label, obj)`   - labelled pretty print so output is easy to scan.
  2. `Tracer`             - a LangChain *callback handler*: prints every chain / LLM / tool
                            start+end, indented by nesting depth. Attach with
                            `chain.invoke(x, config=trace_config())`. Works for LangGraph too,
                            because graphs are Runnables.
  3. `pause()`            - drops you into pdb (`breakpoint()`) when PAUSE=1.
                            In pdb try:  p state   /  pp locals()  /  c (continue)  /  q
"""
from __future__ import annotations

import os
import pprint
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n  {title}\n" + "=" * 78)


def show(label: str, obj: Any = None) -> None:
    """Print `label` and (optionally) a pretty-printed object beneath it."""
    if obj is None:
        print(f"-- {label}")
    else:
        print(f"-- {label}:")
        text = obj if isinstance(obj, str) else pprint.pformat(obj, width=100, compact=True)
        print("   " + text.replace("\n", "\n   "))


def pause(why: str = "") -> None:
    """Stop in the debugger if PAUSE=1. Otherwise a no-op, so lessons run unattended."""
    if os.getenv("PAUSE") == "1":
        print(f"[pause] {why}  (inspect with `p var`, continue with `c`)")
        breakpoint()  # noqa: T100


class Tracer(BaseCallbackHandler):
    """Prints a live tree of everything LangChain / LangGraph runs.

    Callbacks are LangChain's observability hook: every Runnable reports
    on_*_start / on_*_end / on_*_error events to any handler in `config["callbacks"]`.
    LangSmith tracing is built on exactly this mechanism.
    """

    def __init__(self) -> None:
        self.depth: dict[UUID, int] = {}
        self.t0: dict[UUID, float] = {}

    def _enter(self, run_id: UUID, parent: UUID | None) -> int:
        d = self.depth.get(parent, -1) + 1 if parent else 0
        self.depth[run_id] = d
        self.t0[run_id] = time.perf_counter()
        return d

    def _log(self, run_id: UUID, text: str) -> None:
        print("   " + "  " * self.depth.get(run_id, 0) + text)

    def _ms(self, run_id: UUID) -> str:
        return f"{(time.perf_counter() - self.t0.get(run_id, time.perf_counter())) * 1000:.1f}ms"

    @staticmethod
    def _short(x: Any, n: int = 90) -> str:
        s = repr(x).replace("\n", " ")
        return s if len(s) <= n else s[: n - 3] + "..."

    # -- chains (prompts, parsers, lambdas, LangGraph nodes, whole graphs ...) ----------
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, name=None, **kw):
        self._enter(run_id, parent_run_id)
        label = name or (serialized or {}).get("name") or "chain"
        self._log(run_id, f"▶ {label}  in={self._short(inputs)}")

    def on_chain_end(self, outputs, *, run_id, **kw):
        self._log(run_id, f"◀ done ({self._ms(run_id)})  out={self._short(outputs)}")

    def on_chain_error(self, error, *, run_id, **kw):
        self._log(run_id, f"✖ chain error: {error!r}")

    # -- LLM calls ----------------------------------------------------------------------
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kw):
        self._enter(run_id, parent_run_id)
        last = messages[0][-1] if messages and messages[0] else None
        self._log(run_id, f"🤖 LLM call ({len(messages[0])} msgs) last={self._short(getattr(last, 'content', last))}")

    def on_llm_end(self, response, *, run_id, **kw):
        msg = response.generations[0][0].message
        extra = f" tool_calls={[c['name'] for c in msg.tool_calls]}" if getattr(msg, "tool_calls", None) else ""
        self._log(run_id, f"🤖 reply ({self._ms(run_id)}): {self._short(msg.content)}{extra}")

    # -- tools --------------------------------------------------------------------------
    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, **kw):
        self._enter(run_id, parent_run_id)
        self._log(run_id, f"🔧 tool {serialized.get('name')} args={self._short(input_str)}")

    def on_tool_end(self, output, *, run_id, **kw):
        self._log(run_id, f"🔧 result: {self._short(getattr(output, 'content', output))}")

    def on_tool_error(self, error, *, run_id, **kw):
        self._log(run_id, f"✖ tool error: {error!r}")


def trace_config(**extra: Any) -> dict:
    """A RunnableConfig that attaches the Tracer. Usage: chain.invoke(x, config=trace_config())"""
    cfg = {"callbacks": [Tracer()]}
    cfg.update(extra)
    return cfg


def maybe_trace(**extra: Any) -> dict:
    """Like trace_config, but only when TRACE=1. Lets lessons stay quiet by default."""
    return trace_config(**extra) if os.getenv("TRACE") == "1" else dict(extra)
