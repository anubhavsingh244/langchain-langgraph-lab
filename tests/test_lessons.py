"""Smoke tests: every lesson must run end-to-end offline. If you edit a lesson and break it, this tells you.
Run:  pytest -q
"""
import glob
import os
import subprocess
import sys

import pytest

LESSONS = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "lessons", "*.py")))

@pytest.mark.parametrize("path", LESSONS, ids=[os.path.basename(p) for p in LESSONS])
def test_lesson_runs(path):
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "PAUSE")}
    r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]

def test_scripted_model_records_prompts():
    from lab import get_chat_model
    m = get_chat_model(script=["a", "b"])
    assert m.invoke("hi").content == "a"
    assert m.invoke("yo").content == "b"
    assert len(m.calls) == 2
