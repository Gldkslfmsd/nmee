#!/usr/bin/env python3
"""Ask the e-INFRA API which model is behind a short name (GLM, Kimi): the names are aliases that can change.

    python3 log_model.py GLM
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llm_backend

name = sys.argv[1]
alias, extra = llm_backend.EINFRA_MODELS.get(name, (name, {}))
line = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "name": name, "alias": alias}


def call(path, body=None):
    req = urllib.request.Request(
        (os.environ.get("LLM_API_BASE") or llm_backend.EINFRA_URL).rstrip("/") + "/" + path, data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['E_INFRA_API_TOKEN']}"})
    with urllib.request.urlopen(req, timeout=120) as f:
        return json.load(f)


try:
    answer = call("chat/completions", {"model": alias, "max_tokens": 5, **extra,
                                       "messages": [{"role": "user", "content": "Hi"}]})
    line["served"] = answer.get("model")
    line["available"] = sorted(m["id"] for m in call("models")["data"])
except Exception as e:  # only a note for the log, the run itself reports its own errors
    line["error"] = str(e)
print(json.dumps(line))
