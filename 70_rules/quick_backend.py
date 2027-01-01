"""The LLM backend for rules_server.py: somebody is waiting for the answer, so a stuck request is soon sent again.

Most answers come within a second, but now and then a request gets stuck at the server for minutes. llm_backend waits
120 s before it tries again, which is right for long batch jobs, not here. Here the first try gets a few seconds and
every other one twice as much, so a model that is really slow is answered too. The stuck request is closed first:
there are never more requests at the same time than --parallel.
"""
import http.client
import json
import random
import sys
import time
import urllib.error
import urllib.request

import llm_backend

FIRST = 5             # seconds for the first try without reasoning
FIRST_REASONING = 40  # and with reasoning, or if it isn't known
LONGEST = 120         # seconds for one try
TOTAL = 240           # no new try after this time
PAUSE = 5             # the longest pause if the server says "too many requests"
ERRORS = 3            # tries that end with an error


def get_backend(cfg):
    backend = llm_backend.get_backend(cfg)
    if hasattr(backend, "_one"):
        backend._one = lambda chat, schema: ask(backend, chat)
    return backend


def ask(backend, chat):
    """The answer, or None and a warning that llm_verifier shows to the user"""
    body = {"model": backend.model, "messages": chat, "temperature": backend.cfg.temperature,
            "max_tokens": backend.cfg.max_new_tokens, **backend.extra}
    headers = {"Content-Type": "application/json"}
    if backend.key:
        headers["Authorization"] = f"Bearer {backend.key}"
    off = backend.extra.get("chat_template_kwargs", {}).get("enable_thinking") is False
    timeout, start, errors, busy, last = FIRST if off else FIRST_REASONING, time.monotonic(), 0, 0, None
    while errors < ERRORS and time.monotonic() - start < TOTAL:
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(backend.url, data=json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as f:
                return json.load(f)["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            last = f"{e}: {e.read().decode(errors='replace')[:200]}"
            if e.code in (429, 503):
                busy += 1
                pause = min(PAUSE, 2 ** (busy - 1)) * (0.5 + random.random() / 2)
                note(f"HTTP {e.code}, the server is busy or limits the requests; again in {pause:.1f} s")
                time.sleep(pause)
                continue
            if e.code in (400, 401, 403, 404, 405):
                break    # the same again
        except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError) as e:
            last = str(e) or repr(e)
            if "timed out" in last:
                note(f"no answer in {time.monotonic() - t0:.0f} s, asking again")
                timeout = min(LONGEST, 2 * timeout)
                continue
        errors += 1
        time.sleep(errors)
    print(f"WARNING: request failed: {last}", file=sys.stderr)
    return None


def note(text):
    print(f"note: AI judge: {text}", file=sys.stderr, flush=True)
