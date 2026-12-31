#!/usr/bin/env python3
"""Test all models of the e-INFRA API on the 100 random en-cs segments, and print the comparison with Kimi.

    qsubmit "./21_run_all_cs-random.py" --jobname cs-random
    ./21_run_all_cs-random.py --list        only show which models would run
    ./21_run_all_cs-random.py --skip glm-5  leave out also these models

1. asks the API for its models; leaves out those that are not for text (embeddings, speech, ...), labels of other
   models (LABELS below), and Kimi K3 and Gemma4, which have results from October (--again: run them, too)
2. tries every model on a few requests, so that a broken one doesn't block the rest
3. runs the working models with 20_run.sh, one after another, 4 parallel requests (the limit of the API)
4. runs 41_analyze_cs-random.py, the table is also in out/cs-random.txt

The key is from E_INFRA_API_TOKEN or ../einfra_key.txt. Safe to run again: finished segments are skipped.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

import common as c

sys.path.insert(0, str(c.HERE.parent))
import llm_backend

PARALLEL = "4"
NOT_TEXT = re.compile(r"embed|rerank|whisper|tts|speech|audio|transcri|image|diffusion|flux|guard|moderation|ocr"
                      r"|\bbge\b|\be5\b", re.I)
# Convenience labels of the API for its other models. The API doesn't tell which model is behind them: it returns
# the label. Guessed from the names, 31 Dec 2026.
LABELS = {"agentic", "auto-llm", "auto-llm-heuristic", "coder", "deepseek", "deepseek-thinking", "ergo", "glm", "kimi",
          "mini", "nrp", "thinker"}
OCTOBER = {"kimi-k3", "gemma4"}
BASE = (os.environ.get("LLM_API_BASE") or llm_backend.EINFRA_URL).rstrip("/")
LOW = {"reasoning_effort": "low"}       # as for Kimi and GLM: else the reasoning can use up the whole answer


def call(path, body=None):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['E_INFRA_API_TOKEN']}"})
    with urllib.request.urlopen(req, timeout=120) as f:
        return json.load(f)


def probe(model, extras):
    """(the model behind the name, the first of extras that the API accepts), or (None, the error)"""
    error = None
    for extra in extras:
        try:
            answer = call("/chat/completions", {"model": model, "max_tokens": 20, **extra,
                                                "messages": [{"role": "user", "content": "Hi"}]})
            answer["choices"][0]["message"]
            return answer.get("model") or model, extra
        except urllib.error.HTTPError as e:
            error = f"HTTP {e.code}: {e.read().decode(errors='replace')[:150]}"
            if e.code not in (400, 422):
                break
        except (OSError, ValueError, LookupError, TypeError) as e:
            error = repr(e)
            break
    return None, error


def finished(run, segments):
    return len(segments) - len(c.missing(run, segments))


def trial(name, env):
    """Can the model answer the real requests? The first 100 segments, at most 15 minutes."""
    out = c.OUT / "trial" / f"{name.replace('/', '_')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run([sys.executable, "../40_find_harmful_errors.py", "--backend", "einfra", "--model", name,
                        "--input", str(c.INPUT_CS_RANDOM), "--output", str(out), "--limit", "100",
                        "--show", "canary_asr", "canary_cs", "gold_transcript",
                        "--annotate", "canary_asr", "canary_cs",
                        "--group-size", "100", "--batch-size", PARALLEL], cwd=c.HERE, env=env, timeout=900)
    except subprocess.TimeoutExpired:
        print("the trial took too long", flush=True)
    return finished(out, c.read_jsonl(c.INPUT_CS_RANDOM)[:100])


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--list", action="store_true", help="only show the models")
ap.add_argument("--again", action="store_true", help="run also Kimi K3 and Gemma4 again")
ap.add_argument("--skip", nargs="+", default=[], metavar="MODEL", help="leave out also these models")
args = ap.parse_args()

if not os.environ.get("E_INFRA_API_TOKEN"):
    key = c.HERE.parent / "einfra_key.txt"
    if not key.exists() or not key.read_text().strip():
        sys.exit("set E_INFRA_API_TOKEN, or put the key in ../einfra_key.txt")
    os.environ["E_INFRA_API_TOKEN"] = key.read_text().strip()

try:
    offered = sorted(m["id"] for m in call("/models")["data"])
except (OSError, ValueError, LookupError, TypeError) as e:
    sys.exit(f"can't get the list of models from {BASE}/models: {e}")

short = {alias: name for name, (alias, _) in llm_backend.EINFRA_MODELS.items()}
chosen, skipped, seen = [], [], {}
for model in offered:
    name = short.get(model, model)
    if NOT_TEXT.search(model):
        skipped.append((name, "not a text model"))
        continue
    if model in LABELS:
        skipped.append((model, "a label of another model"))
        continue
    if model in OCTOBER and not args.again:
        skipped.append((name, "has results from October"))
        continue
    if {model, name} & set(args.skip):
        skipped.append((name, "--skip"))
        continue
    extras = [llm_backend.EINFRA_MODELS[name][1]] if model in short else [LOW, {}]
    served, extra = probe(model, extras)
    if served is None:
        skipped.append((name, extra))
    elif served in seen:
        skipped.append((name, f"the same model as {seen[served]}"))
    else:
        seen[served] = name
        chosen.append((name, served, {} if model in short else extra))


def summary():
    print("\nMODELS TO RUN")
    for name, served, extra in chosen:
        print(f"  {name}  (served: {served}{', ' + json.dumps(extra) if extra else ''})")
    print("LEFT OUT")
    for name, why in skipped:
        print(f"  {name}: {why}")
    print(flush=True)


summary()
if args.list:
    sys.exit()

c.OUT.mkdir(exist_ok=True)
if not c.INPUT_CS_RANDOM.exists():
    subprocess.run([sys.executable, "11_make_input_cs-random.py"], cwd=c.HERE, check=True)
segments = c.read_jsonl(c.INPUT_CS_RANDOM)

status = []
for i, (name, served, extra) in enumerate(chosen, 1):
    print(f"\n##### {i}/{len(chosen)} {name}", flush=True)
    env = {**os.environ, "BACKEND": "einfra", "BATCH": PARALLEL, "ROUNDS": "3",
           "LLM_EXTRA_BODY": json.dumps(extra)}
    run = c.OUT / f"{name.replace('/', '_')}_cs-random.jsonl"
    n = finished(run, segments)
    if n < len(segments):
        if n == 0 and trial(name, env) == 0:
            status.append(f"{name}: FAILED, no usable answer in the trial")
            continue
        subprocess.run(["./20_run.sh", "cs-random", name], cwd=c.HERE, env=env)
        n = finished(run, segments)
    status.append(f"{name}: {n}/{len(segments)} segments" + ("" if n == len(segments) else ", INCOMPLETE"))

summary()
print("RESULTS\n  " + "\n  ".join(status) + "\n", flush=True)
p = subprocess.run([sys.executable, "41_analyze_cs-random.py"], cwd=c.HERE, stdout=subprocess.PIPE, text=True)
(c.OUT / "cs-random.txt").write_text(p.stdout, encoding="utf-8")
print(p.stdout)
sys.exit(p.returncode)
