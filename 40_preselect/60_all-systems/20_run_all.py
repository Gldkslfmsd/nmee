#!/usr/bin/env python3
"""Preselect harmful errors in all systems by one LLM (kimi-k3.1-pro, e-INFRA API).

    ./20_run_all.py --status          only show what is finished
    ./20_run_all.py                   run everything that isn't finished
    ./20_run_all.py --group 1         only the representative systems, about 16 hours. The groups are in common.py
    ./20_run_all.py --lang cs         only one language
    ./20_run_all.py --limit 100       a trial with 100 segments of each system, into llm-outputs/trial

On the cluster:  qsubmit "./20_run_all.py" --jobname kimi-all

One system after another, 4 parallel requests (--batch-size): the limit of the API, so don't run it twice at once.
Safe to interrupt and run again: finished segments are skipped, failed ones are repeated.
The key is from E_INFRA_API_TOKEN or ../einfra_key.txt.
"""
import argparse
import os
import subprocess
import sys
import time

import common as c

ROUNDS = 5


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--status", action="store_true", help="only show what is finished")
ap.add_argument("--lang", nargs="+", choices=c.LANGS, default=c.LANGS)
ap.add_argument("--group", nargs="+", choices=c.GROUPS, help="only these groups of systems, see common.py")
ap.add_argument("--limit", type=int, help="only the first N segments of each system, into llm-outputs/trial")
ap.add_argument("--batch-size", type=int, default=4, choices=range(1, 5), metavar="N",
                help="parallel requests, 1 to 4 (the limit of the API). It can be changed when continuing")
ap.add_argument("--backend", default="einfra", help="dummy: a test without the API")
args = ap.parse_args()

runs = [(lang, s) for lang, s in c.runs(args.group) if lang in args.lang]
if not all(c.input_path(*r).exists() for r in runs):
    subprocess.run([sys.executable, "10_make_input.py"], cwd=c.HERE, check=True)
if args.limit:
    c.OUT = c.OUT / "trial"


def status():
    total = [0, 0]
    for lang, s in runs:
        n, m = c.progress(lang, s)
        total = [total[0] + n, total[1] + m]
        print(f"  {lang}  {s:30} {n:5}/{m}" + ("" if n == m else "   not finished"))
    print(f"  all: {total[0]}/{total[1]} segments", flush=True)
    return total[0] == total[1]


if args.status:
    status()
    sys.exit()

env = {**os.environ, "LLM_EXTRA_BODY": '{"reasoning_effort": "low"}'}     # as in ../50_kimi-vs-others
if args.backend == "einfra" and not env.get("E_INFRA_API_TOKEN"):
    key = c.HERE.parent / "einfra_key.txt"
    if not key.exists() or not key.read_text().strip():
        sys.exit("set E_INFRA_API_TOKEN, or put the key in ../einfra_key.txt")
    env["E_INFRA_API_TOKEN"] = key.read_text().strip()
c.OUT.mkdir(parents=True, exist_ok=True)
if args.backend == "einfra":       # which model answers under this name
    with open(c.OUT / "models.jsonl", "a", encoding="utf-8") as f:
        subprocess.run([sys.executable, "../50_kimi-vs-others/log_model.py", c.MODEL], cwd=c.HERE, env=env, stdout=f)

in_vain = 0
for i, (lang, s) in enumerate(runs, 1):
    out = c.output_path(lang, s)
    out.parent.mkdir(parents=True, exist_ok=True)
    n, m = c.progress(lang, s)
    if args.limit:                 # a segment without a translation isn't sent to the LLM
        m = sum(bool(r["text"][c.TRANSLATION].strip()) for r in list(c.read_jsonl(c.input_path(lang, s)))[:args.limit])
    start = n
    for _ in range(ROUNDS):
        if n >= m:
            break
        log(f"run {i}/{len(runs)}: {lang} {s}, {n}/{m} segments finished")
        p = subprocess.run([sys.executable, "../40_find_harmful_errors.py", "--backend", args.backend,
                            "--model", c.MODEL, "--input", str(c.input_path(lang, s)), "--output", str(out),
                            "--resume", "--show", c.GOLD, c.TRANSLATION, "--annotate", c.TRANSLATION,
                            "--group-size", "100", "--batch-size", str(args.batch_size),
                            *(["--limit", str(args.limit)] if args.limit else [])], cwd=c.HERE, env=env)
        before, n = n, c.progress(lang, s)[0]
        if p.returncode or args.limit:
            break
        if n < m:
            time.sleep(20 if n > before else 120)
    log(f"run {i}/{len(runs)}: {lang} {s}, {n}/{m} segments finished" + ("" if n >= m else ", INCOMPLETE"))
    in_vain = in_vain + 1 if n < m and n == start else 0
    if in_vain == 2:
        sys.exit("two systems without any new segment: the API doesn't work, run this again later")

if not args.limit:
    print("\nRESULTS")
    if not status():
        sys.exit("not everything is finished, run this again")
    subprocess.run([sys.executable, "30_check.py"], cwd=c.HERE, check=True)
