#!/usr/bin/env python3
"""How fast do the LLMs answer the checks of the rule editor?
Every model is tested without reasoning and with low reasoning.

    ./20_speed_test.py                          all models below, about 10 minutes
    ./20_speed_test.py --list                   the language models that the servers offer now (--all: everything)
    ./20_speed_test.py ufal:NAME einfra:NAME    only these; NAME@no, NAME@low, @medium, @high = only this reasoning

Every model gets the checks of pairs.jsonl with the prompt of the editor, one request at a time, without a cache.
The first requests are a warm-up and aren't counted. Several models run at the same time (AT_ONCE), but never the same
model twice. A run stops after --max-seconds. Failed requests are not in the times; only if the server answers "too
many requests", the check is asked again, and the waiting isn't counted.
It measures only the speed. The rules and the human verdicts in pairs.jsonl were written as a demo and aren't reliable,
so they don't show which judge is right. With pairs from real annotations, --agree adds the agreement with them.
Results: out/<time>/report.txt and answers.jsonl. The keys are from ../ai.ufal_key.txt and ../einfra_key.txt,
or $LLM_API_KEY and $E_INFRA_API_TOKEN.
"""
import argparse
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from llm_verifier import DEFAULT_PROMPT, THINKING_LEVELS, fill_prompt, parse_verdict, thinking_body

SERVERS = {   # name: (URL, variable with the key, file with the key)
    "ufal": (os.environ.get("UFAL_API_BASE") or "https://ai.ufal.mff.cuni.cz/api/v1", "LLM_API_KEY", "ai.ufal_key.txt"),
    "einfra": (os.environ.get("EINFRA_API_BASE") or "https://llm.ai.e-infra.cz/v1", "E_INFRA_API_TOKEN",
               "einfra_key.txt"),
}
MODELS = [    # the candidates, 1 Jan 2027; the slow ones first
    "einfra:kimi-k3.1-pro",
    "einfra:deepseek-v4.1-flash",
    "einfra:deepseek-v4.1-flash-thinking",
    "einfra:gemma4",
    "einfra:qwen3.8-flash-next",
    "einfra:qwen4.0-35b",
    "einfra:glm-5.4",
    "einfra:nemochonk-flash",
    "einfra:gpt-oss-120b",
    "ufal:LLM3.unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q8_K_XL",
    "ufal:MAC1.Inkling-2-Small-oQ4e",
]
# models that have only one of the two: gpt-oss always reasons, DeepSeek has two names
ONLY = {"gpt-oss": "low", "deepseek-v4.1-flash-thinking": "low", "deepseek-v4.1-flash": "no"}
# models at the same time. e-INFRA allows 4 requests in parallel for one key; at ufal they are on two computers
AT_ONCE = {"einfra": 3, "ufal": 2}
# left out by --list: not for text, or only a label of another model of the server
NOT_TEXT = re.compile(r"embed|rerank|whisper|canary|multilingual-e5|rag-test|openwebuidocs|vllm-sr|all-proxy", re.I)
LABELS = {"agentic", "auto-llm", "auto-llm-heuristic", "coder", "deepseek", "deepseek-thinking", "ergo", "glm", "kimi",
          "mini", "nrp", "thinker"}
PRINT = threading.Lock()


def log(msg):
    with PRINT:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def call(server, path, body=None, timeout=60):
    url, var, keyfile = SERVERS[server]
    key = os.environ.get(var) or (HERE.parent / keyfile).read_text().strip()
    req = urllib.request.Request(url + path, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
            return json.load(f)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}") from None


def expand(specs):
    """NAME without @: the runs without and with low reasoning"""
    out = []
    for s in specs:
        if "@" in s:
            out.append(s)
        else:
            only = next((v for k, v in ONLY.items() if k in s), None)
            out += [f"{s}@{only}"] if only else [f"{s}@no", f"{s}@low"]
    return list(dict.fromkeys(out))


def family(spec):
    return spec.rpartition("@")[0].removesuffix("-thinking")


def parse_model(spec):
    server, sep, name = spec.partition(":")
    if not sep or server not in SERVERS:
        sys.exit(f"{spec}: expected one of {', '.join(s + ':NAME' for s in SERVERS)}")
    name, sep, level = name.rpartition("@")
    if not sep:
        name, level = level, "no"
    if level not in THINKING_LEVELS:
        sys.exit(f"{spec}: the reasoning must be one of {', '.join(THINKING_LEVELS)}")
    return server, name, level


def reasoning_fields(level):
    """The ways to ask for this reasoning; not every server accepts the first one"""
    return [thinking_body(level), {"reasoning_effort": "none" if level == "no" else level}, {}]


def ask(spec, pair, timeout, fields):
    """One check: the verdict, seconds and the length of the answer, or the error."""
    server, name, level = parse_model(spec)
    body = {"model": name, "temperature": 0.0, "max_tokens": 4000, **fields, "messages": [
        {"role": "user", "content": fill_prompt(DEFAULT_PROMPT, pair["source"], pair["translation"], pair["rule"])}]}
    for attempt in range(20):
        t0 = time.perf_counter()
        try:
            answer = call(server, "/chat/completions", body, timeout)
            break
        except RuntimeError as e:
            if not str(e).startswith("HTTP 429") or attempt == 19:
                return {"verdict": "error", "error": str(e), "seconds": time.perf_counter() - t0}
            time.sleep(min(5, 1 + attempt))
        except (OSError, ValueError) as e:
            return {"verdict": "error", "error": str(e) or repr(e), "seconds": time.perf_counter() - t0}
    try:
        seconds = time.perf_counter() - t0
        msg = answer["choices"][0]["message"]
    except (LookupError, TypeError) as e:
        return {"verdict": "error", "error": f"unexpected answer: {e!r}", "seconds": seconds}
    text = msg.get("content") or ""
    out = {"verdict": parse_verdict(text)["verdict"], "seconds": seconds, "answer": text[-200:],
           "tokens": (answer.get("usage") or {}).get("completion_tokens"), "served": answer.get("model"),
           "waited": attempt, "reasoned": bool(msg.get("reasoning_content") or msg.get("reasoning") or "<think>" in text)}
    if out["verdict"] == "error":
        out["error"] = f"no pass or fail in the answer: {text[-100:]!r}"
    return out


def run_model(spec, pairs, args, save):
    log(f"{spec}: warm-up")
    for fields in reasoning_fields(parse_model(spec)[2]):
        w = ask(spec, pairs[0], args.timeout, fields)
        if not w.get("error", "").startswith(("HTTP 400", "HTTP 422")):
            break
        log(f"{spec}: refused {json.dumps(fields)}: {w['error'][:150]}")
    if "error" in w:
        log(f"{spec}: warm-up failed: {w['error']}")
    for p in pairs[1:args.warmup]:
        ask(spec, p, args.timeout, fields)
    start, failed_in_row, n = time.time(), 0, 0
    for i, p in enumerate(pairs):
        if time.time() - start > args.max_seconds:
            log(f"{spec}: stopped after {args.max_seconds:.0f} s")
            break
        a = ask(spec, p, args.timeout, fields)
        save({"model": spec, "pair": i, "fields": fields, **a})
        n += 1
        failed_in_row = failed_in_row + 1 if "error" in a else 0
        if failed_in_row == 3:
            log(f"{spec}: given up after 3 errors in a row: {a['error']}")
            break
    log(f"{spec}: {n}/{len(pairs)} checks in {time.time() - start:.0f} s")


def by_translation(pairs, good):
    """{translation: (human verdict, verdict of the LLM)}, only translations with all rules answered.
    A translation passes if it passes all its rules."""
    found = {}
    for i, a in good.items():
        found.setdefault((pairs[i]["span"], pairs[i]["system"]), []).append((pairs[i], a["verdict"]))
    return {k: (v[0][0]["human"], "fail" if any(x == "fail" for _, x in v) else "pass")
            for k, v in found.items() if len(v) == v[0][0]["n_rules"]}


def reasoning_table(specs, pairs, good, agree):
    lines = []
    for off in specs:
        for low in specs:
            if family(off) != family(low) or not off.endswith("@no") or low.endswith("@no"):
                continue
            a, b = by_translation(pairs, good[off]), by_translation(pairs, good[low])
            both, checks = a.keys() & b.keys(), good[off].keys() & good[low].keys()
            if not both:
                continue
            ok = lambda v: v[0] == v[1]   # noqa: E731
            med = lambda g: statistics.median(g[i]["seconds"] for i in checks)   # noqa: E731
            n = len(both)
            same = sum(good[off][i]["verdict"] == good[low][i]["verdict"] for i in checks)
            line = f"{low:<52} {med(good[off]):7.2f} {med(good[low]):7.2f} {f'{same}/{len(checks)}':>13}"
            if agree:
                line += (f" {f'{sum(ok(a[k]) for k in both)}/{n}':>8} {f'{sum(ok(b[k]) for k in both)}/{n}':>8} "
                         f"{sum(ok(b[k]) and not ok(a[k]) for k in both):6d} "
                         f"{sum(ok(a[k]) and not ok(b[k]) for k in both):6d}")
            lines.append(line)
    if not lines:
        return []
    head = f"{'model':<52} {'sec off':>7} {'sec on':>7} {'same verdicts':>13}"
    return ["", "Without reasoning (off) and with it (on), only the checks that both runs answered",
            head + (f" {'agr. off':>8} {'agr. on':>8} {'fixed':>6} {'broken':>6}" if agree else ""), *lines,
            *(["fixed, broken = translations that only the run with, without reasoning got right"] if agree else [])]


def report(specs, pairs, answers, agree):
    lines = [f"{'model':<52} {'checks':>6} {'errors':>6} {'median':>7} {'mean':>6} {'p90':>6} {'max':>6} {'tokens':>6}"
             + (f"  {'agree':>7} {'false pass':>10} {'false fail':>10}" if agree else "")]
    good = {s: {a["pair"]: a for a in answers if a["model"] == s and "error" not in a} for s in specs}
    notes = []
    for s in specs:
        errors = [a["error"] for a in answers if a["model"] == s and "error" in a]
        if not good[s]:
            lines.append(f"{s:<52} {0:6d} {len(errors):6d}   no answers")
        else:
            sec = sorted(a["seconds"] for a in good[s].values())
            tok = [a["tokens"] for a in good[s].values() if a["tokens"] is not None]
            right = fpass = ffail = 0
            for human, llm in by_translation(pairs, good[s]).values():
                right += llm == human
                fpass += llm == "pass" != human
                ffail += llm == "fail" != human
            lines.append(f"{s:<52} {len(sec):6d} {len(errors):6d} {statistics.median(sec):7.2f} "
                         f"{statistics.mean(sec):6.2f} {sec[int(0.9 * (len(sec) - 1) + 0.5)]:6.2f} {sec[-1]:6.2f} "
                         f"{statistics.mean(tok) if tok else float('nan'):6.0f}"
                         + (f"  {f'{right}/{right + fpass + ffail}':>7} {fpass:10d} {ffail:10d}" if agree else ""))
            if parse_model(s)[2] == "no" and any(a["reasoned"] for a in good[s].values()):
                notes.append(f"{s}: reasons although it should be off")
            n_reasoned = sum(a["reasoned"] for a in good[s].values())
            if parse_model(s)[2] != "no" and n_reasoned < len(sec):
                notes.append(f"{s}: reasoned in {n_reasoned} of {len(sec)} checks")
            waited = sum(a["waited"] > 0 for a in good[s].values())
            if waited:
                notes.append(f"{s}: {waited} checks had to wait, too many requests for this key")
            fields = next(iter(good[s].values()))["fields"]
            if fields != thinking_body(parse_model(s)[2]):
                notes.append(f"{s}: reasoning set by {json.dumps(fields)}, the server refused the usual way")
            served = {a["served"] for a in good[s].values()} - {None, parse_model(s)[1]}
            if served:
                notes.append(f"{s}: the server says the model is {', '.join(sorted(served))}")
        if errors:
            notes.append(f"{s}: last error: {errors[-1]}")
    ok = [s for s in specs if good[s]]
    common = set.intersection(*(set(good[s]) for s in ok)) if ok else set()
    if len(ok) > 1 and common and any(len(good[s]) > len(common) for s in ok):
        lines += ["", f"median seconds on the {len(common)} checks that all these models answered:"]
        lines += [f"  {statistics.median(good[s][i]['seconds'] for i in common):6.2f}  {s}" for s in ok]
    lines += reasoning_table(specs, pairs, good, agree)
    lines += ["", "seconds per check, one request at a time, with network and queueing; tokens = mean length of the answer",
              *["agree = translations with the same verdict as the person, the confirmed harmful ones (fail) included"][:agree]]
    return "\n".join(lines + ([""] + notes if notes else []))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", default=MODELS, metavar="SERVER:NAME[@REASONING]")
    p.add_argument("--list", action="store_true", help="show the models that the servers offer now")
    p.add_argument("--all", action="store_true", help="with --list: also embeddings, speech, labels of other models")
    p.add_argument("--agree", action="store_true", help="also the agreement with the human verdicts of pairs.jsonl")
    p.add_argument("--out", default=HERE / "out", help="directory for the results (default: out)")
    p.add_argument("--max-seconds", type=float, default=400, help="per run (default: %(default)s)")
    p.add_argument("--warmup", type=int, default=2, help="requests before the measuring (default: %(default)s)")
    p.add_argument("--timeout", type=float, default=60, help="of one request (default: %(default)s)")
    args = p.parse_args()
    if args.list:
        for s in SERVERS:
            try:
                names = sorted(m["id"] for m in call(s, "/models")["data"])
                print("\n".join(f"{s}:{n}" for n in names if args.all or not (NOT_TEXT.search(n) or n in LABELS)))
            except (OSError, ValueError, LookupError, RuntimeError) as e:
                print(f"{s}: {e}", file=sys.stderr)
        return
    specs = expand(args.models)
    queues = {}    # {server: [runs of one model]}
    for s in specs:
        groups = queues.setdefault(parse_model(s)[0], {})
        groups.setdefault(family(s), []).append(s)
    queues = {server: list(groups.values()) for server, groups in queues.items()}
    pairs = [json.loads(line) for line in open(HERE / "pairs.jsonl", encoding="utf-8")]
    out = Path(args.out) / time.strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    answers = []
    with open(out / "answers.jsonl", "w", encoding="utf-8") as f:
        def save(a):
            with PRINT:
                answers.append(a)
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
                f.flush()

        def worker(queue):
            while True:
                with PRINT:
                    if not queue:
                        return
                    runs = queue.pop(0)
                for m in runs:
                    run_model(m, pairs, args, save)

        threads = [threading.Thread(target=worker, args=(q,), daemon=True)
                   for server, q in queues.items() for _ in range(AT_ONCE[server])]
        for t in threads:
            t.start()
        try:
            for t in threads:
                t.join()
        except KeyboardInterrupt:
            log("interrupted, the report is from what is finished")
        with PRINT:
            text = report(specs, pairs, list(answers), args.agree)
    print(f"\n{text}\n\n{out}", flush=True)
    if not (out / "answers.jsonl").exists():    # somebody deleted the directory during the run
        out.mkdir(parents=True, exist_ok=True)
        (out / "answers.jsonl").write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers),
                                           encoding="utf-8")
    (out / "report.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
