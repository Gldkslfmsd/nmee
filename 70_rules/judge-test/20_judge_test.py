#!/usr/bin/env python3
"""Which LLM of ai.ufal is the best AI judge? Compares their verdicts with the person's, on testset.jsonl.

    ./20_judge_test.py                 all models below, without reasoning and then with low reasoning
    ./20_judge_test.py --quick         only without reasoning
    ./20_judge_test.py NAME[@no|@low]  only these models
    ./20_judge_test.py --list          the models that ai.ufal offers now
    ./20_judge_test.py --report        only the report, from the answers so far

All answers are kept in out/answers.jsonl, so after Ctrl-C or with a larger test set it only asks what is missing.
Results: out/report.txt and out/wrong.tsv, every translation that some model judged differently than the person.
The key is ../ai.ufal_key.txt or $LLM_API_KEY. The prompt is that of the editor.
"""
import argparse
import importlib.util
import json
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec_ = importlib.util.spec_from_file_location("speed_test", HERE.parent / "speed-test" / "20_speed_test.py")
speed = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(speed)
log = speed.log

MODELS = {   # the models of ai.ufal on 1 Jan 2027 and the reasoning to test
    "LLM3.unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q8_K_XL": ("no", "low"),
    "LLM3.unsloth/gpt-oss-120b-GGUF:UD-Q8_K_XL": ("low",),    # can't be switched off
    "LLM3.unsloth/Llama-3.3-70B-Instruct-GGUF:UD-Q6_K_XL": ("no",),   # these can't reason
    "LLM3.unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF:IQ4_XS": ("no",),
    "LLM6-2xRTX5000.gemma3:12b-it-qat": ("no",),
    "MAC1.Inkling-2-Small-oQ4e": ("no", "low"),
}
OUT = HERE / "out"


def computer(spec):
    """The models of one computer are tested one after another, so that it doesn't have to load them again and again."""
    return spec.split(".")[0]


def check_key(source, translation, rule):
    return json.dumps([source, translation, rule], ensure_ascii=False)


def run(spec, checks, have, save, args):
    todo = [c for c in checks if (spec, check_key(*c)) not in have]
    if not todo:
        log(f"{spec}: all {len(checks)} checks are done already")
        return
    pairs = [dict(zip(("source", "translation", "rule"), c)) for c in todo]
    log(f"{spec}: {len(todo)} checks; loading the model")
    for fields in speed.reasoning_fields(spec.rpartition("@")[2]):
        first = speed.ask("ufal:" + spec, pairs[0], 300, fields)    # the model may have to be loaded
        if not first.get("error", "").startswith(("HTTP 400", "HTTP 422")):
            break
        log(f"{spec}: refused {json.dumps(fields)}: {first['error'][:150]}")
    if "error" in first and not first["error"].startswith("no pass or fail"):
        log(f"{spec}: SKIPPED, {first['error']}")
        return
    start, state, lock = time.time(), {"done": 0, "failed": 0, "row": 0}, threading.Lock()

    def one(pair):
        if state["row"] >= 5:
            return
        for attempt in range(3):
            a = speed.ask("ufal:" + spec, pair, args.timeout, fields)
            if "error" not in a or a["error"].startswith("no pass or fail"):   # a useless answer counts as wrong
                break
            time.sleep(2 * attempt)
        else:
            with lock:
                state["failed"] += 1
                state["row"] += 1
                state["error"] = a["error"]
            return
        save({"model": spec, "check": check_key(pair["source"], pair["translation"], pair["rule"]), "fields": fields, **a})
        with lock:
            state["row"] = 0
            state["done"] += 1
            if state["done"] % 50 == 0:
                left = (time.time() - start) / state["done"] * (len(todo) - state["done"])
                log(f"{spec}: {state['done']}/{len(todo)}, about {left / 60:.1f} minutes left")

    with ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(one, pairs))
    log(f"{spec}: {state['done']}/{len(todo)} checks in {time.time() - start:.0f} s"
        + (f", {state['failed']} FAILED, last error: {state['error']}" if state["failed"] else ""))


def interval(groups):
    """95% bootstrap interval of the accuracy. It draws whole items, as the translations of one item are similar."""
    rng, xs = random.Random(1), []
    for _ in range(2000):
        g = rng.choices(groups, k=len(groups))
        xs.append(sum(map(sum, g)) / sum(map(len, g)))
    xs.sort()
    return f"{100 * xs[50]:.0f}-{100 * xs[1949]:.0f}"


def report(specs, tests, answers):
    rows, notes, verdicts = [], [], {}
    for s in specs:
        v = {}
        for n, t in enumerate(tests):
            a = [answers.get((s, check_key(t["source"], t["translation"], r))) for r in t["rules"]]
            if None not in a:
                vs = [x["verdict"] for x in a]
                v[n] = "fail" if "fail" in vs else "error" if "error" in vs else "pass"
        verdicts[s] = v
        if len(v) < len(tests):
            notes.append(f"{s}: not finished, {len(v)} of {len(tests)} translations, so it isn't in the table")
            continue
        groups = {}
        for n, t in enumerate(tests):
            groups.setdefault(t["item"], []).append(v[n] == t["human"])
        used = [answers[s, check_key(t["source"], t["translation"], r)] for t in tests for r in t["rules"]]
        count = lambda llm, human: sum(v[n] == llm and t["human"] == human for n, t in enumerate(tests))   # noqa: E731
        right = sum(map(sum, groups.values()))
        rows.append((right, f"{s:<62} {100 * right / len(tests):6.1f}% {interval(list(groups.values())):>7} "
                            f"{count('pass', 'fail'):8d} {count('fail', 'pass'):8d} "
                            f"{sum(x == 'error' for x in v.values()):6d} "
                            f"{f'{sum(map(all, groups.values()))}/{len(groups)}':>9} "
                            f"{statistics.median(a['seconds'] for a in used):7.2f}"))
        reasoned = sum(bool(a.get("reasoned")) for a in used)
        if s.endswith("@no") and reasoned:
            notes.append(f"{s}: reasoned in {reasoned} of {len(used)} checks although it should be off")
        if not s.endswith("@no") and reasoned < len(used):
            notes.append(f"{s}: reasoning seen in {reasoned} of {len(used)} checks")
    fails = sum(t["human"] == "fail" for t in tests)
    lines = [f"{len({t['item'] for t in tests})} items, {len(tests)} translations: {fails} fail, {len(tests) - fails} pass "
             f"(always the more frequent verdict: {100 * max(fails, len(tests) - fails) / len(tests):.1f}%)", "",
             f"{'model@reasoning':<62} {'correct':>7} {'95%':>7} {'missed':>8} {'false':>8} {'no':>6} {'items':>9} {'sec. per':>8}",
             f"{'':<62} {'':>7} {'':>7} {'harm':>8} {'alarm':>8} {'answer':>6} {'all right':>9} {'check':>8}",
             *[r for _, r in sorted(rows, key=lambda r: -r[0])], "",
             "correct = the same verdict of a translation (fail if it breaks any rule) as the person's",
             "missed harm = the person says fail, the model pass; false alarm = the other way round",
             "items all right = the model is correct for all translations of the item, as needed to finish it in the editor",
             "95% = interval of correct; with few items it is wide, and small differences between models mean nothing", "",
             "The rules were edited until this judge agreed with the person: "
             + ", ".join(sorted({str(t["written_with"]) for t in tests})) + ".",
             "So that model would be 100% correct here by construction, it can't be compared on this test set,",
             "and models that behave like it have an advantage."]
    with open(OUT / "wrong.tsv", "w", encoding="utf-8") as f:
        done = [s for s in specs if len(verdicts[s]) == len(tests)]
        f.write("\t".join(["wrong models", "person", "item", "span", "rules", "source", "translation", *done]) + "\n")
        table = []
        for n, t in enumerate(tests):
            bad = sum(verdicts[s][n] != t["human"] for s in done)
            if bad:
                table.append([bad, t["human"], t["item"], t["span"], " | ".join(t["rules"]), t["source"],
                              t["translation"], *[verdicts[s][n] for s in done]])
        for r in sorted(table, key=lambda r: -r[0]):
            f.write("\t".join(" ".join(str(x).split()) for x in r) + "\n")
    text = "\n".join(lines + ([""] + notes if notes else []))
    (OUT / "report.txt").write_text(text + "\n", encoding="utf-8")
    return text


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", metavar="NAME[@REASONING]")
    p.add_argument("--quick", action="store_true", help="only without reasoning (gpt-oss always reasons, so not it)")
    p.add_argument("--list", action="store_true", help="show the models of ai.ufal")
    p.add_argument("--report", action="store_true", help="ask nothing, only make the report again")
    p.add_argument("--parallel", type=int, default=2, help="requests at the same time for one computer (default: %(default)s)")
    p.add_argument("--timeout", type=float, default=120, help="of one request (default: %(default)s)")
    p.add_argument("--out", type=Path, default=OUT, help="directory for the results (default: out)")
    args = p.parse_args()
    if args.list:
        names = sorted(m["id"] for m in speed.call("ufal", "/models")["data"])
        print("\n".join(n for n in names if not speed.NOT_TEXT.search(n)))
        return
    specs = []
    for m in args.models or MODELS:
        name, sep, level = m.rpartition("@")
        if sep and level not in speed.THINKING_LEVELS:
            sys.exit(f"{m}: the reasoning must be one of {', '.join(speed.THINKING_LEVELS)}")
        specs += [m] if sep else [f"{m}@{x}" for x in MODELS.get(m, ("no", "low"))]
    if args.quick:
        specs = [s for s in specs if s.endswith("@no")]
    specs.sort(key=lambda s: not s.endswith("@no"))    # the fast runs first
    tests = [json.loads(line) for line in open(HERE / "testset.jsonl", encoding="utf-8")]
    checks = list(dict.fromkeys((t["source"], t["translation"], r) for t in tests for r in t["rules"]))
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    path, answers, lock = OUT / "answers.jsonl", {}, threading.Lock()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                a = json.loads(line)
            except ValueError:
                continue    # cut when the script was killed
            answers[a["model"], a["check"]] = a
    if not args.report:
        def save(a):
            with lock:
                answers[a["model"], a["check"]] = a
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(a, ensure_ascii=False) + "\n")

        queues = {}
        for s in specs:
            queues.setdefault(computer(s), []).append(s)
        log(f"{len(checks)} checks for a model, {len(specs)} runs on {len(queues)} computers")
        have = set(answers)
        threads = [threading.Thread(target=lambda q=q: [run(s, checks, have, save, args) for s in q], daemon=True)
                   for q in queues.values()]
        for t in threads:
            t.start()
        try:
            for t in threads:
                t.join()
        except KeyboardInterrupt:
            log("interrupted; run it again to continue")
    with lock:
        print("\n" + report(specs, tests, answers) + f"\n\n{OUT}/report.txt, wrong.tsv", flush=True)


if __name__ == "__main__":
    main()
