#!/usr/bin/env python3
"""LLM worker for rules_server.py: runs Gemma 4 in vLLM on this computer and answers the requests of the server.

    WORKER_KEY=... python worker.py https://the.public.url

1. Asks the server whether it runs and accepts the key. Wrong key or another model: the worker ends at once.
2. Starts vLLM. If the server doesn't run, the worker waits for it.
3. Registers with the number of parallel requests, then takes requests and sends back the answers.
   If the server is restarted, it waits and registers again.

Start as many workers as you like, on any computers; only this script connects to the server, never the other way.
On the cluster use start_workers.sh. The key: $WORKER_KEY or the file worker_key.txt next to this script.
Needs Python with vLLM; --llm-url uses an LLM server that already runs.
"""
import argparse
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # no proxy for localhost


class Refused(Exception):
    """The server runs, but doesn't want this worker."""


class Down(Exception):
    """The server doesn't run or isn't reachable."""


class Unknown(Exception):
    """The server was restarted and doesn't know this worker."""


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


class Server:
    def __init__(self, url, key):
        self.url, self.key = url.rstrip("/"), key

    def post(self, action, timeout=30, **body):
        req = urllib.request.Request(f"{self.url}/worker/{action}", data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}", "User-Agent": "llm-worker"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as f:
                return json.load(f)
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")[:300]
            if e.code in (401, 409):
                raise Refused(text) from None
            if e.code == 410:
                raise Unknown(text) from None
            raise Down(f"HTTP {e.code}") from None
        except (OSError, ValueError) as e:    # ValueError: not JSON, another page is at the URL
            raise Down(str(e) or repr(e)) from None

    def wait_for(self, action, max_wait, alive, **body):
        """The answer of the server, as soon as it runs"""
        start, said = time.time(), False
        while True:
            try:
                return self.post(action, **body)
            except Down as e:
                if not said:
                    log(f"the server {self.url} doesn't run ({e}), waiting for it")
                    said = True
            if max_wait and time.time() - start > 60 * max_wait:
                sys.exit(f"the server didn't start in {max_wait} minutes")
            alive()
            time.sleep(10)


class LLM:
    """vLLM as a child process, or an LLM server that runs already"""

    def __init__(self, args, extra):
        self.process, self.key = None, os.environ.get("LLM_API_KEY", "")
        self.url, self.health = args.llm_url, None
        if self.url:
            self.url = self.url.rstrip("/")
            return
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url, self.health = f"http://127.0.0.1:{port}/v1", f"http://127.0.0.1:{port}/health"
        self.key = secrets.token_hex(16)     # other users of this computer can't use the LLM
        cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", args.model, "--host", "127.0.0.1",
               "--port", str(port), "--max-model-len", str(args.max_model_len), "--max-num-seqs", str(args.parallel),
               "--tensor-parallel-size", str(args.gpus), "--reasoning-parser", args.reasoning_parser, *extra]
        log("starting " + " ".join(cmd[1:]))
        self.process = subprocess.Popen(cmd, env={**os.environ, "VLLM_API_KEY": self.key}, start_new_session=True)

    def check_alive(self):
        if self.process and self.process.poll() is not None:
            sys.exit(f"vLLM ended with code {self.process.returncode}, see its messages above")

    def wait(self):
        start = time.time()
        while self.health:
            self.check_alive()
            try:
                LOCAL.open(self.health, timeout=5).close()
                log(f"vLLM is ready after {time.time() - start:.0f} s")
                return
            except OSError:
                time.sleep(2)

    def ask(self, body):
        """What to send to the server: {"response": ...}, {"error": ...} or {"retry": True}"""
        req = urllib.request.Request(self.url + "/chat/completions", data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        try:
            with LOCAL.open(req, timeout=280) as f:
                return {"response": json.load(f)}
        except urllib.error.HTTPError as e:
            return {"error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"}
        except (OSError, ValueError) as e:
            log(f"vLLM didn't answer: {e!r}")
            return {"retry": True}

    def stop(self):
        if self.process and self.process.poll() is None:
            for sig, seconds in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):    # the group: vLLM has more processes
                try:
                    os.killpg(self.process.pid, sig)
                    self.process.wait(seconds)
                    return
                except subprocess.TimeoutExpired:
                    pass
                except ProcessLookupError:
                    return


def work(server, llm, worker_id, parallel, pool):
    """Takes jobs until the server disappears (Down) or forgets this worker (Unknown)."""
    running, changed = set(), threading.Condition()

    def do(job):
        answer = llm.ask(job["body"])
        for attempt in range(5):
            try:
                server.post("result", worker_id=worker_id, id=job["id"], **answer)
                break
            except (Unknown, Refused):
                break
            except Down:
                time.sleep(1 + attempt)
        with changed:       # only now: what isn't running is given to another worker
            running.discard(job["id"])
            changed.notify()

    failures = 0
    while True:
        llm.check_alive()
        with changed:
            if len(running) >= parallel:
                changed.wait(10)
            ids = list(running)
        try:
            jobs = server.post("jobs", timeout=45, worker_id=worker_id, max=parallel - len(ids), running=ids)["jobs"]
            failures = 0
        except Down:
            failures += 1
            if failures == 3:
                raise
            time.sleep(2)
            continue
        for job in jobs:
            with changed:
                running.add(job["id"])
            pool.submit(do, job)
        if not jobs and len(ids) >= parallel:
            time.sleep(0.05)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="Unknown options are given to vLLM, e.g. --gpu-memory-utilization 0.85")
    p.add_argument("url", help="public URL of rules_server.py")
    p.add_argument("--model", default="google/gemma-4-31B-it", help="(default: %(default)s)")
    p.add_argument("--parallel", type=int, default=32, help="requests at the same time (default: %(default)s)")
    p.add_argument("--gpus", type=int, default=1, help="GPUs for one vLLM (default: %(default)s)")
    p.add_argument("--max-model-len", type=int, default=8192, help="(default: %(default)s)")
    p.add_argument("--reasoning-parser", default="gemma4", help="of vLLM (default: %(default)s)")
    p.add_argument("--name", help="shown on the dashboard (default: computer and Slurm job)")
    p.add_argument("--max-wait", type=float, metavar="MINUTES", help="end if the server doesn't run for so long, "
                   "to free the GPU (default: wait forever)")
    p.add_argument("--llm-url", help="use this running LLM server (.../v1, key in $LLM_API_KEY), don't start vLLM")
    args, extra = p.parse_known_args()
    keyfile = Path(__file__).resolve().parent / "worker_key.txt"
    key = os.environ.pop("WORKER_KEY", "") or (keyfile.read_text() if keyfile.exists() else "")
    if not key.strip():
        sys.exit(f"no worker key: set $WORKER_KEY or write it to {keyfile}")
    job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    name = args.name or socket.gethostname().split(".")[0] + (f" {job}" if job else "") + (f"_{task}" if task else "")
    if not args.url.startswith("https://") and "localhost" not in args.url and "127.0.0.1" not in args.url:
        log("WARNING: the URL isn't https, others on the network can read the key")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    server, llm, worker_id = Server(args.url, key.strip()), None, None
    pool = ThreadPoolExecutor(args.parallel)
    try:
        try:
            server.post("check", model=args.model)
            log("the server runs and accepts this worker")
        except Down as e:
            log(f"the server doesn't run yet ({e}); starting the LLM in the meantime")
        llm = LLM(args, extra)
        llm.wait()
        while True:
            worker_id = server.wait_for("register", args.max_wait, llm.check_alive, model=args.model,
                                        parallel=args.parallel, name=name)["worker_id"]
            log(f"registered as {name!r} with {args.parallel} parallel requests")
            try:
                work(server, llm, worker_id, args.parallel, pool)
            except (Down, Unknown) as e:
                log(f"lost the server: {e}")
                worker_id = None
    except Refused as e:
        sys.exit(f"the server refused this worker: {e}")
    except KeyboardInterrupt:
        sys.exit("stopped")
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if worker_id:
            try:
                server.post("leave", timeout=5, worker_id=worker_id)
            except (Down, Unknown, Refused):
                pass
        if llm:
            llm.stop()
        pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
