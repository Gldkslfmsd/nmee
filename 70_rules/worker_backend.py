"""The server side of the LLM workers (llm-worker/worker.py): the registered workers and the queue of requests.

A worker connects to rules_server.py, never the other way, so it can run on a cluster node that isn't reachable from
outside. It registers with the number of requests that it can handle in parallel, and then asks again and again for
jobs. All workers must serve the same model. If a worker disappears, its jobs go to another one.

Requests of the workers: POST <url>/worker/<action> with "Authorization: Bearer <worker key>" and JSON:
    check     {model}                            does the server run, does it accept the key and the model?
    register  {model, parallel, name}            -> {worker_id, wait}
    jobs      {worker_id, max, running: [ids]}   -> {jobs: [{id, body}]}, waits up to WAIT seconds for the first one
    result    {worker_id, id, response | error | retry}
    leave     {worker_id}
Errors: 401 wrong key, 409 another model or no workers wanted, 410 unknown worker_id (register again)
"""
import secrets
import sys
import threading
import time
from collections import deque

WAIT = 20           # a request for jobs is answered at the latest after this time
DEAD = 50           # seconds without any request, then the worker is gone
JOB_TIMEOUT = 300   # for one request to the LLM, with waiting in the queue
NO_WORKER = 15      # how long a request waits if all workers are gone
TRIES = 3


class Refused(Exception):
    def __init__(self, code, text):
        super().__init__(text)
        self.code = code


class Job:
    def __init__(self, body):
        self.id, self.body, self.tries = secrets.token_hex(8), body, 0
        self.response = self.error = None
        self.finished = False


class Worker:
    def __init__(self, name, parallel):
        self.id, self.name, self.parallel = secrets.token_hex(8), name, parallel
        self.jobs, self.done, self.seen, self.polls = {}, 0, time.monotonic(), 0


class Workers:
    def __init__(self, model):
        self.model, self.workers, self.queue = model, {}, deque()
        self.cond = threading.Condition()
        threading.Thread(target=self._remove_dead, daemon=True).start()

    # -- for the server

    def capacity(self):
        with self.cond:
            return sum(w.parallel for w in self.workers.values())

    def overview(self):
        with self.cond:
            now = time.monotonic()
            return [{"name": w.name, "parallel": w.parallel, "running": len(w.jobs), "done": w.done,
                     "seen": now - w.seen} for w in self.workers.values()], len(self.queue)

    def ask(self, body):
        """The response of the LLM for one chat completion request; RuntimeError if there is none."""
        job, start, alone = Job(body), time.monotonic(), None
        with self.cond:
            if not self.workers:
                raise RuntimeError("no LLM worker is connected, start one (llm-worker/start_workers.sh)")
            self.queue.append(job)
            self.cond.notify_all()
            while not job.finished:
                self.cond.wait(1)
                now = time.monotonic()
                alone = None if self.workers else alone or now
                if not job.finished and (now - start > JOB_TIMEOUT or alone and now - alone > NO_WORKER):
                    job.finished = True
                    if job in self.queue:
                        self.queue.remove(job)
                    job.error = "the LLM worker disconnected" if alone else f"no answer in {JOB_TIMEOUT} s"
        if job.error:
            raise RuntimeError(job.error)
        return job.response

    # -- for the workers

    def handle(self, action, body):
        if action == "check":
            return self.check(body)
        if action == "register":
            return self.register(body)
        with self.cond:
            worker = self.workers.get(body.get("worker_id"))
            if worker is None:
                raise Refused(410, "unknown worker, register again")
            worker.seen = time.monotonic()
            if action == "jobs":
                return self._jobs(worker, int(body["max"]), set(body["running"]))
            if action == "result":
                return self._result(worker, body)
            if action == "leave":
                self._remove(worker, "left")
                return {}
        raise Refused(404, f"unknown action {action}")

    def check(self, body):
        if body.get("model") != self.model:
            raise Refused(409, f"this server uses {self.model}, not {body.get('model')}")
        return {}

    def register(self, body):
        self.check(body)
        parallel = body.get("parallel")
        if not isinstance(parallel, int) or not 1 <= parallel <= 1024:
            raise Refused(409, "parallel must be a number from 1 to 1024")
        worker = Worker(str(body.get("name"))[:80], parallel)
        with self.cond:
            self.workers[worker.id] = worker
            self._log(f"{worker.name} registered, {parallel} parallel requests")
            self.cond.notify_all()
        return {"worker_id": worker.id, "wait": WAIT}

    def _jobs(self, worker, maximum, running):
        for job in [j for i, j in worker.jobs.items() if i not in running]:
            self._again(worker, job)    # sent, but the worker didn't get it
        worker.polls += 1
        poll, end, jobs = worker.polls, time.monotonic() + WAIT, []
        # a newer request of the same worker ends this one: its connection was lost
        while maximum and not self.queue and worker.polls == poll and worker.id in self.workers:
            left = end - time.monotonic()
            if left <= 0:
                break
            self.cond.wait(left)
        if worker.id not in self.workers:
            raise Refused(410, "unknown worker, register again")
        while len(jobs) < maximum and self.queue and worker.polls == poll:
            job = self.queue.popleft()
            worker.jobs[job.id] = job
            jobs.append({"id": job.id, "body": job.body})
        worker.seen = time.monotonic()
        return {"jobs": jobs}

    def _result(self, worker, body):
        job = worker.jobs.get(body["id"])
        if job is None:
            return {}    # given to another worker in the meantime
        if body.get("retry"):
            self._again(worker, job)
            return {}
        del worker.jobs[job.id]
        worker.done += 1
        if not job.finished:
            job.response, job.error = body.get("response"), body.get("error")
            job.finished = True
            self.cond.notify_all()
        return {}

    # -- inside, with the lock

    def _again(self, worker, job):
        del worker.jobs[job.id]
        job.tries += 1
        if job.finished:
            return
        if job.tries >= TRIES:
            job.error, job.finished = f"{TRIES} LLM workers failed", True
        else:
            self.queue.appendleft(job)
        self.cond.notify_all()

    def _remove(self, worker, why):
        del self.workers[worker.id]
        for job in list(worker.jobs.values()):
            self._again(worker, job)
        self._log(f"{worker.name} {why}")
        self.cond.notify_all()

    def _remove_dead(self):
        while True:
            time.sleep(5)
            with self.cond:
                for w in list(self.workers.values()):
                    if time.monotonic() - w.seen > DEAD:
                        self._remove(w, "disappeared")

    def _log(self, text):
        n = sum(w.parallel for w in self.workers.values())
        print(f"LLM worker {text}; now {len(self.workers)} workers, {n} parallel requests", file=sys.stderr, flush=True)


class WorkerBackend:
    """A backend for llm_verifier.Verifier. This object also takes the place of the module llm_backend there."""

    def __init__(self, workers, cfg):
        self.workers, self.base_cfg, self.model, self.extra = workers, cfg, cfg.model, {}

    def get_backend(self, _cfg):
        return self

    @property
    def cfg(self):
        """batch_size follows the workers that are connected now"""
        return type("Cfg", (), {"batch_size": max(1, self.workers.capacity())})

    def _one(self, chat, schema):
        body = {"model": self.model, "messages": chat, "temperature": self.base_cfg.temperature,
                "max_tokens": self.base_cfg.max_new_tokens, **self.extra}
        try:
            msg = self.workers.ask(body)["choices"][0]["message"]
        except (RuntimeError, LookupError, TypeError) as e:
            print(f"WARNING: request failed: {e}", file=sys.stderr)
            return None
        text = msg.get("content")
        if not text and self.extra.get("chat_template_kwargs", {}).get("enable_thinking") is False:
            text = msg.get("reasoning") or msg.get("reasoning_content")   # put there by mistake: nothing was reasoned
        return text
