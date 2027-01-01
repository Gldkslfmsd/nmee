#!/usr/bin/env python3
"""One server for all rule editors, similar to Pearmut and with its vocabulary.

    ./rules_server.py add en-cs confirmed.cs.jsonl --systems systems.cs.jsonl --users anna ben
    ./rules_server.py run                            # then open the printed link of the dashboard

Dashboard    all campaigns with the progress of their users; add a campaign or a user, browse the annotations
             (= verification rules) of all users next to each other, download them
Annotate     the personal link of one user: their campaigns, each opens the editor (rule_editor.py)
Campaign     one language pair, with a campaign ID. Item = one span of confirmed harm. Model = a translation system

Every user writes own rules for all items and doesn't see the others'. Who has the link can annotate: there are no
passwords. Files, in --data (default: server-data/ next to this script):
    campaigns/<campaign_id>/confirmed.jsonl, systems.jsonl   a copy made by "add", so later changes of the originals
                                                             can't move the rules to other spans
    campaigns/<campaign_id>/annotations/<user_id>.jsonl      the rules, in the format of rule_editor.py
    tokens.json                                              the secret parts of the links
    llm-cache.jsonl                                          answers of the AI judge, shared by all
"""
import argparse
import fcntl
import html
import json
import mimetypes
import os
import re
import secrets
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import llm_backend
import rule_editor
from llm_verifier import THINKING_LEVELS, Verifier, load_systems
import quick_backend
from worker_backend import Refused, WorkerBackend, Workers

HERE = Path(__file__).resolve().parent
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,60}")
MAX_UPLOAD = 200 * 1024 * 1024
STATES = [("finished", "finished"), ("remove", "remove"), ("undecidable", "undecidable"), ("progress", "in progress"),
          ("pending", "pending")]
SERVERS = {   # name: (backend, URL, variable with the key, file with the key, default model)
    "ufal": ("api", "https://ai.ufal.mff.cuni.cz/api/v1", "LLM_API_KEY", "ai.ufal_key.txt",
             "LLM3.unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q8_K_XL"),
    "einfra": ("einfra", None, "E_INFRA_API_TOKEN", "einfra_key.txt", "gemma4"),
}
WORKER_MODEL = "google/gemma-4-31B-it"    # --llm worker: our own LLM, see llm-worker/README.txt


class Problem(Exception):
    """An error to show to the user."""


def check_name(name, what):
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise Problem(f"{what} {name!r}: use only letters without accents, digits, - _ . (at most 61)")
    return name


def write_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.touch(mode=0o600)
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------- campaigns and users

class Data:
    def __init__(self, root):
        self.root = Path(root)
        self.campaign_dir = self.root / "campaigns"
        self.campaign_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.items, self.stores = {}, {}
        ignore = self.root / ".gitignore"
        if not ignore.exists():
            ignore.write_text("tokens.json\nllm-cache.jsonl\n.*lock\n*.tmp\n")
        with self.locked():
            if not (self.root / "tokens.json").exists():
                write_json(self.root / "tokens.json", {"token_main": secrets.token_urlsafe(12), "users": {}})
            tokens = self.tokens()
            if "token_worker" not in tokens:
                write_json(self.root / "tokens.json", {**tokens, "token_worker": secrets.token_urlsafe(24)})

    def locked(self):
        """Also "add" in another process can change the files while the server runs."""
        return FileLock(self.lock, self.root / ".files.lock")

    def tokens(self):
        return json.loads((self.root / "tokens.json").read_text(encoding="utf-8"))

    def campaigns(self):
        return sorted(p.name for p in self.campaign_dir.iterdir() if (p / "confirmed.jsonl").is_file())

    def users(self, campaign):
        return sorted(p.stem for p in (self.campaign_dir / campaign / "annotations").glob("*.jsonl"))

    def add_user(self, campaign, name):
        check_name(name, "user ID")
        if campaign not in self.campaigns():
            raise Problem(f"no campaign {campaign!r}")
        with self.locked():
            tokens = self.tokens()
            if name not in tokens["users"]:
                tokens["users"][name] = secrets.token_urlsafe(12)
                write_json(self.root / "tokens.json", tokens)
            path = self.campaign_dir / campaign / "annotations" / f"{name}.jsonl"
            path.touch()    # the file is what makes the user a member of the campaign

    def add_campaign(self, name, confirmed, systems, users):
        """confirmed, systems: paths; systems can be None"""
        check_name(name, "campaign ID")
        for u in users:
            check_name(u, "user ID")
        try:
            items = rule_editor.load_items(confirmed, load_systems(systems) if systems else None)
        except (ValueError, LookupError, TypeError, AttributeError) as e:
            raise Problem(f"wrong format of the files: {type(e).__name__}: {e}") from None
        if not items:
            raise Problem("no confirmed harm_spans in the file")
        for it in items:    # the server sends these files to the browser
            if it["audio"] and not (mimetypes.guess_type(it["audio"])[0] or "").startswith("audio/"):
                raise Problem(f"not an audio file: {it['audio']}")
        with self.locked():
            final = self.campaign_dir / name
            if final.exists():
                raise Problem(f"the campaign {name} already exists")
            tmp = Path(tempfile.mkdtemp(prefix=".new-", dir=self.root))
            tmp.chmod(0o755)
            shutil.copyfile(confirmed, tmp / "confirmed.jsonl")
            if systems:
                shutil.copyfile(systems, tmp / "systems.jsonl")
            (tmp / "annotations").mkdir()
            os.replace(tmp, final)
        for u in users:
            self.add_user(name, u)
        return len(items)

    def load_items(self, campaign):
        with self.lock:
            if campaign not in self.items:
                d = self.campaign_dir / campaign
                s = d / "systems.jsonl"
                self.items[campaign] = rule_editor.load_items(d / "confirmed.jsonl",
                                                              load_systems(s) if s.exists() else None)
            return self.items[campaign]

    def store(self, campaign, user):
        with self.lock:
            key = (campaign, user)
            if key not in self.stores:
                path = self.campaign_dir / campaign / "annotations" / f"{user}.jsonl"
                self.stores[key] = rule_editor.Store(str(path), self.load_items(campaign), {})
            return self.stores[key]


class FileLock:
    def __init__(self, lock, path):
        self.lock, self.path = lock, path

    def __enter__(self):
        self.lock.acquire()
        self.f = open(self.path, "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)

    def __exit__(self, *_):
        self.f.close()
        self.lock.release()


# ---------------------------------------------------------------------------- pages

E = lambda x: html.escape(str(x))   # noqa: E731

STYLE = re.search(r":root\{.*?\n.*?\}\n@media.*?\}\}", rule_editor.PAGE, re.S).group(0) + """
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
main{max-width:1100px;margin:0 auto;padding:24px 20px 80px}h1{font-size:21px;margin:0 0 4px}h2{font-size:16px;margin:0}
a{color:var(--acc)}.mute{color:var(--mute)}.small{font-size:12.5px}
section{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:16px 0}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.row .end{margin-left:auto}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;margin-top:8px}
th,td{text-align:left;padding:6px 10px 6px 0;border-top:1px solid var(--line);vertical-align:top;font-size:13.5px}
th{border:0;color:var(--mute);font-size:12px;font-weight:600}td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
.bar{display:flex;width:170px;height:9px;border-radius:5px;overflow:hidden;background:var(--line);margin-top:6px}
.bar i{display:block}.finished{background:var(--pass)}.remove{background:var(--fail)}.undecidable{background:var(--acc)}
.progress{background:var(--err)}.pending{background:var(--line)}
.key i{display:inline-block;width:9px;height:9px;border-radius:3px;margin:0 4px 0 10px}
input,select,button{font:inherit;padding:5px 9px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
button{cursor:pointer}button.p{background:var(--acc);border-color:var(--acc);color:#fff}
@media (prefers-color-scheme:dark){button.p{color:#111}}
label{display:block;margin:8px 0}label span{display:inline-block;min-width:170px}
mark{background:var(--hl);color:inherit;border-radius:3px;padding:0 2px}
.who{border-top:1px solid var(--line);margin-top:10px;padding-top:8px}.who ol{margin:4px 0 4px 22px;padding:0}
.tag{display:inline-block;padding:0 8px;border-radius:9px;font-size:12px;background:var(--hl2)}
.ok{color:var(--pass)}.no{color:var(--fail)}#error{color:var(--fail);white-space:pre-wrap}
"""


def page(title, body, script=""):
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{E(title)}</title>'
            f'<meta name="viewport" content="width=device-width"><meta name="referrer" content="no-referrer">'
            f"<style>{STYLE}</style></head><body><main>{body}</main><script>{script}</script></body></html>")


def progress(items, store):
    """({state: number of items}, number of rules, time of the last change)"""
    n, rules, last = dict.fromkeys((s for s, _ in STATES), 0), 0, ""
    for it in items:
        rec = store.records.get(it["key"])
        n[rule_editor.status(rec)] += 1
        if rec:
            rules += len(rec.get("rules") or [])
            last = max(last, rec.get("saved_at") or "")
    return n, rules, last.replace("T", " ")[:16]


def bar(n):
    total = sum(n.values()) or 1
    title = ", ".join(f"{n[s]} {label}" for s, label in STATES)
    return (f'<div class="bar" role="img" aria-label="{title}" title="{title}">'
            + "".join(f'<i class="{s}" style="width:{100 * n[s] / total:.2f}%"></i>' for s, _ in STATES) + "</div>")


def done(n):
    return n["finished"] + n["remove"] + n["undecidable"]


KEY = '<span class="key small mute">' + "".join(f'<i class="{s}"></i>{label}' for s, label in STATES) + "</span>"

DASHBOARD_JS = """
const $=i=>document.getElementById(i);
async function send(path,body){$('error').textContent='';
 const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 if(r.ok)location.reload();else{$('error').textContent=await r.text();$('error').scrollIntoView({block:'center'})}}
function addUser(f){send('add-new-user',{campaign:f.dataset.c,name:f.name.value.trim()});return false}
async function upload(f){const t=x=>x.files[0]?x.files[0].text():null;
 send('add-campaign',{name:f.elements.cname.value.trim(),users:f.users.value.split(/[\\s,]+/).filter(Boolean),
  confirmed:await t(f.confirmed),systems:await t(f.systems)})}
async function copy(b){const u=new URL(b.dataset.u,location.href).href;
 try{await navigator.clipboard.writeText(u);b.textContent='copied'}catch(e){prompt('The link:',u)}
 setTimeout(()=>b.textContent='copy link',1500)}
"""


def dashboard_page(data, model, workers=None):
    tokens = data.tokens()["users"]
    out = [f'<h1>Dashboard</h1><div class="mute">verification rules · AI judge: {E(model)}</div><p id="error" role="alert"></p>{KEY}']
    if workers:
        ws, queue = workers.overview()
        out.append(f'<section><h2>LLM workers</h2><div class="small mute">{sum(w["parallel"] for w in ws)} parallel '
                   f'requests, {queue} waiting</div>')
        if ws:
            out.append('<div class="scroll"><table><tr><th>Worker<th>Parallel<th>Running<th>Answered<th>Last contact</tr>')
            out += [f'<tr><td><b>{E(w["name"])}</b><td class="n">{w["parallel"]}<td class="n">{w["running"]}'
                    f'<td class="n">{w["done"]}<td class="n">{w["seen"]:.0f} s ago</tr>' for w in ws]
            out.append("</table></div>")
        else:
            out.append('<p class="no">No worker is connected, so the rules can\'t be verified.</p>')
        out.append("</section>")
    for c in data.campaigns():
        items, users = data.load_items(c), data.users(c)
        out.append(f'<section><div class="row"><h2>{E(c)}</h2><span class="mute">{len(items)} items</span>'
                   f'<a class="end" href="browse/{E(c)}">browse annotations</a></div>')
        if users:
            out.append('<div class="scroll"><table><tr><th>User<th>Progress<th><th>Rules<th>Last<th></tr>')
        for u in users:
            n, rules, last = progress(items, data.store(c, u))
            link = f"../../annotate/{E(tokens[u])}/{E(c)}/" if u in tokens else None
            out.append(f'<tr><td><b>{E(u)}</b><td>{bar(n)}<td class="n">{done(n)}/{len(items)}<td class="n">{rules}'
                       f'<td class="n">{E(last) or "–"}<td class="n"><a href="browse/{E(c)}?user_id={E(u)}">annotations</a> · '
                       + (f'<a href="{link}">annotate</a> · ' if link else "")
                       + f'<a href="download/{E(c)}/{E(u)}.jsonl">download</a></tr>')
        out.append("</table></div>" if users else '<p class="mute">No users yet.</p>')
        out.append(f'<form class="row" style="margin-top:10px" data-c="{E(c)}" onsubmit="return addUser(this)">'
                   '<input name="name" required placeholder="user ID" aria-label="user ID"><button>Add new user</button></form></section>')
    if not data.campaigns():
        out.append('<section>No campaigns yet: add one below.</section>')
    if tokens:
        out.append('<section><h2>Annotation links</h2><div class="small mute">Send each user only their own '
                   'link. It opens the list of their campaigns.</div><table>')
        for u in sorted(tokens):
            cs = [c for c in data.campaigns() if u in data.users(c)]
            out.append(f'<tr><td><b>{E(u)}</b><td>{E(", ".join(cs))}<td><button data-u="../../annotate/{E(tokens[u])}/" '
                       'onclick="copy(this)">copy link</button></tr>')
        out.append("</table></section>")
    out.append("""<section><h2>Add campaign</h2><form onsubmit="upload(this);return false">
<label><span>Campaign ID</span><input name="cname" required placeholder="en-cs"></label>
<label><span>Confirmed harm (.jsonl)</span><input type="file" name="confirmed" required></label>
<label><span>Outputs of all models (.jsonl)</span><input type="file" name="systems"></label>
<label><span>Users</span><input name="users" placeholder="anna ben"></label>
<button class="p">Add campaign</button></form></section>""")
    return page("Verification rules", "".join(out), DASHBOARD_JS)


def annotate_page(data, name):
    out = [f"<h1>Verification rules</h1><div class='mute'>{E(name)}</div>"]
    for c in data.campaigns():
        if name in data.users(c):
            items = data.load_items(c)
            n, _, last = progress(items, data.store(c, name))
            out.append(f'<section class="row"><h2><a href="{E(c)}/">{E(c)}</a></h2>{bar(n)}'
                       f'<span>{done(n)} of {len(items)} done</span><span class="end mute small">{E(last)}</span></section>')
    out.append(KEY if len(out) > 1 else "<p>No campaigns for you yet.</p>")
    return page("Verification rules", "".join(out))


BROWSE_JS = """
const $=i=>document.getElementById(i);
function show(){const a=$('ann').value,s=$('st').value,q=$('q').value.toLowerCase();let n=0;
 for(const x of document.querySelectorAll('.span')){let any=false;
  for(const w of x.querySelectorAll('.who')){const ok=(!a||w.dataset.a===a)&&(!s||w.dataset.s===s);w.hidden=!ok;any=any||ok}
  const ok=(any||(!a&&!s&&$('empty').checked))&&(!q||x.textContent.toLowerCase().includes(q));x.hidden=!ok;n+=ok}
 $('n').textContent=n+' items shown'}
for(const i of ['ann','st','q','empty'])$(i).addEventListener('input',show);show();
"""


def browse_page(data, campaign, selected):
    items, users = data.load_items(campaign), data.users(campaign)
    labels = dict(STATES)
    opts = "".join(f'<option{" selected" if u == selected else ""}>{E(u)}</option>' for u in users)
    states = "".join(f'<option value="{s}">{E(x)}</option>' for s, x in STATES if s != "pending")
    out = [f'<a href="../">← dashboard</a><h1>{E(campaign)}: annotations</h1><div class="row">'
           f'<select id="ann" aria-label="user"><option value="">all users</option>{opts}</select>'
           f'<select id="st" aria-label="status"><option value="">any status</option>{states}</select>'
           '<input id="q" type="search" placeholder="search" aria-label="search">'
           '<label><input type="checkbox" id="empty"> also items without annotations</label><span id="n" class="mute"></span></div>']
    for it in items:
        b, e, t = it["span_start"], it["span_end"], it["ref_text"]
        text = E(t) if b is None else f"{E(t[:b])}<mark>{E(t[b:e])}</mark>{E(t[e:])}"
        out.append(f'<section class="span"><div class="mute small">{E(it["key"])}</div>'
                   f'<div>{E(it["source"])}</div><div style="margin-top:6px">{text}</div>')
        for u in users:
            rec = data.store(campaign, u).records.get(it["key"])
            if not rec:
                continue
            s = rule_editor.status(rec)
            out.append(f'<div class="who" data-a="{E(u)}" data-s="{s}"><b>{E(u)}</b> <span class="tag">{E(labels[s])}</span>'
                       f' <span class="mute small">{E((rec.get("saved_at") or "").replace("T", " ")[:16])}</span><ol>')
            out += [f"<li>{E(r)}</li>" for r in rec.get("rules") or []]
            out.append("</ol>" if rec.get("rules") else '</ol><span class="mute">no rules</span>')
            human = rule_editor.confirmations(it, rec)
            texts = {it["ref_system"]: t, **it["others"],
                     **{c["label"]: c["text"] for c in rule_editor.normalize_contrastive(rec.get("contrastive"), it)}}
            rows = []
            for name, h in human.items():
                v = (rec.get("results") or {}).get(name)
                v = rule_editor.overall(v) if v and None not in v else None
                cell = lambda x: f'<td class="{ {"pass": "ok", "fail": "no"}.get(x, "mute") }">{x or "–"}'  # noqa: E731
                rows.append(f"<tr><td>{E(name)}<td>{E(texts.get(name, ''))}{cell(h)}{cell(v)}</tr>")
            out.append('<details class="small"><summary>translations and verdicts</summary><div class="scroll"><table>'
                       f'<tr><th>Model<th>Translation<th>User<th>AI judge</tr>{"".join(rows)}</table></div></details></div>')
        out.append("</section>")
    return page(f"{campaign}: annotations", "".join(out), BROWSE_JS)


# ---------------------------------------------------------------------------- web

def make_handler(data, verifier, instructions, workers=None):
    editors, lock = {}, threading.Lock()

    def editor(campaign, user):
        """The request handler of rule_editor.py for the annotations of one user"""
        with lock:
            key = (campaign, user)
            if key not in editors:
                editors[key] = rule_editor.make_handler(
                    data.load_items(campaign), data.store(campaign, user), verifier,
                    [str(HERE), str(data.campaign_dir / campaign)], instructions)
            return editors[key]

    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass    # the default log would print the links with the tokens

        def send(self, code, body, ctype="text/html", headers=()):
            b = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            for h in headers:
                self.send_header(*h)
            self.end_headers()
            self.wfile.write(b)

        def not_found(self):
            self.send(404, page("Not found", "<h1>Nothing here</h1><p>Use the full link that you were given.</p>"))

        def route(self, post):
            try:
                u = urlparse(self.path)
                parts = [unquote(x) for x in u.path.split("/")[1:]]
                tokens = data.tokens()
                if parts[0] == "worker" and len(parts) == 2 and post:
                    return self.worker(parts[1], tokens["token_worker"])
                if len(parts) < 3:
                    return self.not_found()
                if parts[0] == "dashboard" and same(parts[1], tokens["token_main"]):
                    return self.dashboard(parts[2:], parse_qs(u.query), post)
                name = next((n for n, t in tokens["users"].items() if same(parts[1], t)), None)
                if parts[0] == "annotate" and name:
                    return self.annotate(name, parts[2:], u, post)
                self.not_found()
            except Problem as e:
                self.send(400, str(e), "text/plain")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                self.send(500, f"{type(e).__name__}: {e}", "text/plain")

        def worker(self, action, key):
            """A request of an LLM worker, see worker_backend.py"""
            code, out = 200, None
            length = int(self.headers.get("Content-Length", 0))
            if not same(self.headers.get("Authorization", ""), f"Bearer {key}"):
                code, out = 401, "wrong worker key"
            elif workers is None:
                code, out = 409, "this server doesn't use workers, run it with --llm worker"
            elif length > 10 * 1024 * 1024:
                code, out = 413, "too long"
            if out:
                self.rfile.read(min(length, 1024 * 1024))
                return self.send(code, out, "text/plain")
            try:
                out = workers.handle(action, json.loads(self.rfile.read(length)))
            except Refused as e:
                return self.send(e.code, str(e), "text/plain")
            self.send(200, json.dumps(out, ensure_ascii=False), "application/json")

        def dashboard(self, parts, query, post):
            if post:
                length = int(self.headers.get("Content-Length", 0))
                if length > MAX_UPLOAD:
                    self.close_connection = True
                    raise Problem("the files are too big")
                body = json.loads(self.rfile.read(length))
                if parts == ["add-new-user"]:
                    data.add_user(body.get("campaign"), body.get("name"))
                elif parts == ["add-campaign"]:
                    with tempfile.TemporaryDirectory() as tmp:
                        paths = []
                        for k in ("confirmed", "systems"):
                            paths.append(Path(tmp) / k if body.get(k) else None)
                            if body.get(k):
                                paths[-1].write_text(body[k], encoding="utf-8")
                        if not paths[0]:
                            raise Problem("the file with the confirmed harm is missing")
                        data.add_campaign(body.get("name"), *paths, body.get("users") or [])
                else:
                    return self.not_found()
                return self.send(200, "ok", "text/plain")
            if parts == [""]:
                return self.send(200, dashboard_page(data, verifier.label(), workers))
            if len(parts) == 2 and parts[0] == "browse" and parts[1] in data.campaigns():
                return self.send(200, browse_page(data, parts[1], query.get("user_id", [""])[0]))
            if len(parts) == 3 and parts[0] == "download" and parts[1] in data.campaigns():
                user = parts[2].removesuffix(".jsonl")
                if user in data.users(parts[1]):
                    path = data.campaign_dir / parts[1] / "annotations" / f"{user}.jsonl"
                    return self.send(200, path.read_bytes(), "application/jsonl", [
                        ("Content-Disposition", f'attachment; filename="{parts[1]}.{user}.jsonl"')])
            self.not_found()

        def annotate(self, name, parts, url, post):
            if parts == [""] and not post:
                return self.send(200, annotate_page(data, name))
            campaign = parts[0]
            if len(parts) < 2 or campaign not in data.campaigns() or name not in data.users(campaign):
                return self.not_found()
            if parts[1:] == [""] and not post:
                top = ('<div id="side"><div style="padding:9px 10px;border-bottom:1px solid var(--line)">'
                       f'<a href="../" style="color:var(--acc)">← campaigns</a><br><b>{E(campaign)}</b> · {E(name)}</div>')
                html_page = rule_editor.PAGE.replace('<div id="side">', top, 1)
                return self.send(200, html_page.replace("__INSTRUCTIONS__", rule_editor.read_instructions(instructions)))
            # the rest is the work of rule_editor.py: this request continues as a request of its handler
            self.path = "/" + "/".join(parts[1:]) + (f"?{url.query}" if url.query else "")
            self.__class__ = editor(campaign, name)
            self.close_connection = True
            self.do_POST() if post else self.do_GET()

        def do_GET(self):
            self.route(False)

        def do_POST(self):
            self.route(True)

    return H


def same(a, b):
    return secrets.compare_digest(a.encode(), b.encode())


def make_verifier(args, data):
    if args.llm == "dummy":
        return Verifier(llm_backend.BackendConfig(backend="dummy")), None
    cache = str(data.root / "llm-cache.jsonl")
    if args.llm == "worker":
        cfg = llm_backend.BackendConfig(backend="worker", model=args.model or WORKER_MODEL)
        workers = Workers(cfg.model)
        return Verifier(cfg, cache_path=cache, thinking=args.thinking,
                        backend_module=WorkerBackend(workers, cfg)), workers
    backend, url, var, keyfile, model = SERVERS[args.llm]
    if not os.environ.get(var):
        os.environ[var] = (HERE / keyfile).read_text().strip()
    cfg = llm_backend.BackendConfig(backend=backend, model=args.model or model, api_base=url, api_key_env=var,
                                    batch_size=args.parallel)
    verifier = Verifier(cfg, cache_path=cache, thinking=args.thinking,
                        backend_module=quick_backend)
    check_model(verifier, args.llm)
    return verifier, None


def check_model(verifier, server):
    """Stop if the server doesn't have the model: else every request would fail with "Bad Request"."""
    if verifier.backend is None:
        sys.exit(1)    # the Verifier has printed why
    try:
        names = verifier.backend.list_models()
    except Exception as e:  # noqa: BLE001 -- the server may be down only now
        print(f"WARNING: can't check the model, {server} doesn't answer: {e}", file=sys.stderr)
        return
    if verifier.backend.model not in names:
        sys.exit(f"{server} has no model {verifier.backend.model!r}. Use another --llm ({', '.join(SERVERS)}), or "
                 f"--model with one of:\n  " + "\n  ".join(sorted(names)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=HERE / "server-data", help="directory of the server (default: server-data)")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="add a campaign, or only --users to an existing one")
    a.add_argument("campaign_id")
    a.add_argument("confirmed", nargs="?", help="confirmed.<lang>.jsonl")
    a.add_argument("--systems", help="systems.<lang>.jsonl, the translations of all models")
    a.add_argument("--users", nargs="*", default=[], metavar="USER_ID")
    r = sub.add_parser("run", help="run the server")
    r.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = reachable from the network (default: %(default)s)")
    r.add_argument("--port", type=int, default=9050)
    r.add_argument("--url", help="public URL of the server, for the printed links")
    r.add_argument("--llm", choices=[*SERVERS, "worker", "dummy"], default="einfra",
                   help="server of the AI judge; worker = our own, see llm-worker/; dummy = no LLM (default: %(default)s)")
    r.add_argument("--model", help="default: " + ", ".join(f"{v[4]} at {k}" for k, v in SERVERS.items())
                   + f", {WORKER_MODEL} for workers")
    r.add_argument("--thinking", choices=THINKING_LEVELS, default="no", help="reasoning of the judge")
    r.add_argument("--parallel", type=int, default=4, help="requests at the same time (default: %(default)s); "
                   "workers decide it themselves")
    r.add_argument("--instructions", default=str(HERE / "instructions.html"))
    args = p.parse_args()
    data = Data(args.data)
    try:
        if args.cmd == "add":
            if args.confirmed:
                n = data.add_campaign(args.campaign_id, args.confirmed, args.systems, args.users)
                print(f"{args.campaign_id}: {n} items")
            else:
                for u in args.users:
                    data.add_user(args.campaign_id, u)
            return
    except (Problem, OSError) as e:
        sys.exit(str(e))
    running = open(data.root / ".lock", "w")
    try:
        fcntl.flock(running, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"a server with {data.root} is already running")
    verifier, workers = make_verifier(args, data)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(data, verifier, args.instructions, workers))
    host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    url = (args.url or f"http://{host}:{args.port}").rstrip("/")
    print(f"dashboard: {url}/dashboard/{data.tokens()['token_main']}/", flush=True)
    if workers:
        print(f"worker key: {data.tokens()['token_worker']}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
