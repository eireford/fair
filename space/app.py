"""The receiver: takes one result file from a notebook run and opens a pull request for it on the public dataset.

For people with no Hugging Face account. It holds a token (the Space secret HF_TOKEN) that may open pull requests
on the dataset and nothing else. What arrives is someone else's data: it is read as JSON only, checked by the same
`check` the project's PC uses (merge.py, copied in when the Space is uploaded), and never run.

    POST /submit    body: the result file as JSON, at most 2 MB    ->  {"ok": true, "pull_request": "<link>"}
    GET  /          a line saying what this is
"""
import hashlib, json, os, re, tempfile, time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import merge

MAX_BYTES, PER_HOUR, PER_DAY = 2_000_000, 6, 300                     # one file; files per sender per hour; files per day in all
sent, seen = defaultdict(list), set()                                # times of files by sender; hashes already taken


def allowed(who, now):
    """Not more than PER_HOUR from one sender and PER_DAY from everyone."""
    sent[who] = [t for t in sent[who] if now - t < 3600]
    total = sum(1 for ts in sent.values() for t in ts if now - t < 86400)
    return len(sent[who]) < PER_HOUR and total < PER_DAY


def take(body, who, now=None):
    """Check one file and send it on. Returns (status, answer)."""
    now = now or time.time()
    if len(body) > MAX_BYTES:
        return 413, {"ok": False, "why": "larger than 2 MB"}
    if not allowed(who, now):
        return 429, {"ok": False, "why": "too many files for now; try again in an hour"}
    digest = hashlib.sha256(body).hexdigest()
    if digest in seen:
        return 200, {"ok": True, "why": "this file was already received"}
    with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as f:
        f.write(body)
    try:
        why = merge.check(f.name)
        if why:
            return 400, {"ok": False, "why": why}
        r = json.load(open(f.name))
        part = lambda s: re.sub(r"[^A-Za-z0-9.-]", "-", s.split("/")[-1])[:40]
        name = "%s_%s_%s_%s_%s.json" % (r["study"], part(r["model"]), part(r["where"]), time.strftime("%Y%m%d-%H%M", time.gmtime(now)), digest[:8])
        token = os.environ.get("HF_TOKEN")
        if os.environ.get("RECEIVER_DRY"):
            link = "dry run: " + name
        elif not token:
            return 503, {"ok": False, "why": "the receiver has no token yet; nothing was sent"}
        else:
            from huggingface_hub import HfApi
            pr = HfApi(token=token).upload_file(path_or_fileobj=f.name, path_in_repo="contributions/" + name, repo_id=merge.REPO, repo_type="dataset",
                                                create_pr=True, commit_message="Contribution through the receiver: %s" % name)
            link = getattr(pr, "pr_url", str(pr))
        seen.add(digest); sent[who].append(now)
        return 200, {"ok": True, "pull_request": link}
    finally:
        os.unlink(f.name)


class Handler(BaseHTTPRequestHandler):
    def answer(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        self.answer(200, {"what": "Receiver for contributions to the dataset %s. POST a notebook's result file to /submit." % merge.REPO,
                          "ready": bool(os.environ.get("HF_TOKEN"))})

    def do_POST(self):
        if self.path != "/submit":
            return self.answer(404, {"ok": False, "why": "post to /submit"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n <= 0 or n > MAX_BYTES:
            return self.answer(413, {"ok": False, "why": "send one JSON file of at most 2 MB"})
        who = (self.headers.get("X-Forwarded-For") or self.client_address[0]).split(",")[0].strip()
        try:
            status, obj = take(self.rfile.read(n), who)
        except Exception as e:                                       # say that it failed, not how: the error may hold the token
            status, obj = 500, {"ok": False, "why": "the receiver failed (%s)" % type(e).__name__}
        self.answer(status, obj)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", 7860))), Handler).serve_forever()
