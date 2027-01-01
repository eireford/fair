"""Ask a list of questions of models in a local Ollama server. Standard library only; resumes from the answers file. Same settings as compare.ask_local."""
import json, os, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

questions, path, models = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3:]
done = {(r["model"], r["key"], r["rep"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
out, lock = open(path, "a"), threading.Lock()


def ask(model, q):
    body = json.dumps({"model": model, "stream": False, "think": False, "options": {"num_predict": q["room"], "num_ctx": 4096}, "messages": [{"role": "user", "content": q["user"]}]}).encode()
    for attempt in range(4):
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", body, {"Content-Type": "application/json"}), timeout=900))
            return d["message"]["content"].strip()
        except Exception as e:
            err = e
            time.sleep(5)
    return "ERROR " + repr(err)[:80]


for m in models:
    todo = [q for q in questions if (m, q["key"], q["rep"]) not in done]
    t, n = time.time(), [0]
    if todo:
        ask(m, {"user": "Say OK.", "room": 8})

    def one(q):
        text = ask(m, q)
        if text.startswith("ERROR"):
            return
        with lock:
            out.write(json.dumps({"key": q["key"], "variant": 0, "ask": "q", "rep": q["rep"], "model": m, "text": text}) + "\n"); out.flush()
            n[0] += 1
            if n[0] % 250 == 0:
                print("%s %d of %d, %d s" % (m, n[0], len(todo), time.time() - t), flush=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, todo))
    print("%s: %d answers in %d s" % (m, n[0], time.time() - t), flush=True)
