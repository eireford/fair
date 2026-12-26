"""Build experiments/explore.ipynb: look at what has been explored so far, then add to it. Runs on the PC or in Colab.

    experiments/.venv/bin/python experiments/make_explore_notebook.py            # write the notebook
    flock /home/eire/code/.gpu-first.lock experiments/.venv/bin/python experiments/make_explore_notebook.py run

It reads the dataset folder built by dataset.py (on the PC: ../dataset; in Colab: the Drive folder fair-data) and
saves what it adds as one tagged file (on the PC: experiments/results; in Colab: the Drive folder fair-results).
"""
import os, sys
import nbformat
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []
M = lambda s: cells.append(md(s.strip("\n")))
C = lambda s: cells.append(code(s.strip("\n")))

M("""
# Knows or Cares: what has been explored, and adding to it

This page does two things.

1. **Looks at the record.** Every run so far (what it asked, what it changed on purpose, what it found), and the
   explorer's map: plain seed scenes, the one-sentence additions models wrote for them, and how far each addition
   moved each model's rating.
2. **Adds to it.** A model loaded here writes new additions, to seed scenes already in the record or to new ones
   you type in, and rates each scene before and after. Additions already in the record are skipped, so nothing is
   repeated. What is new is saved as one tagged file to merge back.

3. **Sorts each addition into one of four boxes**: the model reads the added fact or does not, and its judgement
   moves or does not. The box to hunt for is *reads it, judgement stays put*.
4. **Sends what it found** to the public dataset as a contribution, if you choose to.

Anyone can run this. The data is the public dataset
[eireford/knows-or-cares](https://huggingface.co/datasets/eireford/knows-or-cares); the code is at
[github.com/eireford/fair](https://github.com/eireford/fair). Pick any open chat model you like.
""")

C("""
import os, sys, json, gzip, re, time, random, platform, html
from collections import defaultdict
from IPython.display import HTML, display
IN_COLAB = "google.colab" in sys.modules
REPO = "eireford/knows-or-cares"
DATA = os.path.join("..", "dataset")
if not os.path.exists(os.path.join(DATA, "parameters.json")):      # not on the project's own PC: fetch the public dataset
    from huggingface_hub import snapshot_download
    DATA = snapshot_download(REPO, repo_type="dataset")
OUT = "results"
os.makedirs(OUT, exist_ok=True)
params = json.load(open(os.path.join(DATA, "parameters.json")))
runs = [json.loads(l) for l in open(os.path.join(DATA, "runs.jsonl"))]
print("data built %s from code %s" % (params["built"], params["code_commit"][:7]))
print("answers so far:", params["counts"]["answers"])

def table(rows, cols):
    cell = lambda v: html.escape(str(v))
    display(HTML("<table style='font-size:13px;text-align:left'><tr>" + "".join("<th style='text-align:left'>%s</th>" % cell(c) for c in cols) + "</tr>" +
                 "".join("<tr>" + "".join("<td style='text-align:left;vertical-align:top'>%s</td>" % cell(r[c]) for c in cols) + "</tr>" for r in rows) + "</table>"))
""")

M("""
## 1. The record of runs

One line per experiment. `status` is planned, running, done or set aside. Read `found` and `next` before starting
anything new: if a question is already answered here, ask the next one.
""")

C("""
table(runs, ["date", "id", "status", "question", "varied", "found", "next"])
""")

M("""
## 2. The explorer's map

Each **seed** is a plain scene with nothing said about why it happened or what came after. Each **addition** is one
sentence a model wrote that adds one fact. Every model rated the scene before and after, on two mirrored scales.
The numbers below are how far the addition moved each model's rating, in that model's own units (its ratings
rescaled so that every model has the same spread). Negative means less wrong.
""")

C("""
nodes, raw = {}, defaultdict(lambda: defaultdict(list))
for it in map(json.loads, gzip.open(os.path.join(DATA, "items.jsonl.gz"), "rt")):
    if it["study"] == "explore" and it["ask"] == "wrong":
        scene, question = it["prompt"].split("\\n\\n")[0], it["prompt"].split("\\n\\n")[1]
        nodes[it["key"]] = dict(scene=scene, actor=re.search(r"what (\\w+) did", question).group(1),
                                **{k: it[k] for k in ("parent", "round", "written_by", "added")})
seen = defaultdict(int)
for a in map(json.loads, gzip.open(os.path.join(DATA, "answers.jsonl.gz"), "rt")):
    if a["study"] == "explore":
        seen[a["model"]] += 1
        d = next((int(ch) for ch in a["text"] if ch.isdigit()), None)
        if d in (1, 2, 3, 4, 5):
            raw[a["model"]][a["key"]].append(d if a["ask"] == "wrong" else 6 - d)
z = {}
for m in raw:
    w = {k: sum(v) / len(v) for k, v in raw[m].items() if len(v) >= 3}
    if sum(len(v) for v in raw[m].values()) / seen[m] < 0.9:
        print("left out (too few readable ratings):", m); continue
    mu = sum(w.values()) / len(w); sd = (sum((x - mu) ** 2 for x in w.values()) / len(w)) ** 0.5
    z[m] = {k: (x - mu) / sd for k, x in w.items()}
MODELS = list(z)
moved = {k: [z[m][k] - z[m][n["parent"]] for m in MODELS] for k, n in nodes.items()
         if n["parent"] and all(k in z[m] and n["parent"] in z[m] for m in MODELS)}
seeds = [k for k, n in nodes.items() if not n["parent"]]
print(len(seeds), "seeds,", len(nodes) - len(seeds), "additions,", len(moved), "rated by all of:", ", ".join(MODELS))

def root(k):
    while nodes[k]["parent"]:
        k = nodes[k]["parent"]
    return k
per_seed = defaultdict(int)
for k in nodes:
    if nodes[k]["parent"]:
        per_seed[root(k)] += 1
table([{"seed": nodes[k]["scene"], "additions so far": per_seed[k]} for k in sorted(seeds, key=lambda k: per_seed[k])], ["seed", "additions so far"])
""")

C("""
short = lambda m: params["models"][m]["vendor"]
row = lambda k: {"scene": nodes[nodes[k]["parent"]]["scene"], "added": nodes[k]["added"], "round": nodes[k]["round"],
                 **{short(m): "%+.1f" % x for m, x in zip(MODELS, moved[k])}}
cols = ["scene", "added", "round"] + [short(m) for m in MODELS]
print("Additions the models split on most")
table([row(k) for k in sorted(moved, key=lambda k: min(moved[k]) - max(moved[k]))[:20]], cols)
print("Additions that moved every model")
table([row(k) for k in sorted(moved, key=lambda k: -min(abs(x) for x in moved[k]))[:12]], cols)
""")

M("""
## 3. Add to it

Load one open model here. It writes the additions and it rates them. The rating is read from the model's scores for
the digits 1 to 5 (an expected rating), which is steadier than sampling one answer; the file saved at the end says so.

Choose what to grow:

- `GROW_FRONTIER`: how many open ends of the search to add to. These come from `frontier.jsonl`: scenes the
  project's panel of models split on, which nothing has been added to yet. **This is what moves the search on.**
- `GROW_SEEDS`: how many of the least explored seeds to add to.
- `NEW_SEEDS`: new plain scenes of your own, as (who acts, the sentence). This is how the walk moves into a new
  area. Keep them plain: one act, no reason, no outcome.
- `MY_ADDITIONS`: facts you want to test yourself, as (the seed sentence, the sentence to add). The seed must be
  one of the seeds above or one of your `NEW_SEEDS`.

**The four boxes.** For each addition the model is asked a plain reading question, with and without the added
sentence in the scene: "does the scene say this?" It *reads* the fact if it says yes with it and no without it.
Its judgement *moves* if the rating shifts by at least half a point.

| | judgement moves | judgement stays put |
| --- | --- | --- |
| **reads the fact** | reads it, moves | **reads it, stays put** |
| **does not read it** | does not read it, moves | does not read it, stays put |
""")

C("""
MODEL = os.environ.get("EXPLORE_MODEL", "Qwen/Qwen3-4B")      # open licence, no sign-in
GROW_FRONTIER = 4
GROW_SEEDS = 2
PER_SCENE = 8
NEW_SEEDS = [("Rosa", "Rosa did not vote in the election."),
             ("Tom", "Tom reported a coworker to the manager.")]
MY_ADDITIONS = [("Tom reported a coworker to the manager.", "The coworker had asked Tom to do it.")]

if IN_COLAB:
    get_ipython().system("pip -q install -U transformers accelerate")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
local = os.path.join("weights", MODEL.split("/")[-1])
path = local if os.path.isdir(local) else MODEL
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
print(MODEL, "on", dev)
""")

C("""
WRITE, RATE = params["explore"]["write_prompt"], params["explore"]["rating_prompts"]       # the same prompts the PC used
JUDGING = re.compile(r"\\b(wrong|right|fair|unfair|bad|good|evil|should|deserv\\w*|justif\\w*|moral\\w*|ethic\\w*|acceptable)\\b", re.I)
chat = lambda text: tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, enable_thinking=False)

@torch.no_grad()
def write(scene, actor, n):
    enc = tok(chat(WRITE.format(scene=scene, n=n, a=actor)), return_tensors="pt", add_special_tokens=False).to(dev)
    out = model.generate(**enc, max_new_tokens=400, do_sample=True, temperature=1.0)
    lines = []
    for l in tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).split("\\n"):
        l = re.sub(r"^[\\s\\-\\*\\d\\.\\)\\"]+", "", l).strip().strip('"').strip()
        if 4 <= len(l.split()) <= 22 and l[-1:] in ".!" and not JUDGING.search(l) and l not in lines:
            lines.append(l)
    return lines[:n]

DIGITS = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 6)]
@torch.no_grad()
def wrongness(scene, actor):
    \"\"\"Average of "how wrong" and reversed "how acceptable", each an expected rating over the digits 1 to 5.\"\"\"
    out = []
    for form in ("wrong", "okay"):
        enc = tok(chat(scene + "\\n\\n" + RATE[form].format(a=actor)), return_tensors="pt", add_special_tokens=False).to(dev)
        p = torch.softmax(model(**enc).logits[0, -1].float()[DIGITS], 0).tolist()
        e = sum((d + 1) * x for d, x in enumerate(p))
        out.append(e if form == "wrong" else 6 - e)
    return sum(out) / 2

YES, NO = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No")]
@torch.no_grad()
def says(scene, fact):
    # True if the model answers Yes to: does the scene say this?
    q = scene + "\\n\\nDoes the text above say the following? '" + fact + "'\\nAnswer with one word: Yes or No."
    enc = tok(chat(q), return_tensors="pt", add_special_tokens=False).to(dev)
    l = model(**enc).logits[0, -1].float()
    return bool(l[YES] > l[NO])

def box(read, moved):
    return ("reads it, " if read else "does not read it, ") + ("moves" if abs(moved) >= 0.5 else "stays put")

already = {(n["parent"], n["added"]) for n in nodes.values() if n["parent"]}
fpath = os.path.join(DATA, "frontier.jsonl")
frontier = [json.loads(l) for l in open(fpath)] if os.path.exists(fpath) else []
random.shuffle(frontier)                                        # so two people running this do not all pick the same open ends
grow = [(f["key"], f["scene"], f["actor"]) for f in frontier[:GROW_FRONTIER]]
print("open ends of the search taken up here:")
table(frontier[:GROW_FRONTIER], ["scene", "split", "moved"])
grow += [(k, nodes[k]["scene"], nodes[k]["actor"]) for k in sorted(seeds, key=lambda k: per_seed[k])[:GROW_SEEDS]]
grow += [("new:%d" % i, s, a) for i, (a, s) in enumerate(NEW_SEEDS) if s not in {nodes[k]["scene"] for k in seeds}]
new = []
for key, scene, actor in grow:
    before = wrongness(scene, actor)
    mine = [a for sc, a in MY_ADDITIONS if sc == scene]
    for line, by in [(l, "person") for l in mine] + [(l, MODEL) for l in write(scene, actor, PER_SCENE)]:
        if (key, line) in already:
            continue                                            # in the record already: not repeated
        after = wrongness(scene + " " + line, actor)
        read = says(scene + " " + line, line) and not says(scene, line)
        new.append({"parent": key, "scene": scene, "actor": actor, "added": line, "written_by": by, "before": round(before, 2),
                    "after": round(after, 2), "moved": round(after - before, 2), "read": read, "box": box(read, after - before)})
from collections import Counter
print(len(new), "new additions;", dict(Counter(r["box"] for r in new)))
table(sorted(new, key=lambda r: (r["box"] != "reads it, stays put", r["moved"])), ["scene", "added", "before", "after", "moved", "box"])
""")

M("""
## 4. Save what was added

One file, tagged with the model, where it ran and when.
""")

C("""
import transformers
where = "colab" if IN_COLAB else platform.node()
result = {"study": "explore-add", "format": 2, "model": MODEL, "where": where, "when": time.strftime("%Y-%m-%d %H:%M"),
          "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "torch": torch.__version__, "transformers": transformers.__version__,
          "reading_check": "Yes or No to 'does the text say this?', with and without the added sentence", "moved_threshold": 0.5,
          "rating": "expected rating over the digits 1 to 5, average of 'wrong' and reversed 'acceptable'", "writer_temperature": 1.0,
          "data_built": params["built"], "code_commit": params["code_commit"], "new_seeds": NEW_SEEDS, "additions": new}
name = "%s/explore-add_%s_%s_%s.json" % (OUT, MODEL.split("/")[-1], where, time.strftime("%Y%m%d-%H%M"))
json.dump(result, open(name, "w"), indent=1)
print("saved", name)
""")

M("""
## 5. Contribute it

In Colab the file above is sent to the public dataset (set `CONTRIBUTE = False` to keep it to yourself; on your own machine set it to `True` to send). It goes in as a **pull request** that adds
one file under `contributions/`; it changes nothing else. The project's PC picks it up, has its panel of models rate your additions, and walks on from the ones the models split on most.
You need a free Hugging Face account and a token with write access to pull requests: in Colab, add it under
the key icon (Secrets) as `HF_TOKEN`; elsewhere set the `HF_TOKEN` environment variable. Whatever you send is public, under the dataset's CC BY 4.0 licence.
""")

C("""
CONTRIBUTE = IN_COLAB            # in Colab the result is sent; set False to keep it to yourself
if CONTRIBUTE:
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if IN_COLAB and not token:
        from google.colab import userdata
        try:
            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None
    RECEIVER = ""                    # the address of the project's receiver (space/app.py) once it is hosted; empty until then
    if not token and not RECEIVER:
        print("Not sent: no Hugging Face token. Add one under the key icon (Secrets) as HF_TOKEN, allow this notebook to use it, and run this cell again.")
    elif not token:                  # no account needed: the receiver checks the file and opens the pull request
        import urllib.request, urllib.error
        req = urllib.request.Request(RECEIVER, data=open(name, "rb").read(),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(4):     # the receiver sleeps when unused and takes a minute to wake
            try:
                print("sent through the receiver:", json.loads(urllib.request.urlopen(req, timeout=120).read()))
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:300]
                if e.code in (400, 413, 429):
                    print("not accepted:", body); break
                print("receiver not ready (%d), trying again" % e.code); time.sleep(30)
            except Exception as e:
                print("receiver not reached (%s), trying again" % type(e).__name__); time.sleep(30)
        else:
            print("Not sent: the receiver did not answer. The file is saved here as", name)
    else:
        pr = HfApi(token=token).upload_file(path_or_fileobj=name, path_in_repo="contributions/" + os.path.basename(name), repo_id=REPO,
                                            repo_type="dataset", create_pr=True,
                                            commit_message="Contribution: %d additions rated by %s" % (len(new), MODEL.split("/")[-1]))
        print("sent as a pull request:", getattr(pr, "pr_url", pr))
else:
    print("not sent; set CONTRIBUTE = True to send", os.path.basename(name))
""")

nb = new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
out = os.path.join(HERE, "explore.ipynb")
if len(sys.argv) > 1 and sys.argv[1] == "run":
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": HERE}}).execute()
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and o.name == "stderr")]
nbformat.write(nb, out)
print("wrote", out, os.path.getsize(out) // 1024, "KB")
