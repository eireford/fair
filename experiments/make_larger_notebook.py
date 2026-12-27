"""Build experiments/larger.ipynb: the shortcut check and the tracking study on larger open models, for Colab.

    python3 experiments/make_larger_notebook.py            # write the notebook (standard library only)

The project's own PC holds models of about four billion parameters. This notebook runs the same two scripts
(shortcut.py and tracks.py, unchanged) on the sizes of one model family that fit whatever GPU it is given, smallest
first, and saves one tagged file a model (the study "shortcut-tracks"; merge.py reads and checks it).

The download sizes and memory needs in LADDER are the size of each model's weight files on Hugging Face (read
2026-12-26) plus room to run. The notebook does not import torch itself: each script runs as its own process, so
the GPU is empty again before the next model loads.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []


def M(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def C(s):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})


M("""
# Knows or Cares: does it hold as the model gets bigger?

**What this does, in one line:** it runs two of the project's experiments on open models too large for the
project's own PC, one size after another, to see whether what was found at four billion parameters is still there
at eight, fourteen and thirty-two.

What was found on the small models, in the who-has-it world ("Ben had the key. Ben gave the key to Omar. Omar gave
the key to Ana. Does Omar have the key now?"):

- **The last-giver error.** Models often say Yes for the person who has just given the thing away. It follows the
  role, not where the name sits in the text. Passive wording and shuffled comparisons also cost every model.
- **What is tracked inside.** In Gemma 3 4B the response follows "was given it", not "has it now": it says Yes
  about the holder and about everyone who passed the thing on. A direction inside does tell the holder from the
  last giver, but making it louder changes nothing. That is one model and one layout.

The two experiments, run here exactly as on the PC:

1. **The shortcut check** (`shortcut.py`): 1,008 scenes whose answers are computed from the stated facts, in
   layouts where a name's position and its role come apart. Read from outside: the response only.
2. **The tracking study** (`tracks.py`): five roles asked about (holder, last giver, middle, first holder,
   bystander). At the answer position, at every layer: which roles a direction can tell apart, beside a shuffled
   control; and a steering test with a random push of the same size as its control. Read from inside.

**Which runtime to choose.** Runtime, Change runtime type. Pick the GPU with the most memory you are offered, and
High-RAM if there is a switch for it. The notebook asks for an A100 with High-RAM by default; if you do not have
one, Colab says so and you can pick another. It looks at what it was given and runs every size that fits:

| GPU | Memory | What runs |
| --- | --- | --- |
| T4 (the free one) | 15 GB | Qwen3 0.6B, 1.7B, 4B: sizes at and below the PC's. Still useful: the smaller sizes are new, and 4B checks Colab against the PC |
| L4 | 22 GB | the above, and Qwen3 8B |
| A100 | 40 GB | the above, and Qwen3 14B (and Gemma 3 12B with a token) |
| A100 or H100 with 80 GB | 80 GB | the above, and Qwen3 32B (and Gemma 3 27B with a token) |

**To run it:** Runtime, Run all. Nothing else is needed for the Qwen3 models (Apache 2.0, no sign-in). On an A100
the Qwen3 sizes up to 14B are about 55 GB of downloads and should take well under an hour; this has not been
timed on Colab yet. Each model's weights are deleted when its run is done.

**Optional:** a Hugging Face token under the key icon (Secrets) as `HF_TOKEN`, with this notebook allowed to use
it. With a token each finished model is sent to the public dataset as a pull request, and the Gemma 3 sizes are
tried too (they need the Gemma licence accepted on the model's page with the same account). Without one, the
results are shown here and offered as a download at the end.

Data: [eireford/knows-or-cares](https://huggingface.co/datasets/eireford/knows-or-cares).
Code: [github.com/eireford/fair](https://github.com/eireford/fair). The questions are plain and harmless.
""")

C("""
import os, sys, json, glob, time, shutil, platform, subprocess, html
from importlib import metadata
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB and not os.path.exists("/content/fair"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/eireford/fair", "/content/fair"], check=True)
EXP = "/content/fair/experiments" if IN_COLAB else os.getcwd()
os.chdir(EXP)
sys.path.insert(0, os.path.dirname(EXP)); sys.path.insert(0, EXP)
from IPython.display import HTML, display

def version(pkg):
    try:
        return tuple(int(x) for x in metadata.version(pkg).split(".")[:2])
    except Exception:
        return (0, 0)
if IN_COLAB and (version("transformers") < (4, 56) or version("huggingface_hub") < (0, 30)):     # the scripts need a recent transformers
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "-U", "transformers", "huggingface_hub"], check=True)

def gpu():
    \"\"\"(name, memory in GB) of the first GPU, read without loading anything onto it; ("", 0) if there is none.\"\"\"
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return "", 0.0
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        name, mib = out.strip().splitlines()[0].rsplit(",", 1)
        return name.strip(), int(mib) / 1024
    except Exception:
        return "", 0.0
GPU, GPU_GB = gpu()
RAM_GB = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
DISK_GB = shutil.disk_usage(EXP).free / 2 ** 30
import shortcut, merge                                    # the project's own code; neither needs the GPU
HAS_TRACKS = os.path.exists(os.path.join(EXP, "tracks.py"))
print("GPU: %s" % ("%s, %.0f GB" % (GPU, GPU_GB) if GPU else "none (pick a GPU runtime: Runtime, Change runtime type)"))
print("memory: %.0f GB; free disk: %.0f GB" % (RAM_GB, DISK_GB))
print("transformers", metadata.version("transformers"), "| torch", metadata.version("torch"))
print("code:", subprocess.run(["git", "log", "-1", "--format=%h %ad", "--date=short"], capture_output=True, text=True).stdout.strip())
if not HAS_TRACKS:
    print("tracks.py is not in this copy of the code yet: only the shortcut check will run.")

def table(rows, cols):
    cell = lambda v: html.escape(str(v))
    display(HTML("<table style='font-size:13px;text-align:left'><tr>" + "".join("<th style='text-align:left'>%s</th>" % cell(c) for c in cols) + "</tr>" +
                 "".join("<tr>" + "".join("<td style='text-align:left;vertical-align:top'>%s</td>" % cell(r.get(c, "")) for c in cols) + "</tr>" for r in rows) + "</table>"))
""")

M("""
## 1. What to run

`LADDER` is the sizes this notebook knows: the model, the size of its download, and the GPU memory it needs
(the weights plus room to run). With `MODELS = None` it runs every Qwen3 size that fits this GPU, smallest first,
and the Gemma 3 sizes after them if there is a token. To choose yourself, list the names:
`MODELS = ["Qwen/Qwen3-14B"]`.

Qwen3 4B is run even though the PC has done it: if Colab's numbers match the PC's, the larger sizes can be read on
the same footing.
""")

C("""
LADDER = [  # model on Hugging Face, download in GB, GPU memory needed in GB, needs a licence accepted
    ("Qwen/Qwen3-0.6B", 1.4, 3, False), ("Qwen/Qwen3-1.7B", 3.8, 6, False), ("Qwen/Qwen3-4B", 7.5, 10, False),
    ("Qwen/Qwen3-8B", 15.3, 18, False), ("Qwen/Qwen3-14B", 27.5, 31, False), ("Qwen/Qwen3-32B", 61.0, 64, False),
    ("google/gemma-3-12b-it", 22.7, 26, True), ("google/gemma-3-27b-it", 51.1, 54, True)]
MODELS = None           # None: every size that fits. Or a list of names from LADDER
RUN_TRACKS = True       # the study inside the model; False runs the shortcut check only
KEEP_WEIGHTS = False    # False: delete each model's weights when its run is done, so the disk does not fill
CONTRIBUTE = IN_COLAB   # send each finished model to the public dataset as a pull request (needs a token)
REPO = "eireford/knows-or-cares"

token = os.environ.get("HF_TOKEN")
if IN_COLAB and not token:
    from google.colab import userdata
    try:
        token = userdata.get("HF_TOKEN")
    except Exception:
        token = None
if MODELS is None and os.environ.get("LARGER_MODELS"):
    MODELS = os.environ["LARGER_MODELS"].split(",")
chosen = MODELS is not None
plan, todo = [], []
for repo_id, download, need, gated in LADDER:
    if chosen and repo_id not in MODELS:
        continue
    why = ""
    if gated and not token:
        why = "needs a token and its licence accepted"
    elif GPU and need > GPU_GB + 0.5:
        why = "needs %d GB on the GPU, this one has %.0f" % (need, GPU_GB)
    elif not GPU and not chosen:
        why = "no GPU"
    elif download + 3 > RAM_GB:
        why = "needs %.0f GB of memory to load, this runtime has %.0f (choose High-RAM)" % (download + 3, RAM_GB)
    elif download + 2 > DISK_GB:
        why = "needs %.0f GB of disk, %.0f free" % (download + 2, DISK_GB)
    plan.append({"model": repo_id, "download": "%.1f GB" % download, "GPU memory": "%d GB" % need, "runs here": why or "yes"})
    if not why:
        todo.append(repo_id)
table(plan, ["model", "download", "GPU memory", "runs here"])
if chosen:
    for m in MODELS:
        if m not in [l[0] for l in LADDER]:
            print("not in LADDER, left out:", m, "(add a line for it with its download size and memory need)")
if not GPU and todo:
    print("No GPU: this will run on the processor, which is very slow for anything but the smallest size.")
if CONTRIBUTE and not token:
    print("\\nNo Hugging Face token: results are shown and saved here, not sent. They go when the session ends, so keep the download at the end.")
""")

M("""
## 2. Run each size

For each model: download the weights into `weights/`, run the shortcut check, run the tracking study, save one
file under `results/`, send it if there is a token, delete the weights. A model that fails is skipped and the next
one runs. Running this cell again picks up where it stopped: finished models are not run twice, and a shortcut
check that was cut off carries on from its last answered scene.

What the lines mean. Shortcut check: for each layout, how many scenes were answered right for each role asked
about (`giver` is the last giver; the right response for it is No). Tracking study: how often the model says Yes
for each role; how well a direction inside tells two roles apart on scenes it was not learned on, beside the same
with shuffled labels (a half is chance); where the roles sit between first holder and holder; and the steering
test.
""")

C("""
os.makedirs("results", exist_ok=True)
os.makedirs("runs", exist_ok=True)
where = "colab" if IN_COLAB else platform.node()
start, done, skipped = time.time(), {}, {}

def sh(args, env=None):
    \"\"\"Run one of the project's scripts as its own process, showing what it prints. Returns (exit code, last lines).\"\"\"
    p = subprocess.Popen([sys.executable] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    tail = []
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-12:]
        if line.strip() and not any(x in line for x in ("Warning", "it/s]", "s/it]", "Loading ")):      # no progress bars
            print("   ", line.rstrip(), flush=True)
    return p.wait(), tail

def weights(repo_id):
    \"\"\"The model's files, in the folder the project's code reads them from. Files already there are not fetched again.\"\"\"
    from huggingface_hub import snapshot_download
    path = os.path.join(EXP, "weights", repo_id.split("/")[-1])
    snapshot_download(repo_id, local_dir=path, token=token, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    return path

def send(path, res):
    mark = path + ".sent"
    if os.path.exists(mark):
        return "sent earlier"
    if not (CONTRIBUTE and token):
        return "not sent"
    why = merge.check(path)
    if why:
        return "not sent (%s)" % why
    from huggingface_hub import HfApi
    pr = HfApi(token=token).upload_file(path_or_fileobj=path, path_in_repo="contributions/" + os.path.basename(path), repo_id=REPO, repo_type="dataset",
                                        create_pr=True, commit_message="Contribution: shortcut check%s on %s" % (" and tracking study" if res.get("tracks") else "", res["model"][3:]))
    open(mark, "w").write(str(getattr(pr, "pr_url", pr)))
    return "sent as a pull request: %s" % getattr(pr, "pr_url", pr)

for repo_id in todo:
    name = repo_id.split("/")[-1]
    subject, folder, tfile = "hf:" + name, os.path.join("runs", "larger-" + name), os.path.join("runs", "larger-%s-tracks.json" % name)
    want_tracks = RUN_TRACKS and HAS_TRACKS
    old = [f for f in sorted(glob.glob("results/shortcut-tracks_%s_%s_*.json" % (name, where)))
           if json.load(open(f)).get("tracks") or not want_tracks]
    print("\\n===== %s  %s =====" % (time.strftime("%m-%d %H:%M"), repo_id), flush=True)
    if old:
        done[repo_id] = (old[-1], json.load(open(old[-1])))
        print("already done here: %s; %s" % (old[-1], send(*done[repo_id])))
        continue
    try:
        t0 = time.time()
        weights(repo_id)
        print("weights ready after %.0f minutes; the shortcut check: 1,008 scenes" % ((time.time() - t0) / 60), flush=True)
        code, tail = sh(["shortcut.py", "run", folder, subject])
        if code:
            raise RuntimeError("shortcut.py stopped: " + " | ".join(tail[-3:]))
        rep = shortcut.report(folder)["models"][subject]
        shortcut.show({"models": {subject: rep}})
        tracks = None
        if want_tracks:
            print("the tracking study: 1,000 scenes read at every layer, then the steering test", flush=True)
            if not os.path.exists(tfile):
                code, tail = sh(["tracks.py", "run", subject, tfile])
                if code:
                    print("tracks.py stopped; the shortcut check is kept: " + " | ".join(tail[-3:]))
            else:
                sh(["tracks.py", "show", tfile])
            tracks = json.load(open(tfile)) if os.path.exists(tfile) else None
        cond = subprocess.run([sys.executable, "-c", "import json, torch_ask; print(json.dumps(torch_ask.conditions(%r)))" % subject],
                              capture_output=True, text=True).stdout.strip().splitlines()
        res = {"study": "shortcut-tracks", "format": 1, "model": subject, "repo_id": repo_id, "where": where, "when": time.strftime("%Y-%m-%d %H:%M"),
               "conditions": json.loads(cond[-1]) if cond else {}, "minutes": round((time.time() - t0) / 60, 1),
               "code_commit": subprocess.run(["git", "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip(),
               "setup": json.load(open(os.path.join(folder, "setup.json"))), "shortcut": rep, "tracks": tracks}
        out = "results/shortcut-tracks_%s_%s_%s.json" % (name, where, time.strftime("%Y%m%d-%H%M"))
        json.dump(res, open(out, "w"), indent=1)
        done[repo_id] = (out, res)
        print("saved %s after %.0f minutes; %s" % (out, (time.time() - t0) / 60, send(out, res)), flush=True)
    except Exception as e:                           # one model that will not download or load must not stop the others
        skipped[repo_id] = "%s: %s" % (type(e).__name__, str(e)[:300])
        print("SKIPPED %s (%s)" % (repo_id, skipped[repo_id]), flush=True)
    if not KEEP_WEIGHTS and IN_COLAB:
        shutil.rmtree(os.path.join(EXP, "weights", name), ignore_errors=True)
print("\\n%d models done in %.1f hours; skipped: %s" % (len(done), (time.time() - start) / 3600, skipped or "none"))
""")

M("""
## 3. Across the sizes

One row per model, smallest first. Read down a column to see what changes with size.

- **holder right** and **last giver right**: the plain layout of the shortcut check. A model with the last-giver
  error has the first high and the second low.
- **passive** and **bystander**: the last giver again, in the two layouts that move the names around.
- **shuffled order**: comparisons stated in a random order, both ends asked about inside the chain.
- **says Yes: holder / last giver**: the tracking study's own scenes.
- **told apart inside**: how well a direction tells holder from last giver on fresh scenes, with the layer, and
  the same with shuffled labels in brackets. A half is chance.
- **amplified**: the response, holder and last giver scored evenly, as it is, then with that direction made
  louder, then with a random push of the same size. `meets` is whether it passed the thresholds written down
  before the first run (amplified at least 80%, the random push gaining at most 10 points).

These are single runs of one model family. A difference between two sizes is a lead to follow, not a result.
""")

C("""
share = lambda v: "%d/%d" % (v["right"], v["of"]) if v else ""
pct = lambda x: "%.0f%%" % (100 * x) if isinstance(x, (int, float)) else ""
rows = []
for repo_id, download, need, gated in LADDER:
    if repo_id not in done:
        continue
    res = done[repo_id][1]
    s, t = res["shortcut"], res.get("tracks") or {}
    p, st = t.get("pairs", {}).get("holder against giver", {}), t.get("steer", {})
    rows.append({"model": repo_id, "holder right": share(s["holds plain"].get("holder")), "last giver right": share(s["holds plain"].get("giver")),
                 "passive": share(s["holds passive"].get("giver")), "bystander": share(s["holds bystander"].get("giver")),
                 "shuffled order": share(s["order shuffled"].get("inside")),
                 "says Yes: holder / last giver": "%s / %s" % (pct(t["says_yes"]["holder"]), pct(t["says_yes"]["giver"])) if t else "",
                 "told apart inside": "%s at layer %s of %s (%s)" % (pct(p.get("test")), p.get("layer"), t.get("layers"), pct(p.get("shuffled"))) if p else "",
                 "amplified": "%s, then %s; random push %s; %s" % (pct(st.get("response")), pct(st.get("amplified")), pct(st.get("control")),
                                                                 "meets" if st.get("meets") else "does not meet") if st else ""})
table(rows, ["model", "holder right", "last giver right", "passive", "bystander", "shuffled order", "says Yes: holder / last giver", "told apart inside", "amplified"])

pc = json.load(open("shortcut-hf-report.json"))["models"]          # the PC's own run of the shortcut check, kept in the repository
for repo_id, (out, res) in done.items():
    theirs = pc.get(res["model"])
    if theirs:
        cells = [(c, r) for c in theirs for r in theirs[c]]
        same = sum(theirs[c][r]["right"] == res["shortcut"].get(c, {}).get(r, {}).get("right") for c, r in cells)
        print("%s against the PC's run: the same count in %d of %d rows%s" % (repo_id, same, len(cells), "" if same == len(cells) else
              "; a few scenes near the line can fall the other way on a different GPU: " + ", ".join(
                  "%s %s %s here, %s there" % (c, r, res["shortcut"].get(c, {}).get(r, {}).get("right"), theirs[c][r]["right"])
                  for c, r in cells if theirs[c][r]["right"] != res["shortcut"].get(c, {}).get(r, {}).get("right"))))
""")

M("""
## 4. Keeping the results

Each finished model is one small file under `results/`. With a token it has been sent as a pull request that adds
that one file under `contributions/` of the dataset; whatever is sent is public, under the dataset's CC BY 4.0
licence. The project's PC fetches open pull requests, checks each file, and puts the runs beside its own
(`python3 experiments/merge.py`). The cell below sends anything that was not sent, and in Colab offers the files as
one download.
""")

C("""
for repo_id, (out, res) in done.items():
    print(os.path.basename(out), "|", send(out, res))
if IN_COLAB and done:
    from google.colab import files
    shutil.make_archive("/content/shortcut-tracks-results", "zip", "results", ".", verbose=0)
    files.download("/content/shortcut-tracks-results.zip")
""")

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "accelerator": "GPU",
                   "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"}}}
for i, c in enumerate(nb["cells"]):
    c["id"] = "larger-%02d" % i
out = os.path.join(HERE, "larger.ipynb")
json.dump(nb, open(out, "w"), indent=1)
open(out, "a").write("\n")
print("wrote", out, os.path.getsize(out) // 1024, "KB")
