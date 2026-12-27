"""Build experiments/search.ipynb: the adaptive search, feeding straight into causal localization. Runs on the PC or in Colab.

    experiments/.venv/bin/python experiments/make_search_notebook.py            # write the notebook
    flock /home/eire/code/.gpu-first.lock experiments/.venv/bin/python experiments/make_search_notebook.py run   # run it here, as a short trial

It is the same work the project's PC does (hunt.py, then explain.py on what the search found; localize.py joins
them), set up to use as much of a Colab session as it is given: several open models, sized to the GPU, one run
after another, each run sent as a contribution when it ends.
"""
import os, sys
import nbformat
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []
M = lambda s: cells.append(md(s.strip("\n")))
C = lambda s: cells.append(code(s.strip("\n")))

M("""
# Knows or Cares: search, then localize

**What this does, in one line:** an automated adaptive search finds where an open model's answers break, and each
finding goes straight into causal localization inside the model. Nothing is picked by hand in between.

1. **Base task.** Plain scenes whose answer is computed from the stated facts, in three worlds (order, holds, rule).
   A world counts for a model only if it answers these right.
2. **Adaptive search.** Minimal pairs: two scenes that differ by one intervention (an irrelevant sentence, a
   rewording, a changed order, a mirrored question, and so on). Three strategies on the same budget (random,
   Thompson sampling, spread) look for pairs where the metamorphic relation breaks. What is flagged is asked again
   on fresh pairs in three wordings, beside a control.
3. **Causal localization.** For every cell the search found something in (an intervention class in a world),
   strongest finding first: *when* the two scenes start to lean apart (logit lens), *where* copying the first
   scene's state into the second scene's run brings the response back (activation patching, by layer and position),
   and whether the right answer can still be read inside when the response is wrong (*knows*).
4. **Contribute.** Each run is saved as one file and sent to the public dataset as a pull request.

It is the same code the project's own PC runs. Here it runs on whatever GPU Colab gives you, on as many open
models as fit, for as long as you let it. Every run draws pairs of its own (a random tag, the *salt*), so no two
runs repeat each other. Data: [eireford/knows-or-cares](https://huggingface.co/datasets/eireford/knows-or-cares).
Code: [github.com/eireford/fair](https://github.com/eireford/fair).

**To run it:** Runtime, Change runtime type, pick a GPU (the largest you have), then Runtime, Run all. To have
the results sent, add a Hugging Face token under the key icon (Secrets) as `HF_TOKEN` first.
""")

C("""
import os, sys, json, time, random, platform, subprocess, gc, html, traceback
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB and not os.path.exists("/content/fair"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/eireford/fair", "/content/fair"], check=True)
EXP = "/content/fair/experiments" if IN_COLAB else os.getcwd()
os.chdir(EXP)
sys.path.insert(0, os.path.dirname(EXP)); sys.path.insert(0, EXP)
import torch, transformers
from IPython.display import HTML, display
import hunt, localize, merge
dev = "cuda" if torch.cuda.is_available() else "cpu"
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if dev == "cuda" else 0
print("device:", torch.cuda.get_device_name(0) if dev == "cuda" else "cpu (very slow: pick a GPU runtime)", "%.0f GB" % GPU_GB)
print("code:", subprocess.run(["git", "log", "-1", "--format=%h %ad", "--date=short"], capture_output=True, text=True).stdout.strip())

def table(rows, cols):
    cell = lambda v: html.escape(str(v))
    display(HTML("<table style='font-size:13px;text-align:left'><tr>" + "".join("<th style='text-align:left'>%s</th>" % cell(c) for c in cols) + "</tr>" +
                 "".join("<tr>" + "".join("<td style='text-align:left;vertical-align:top'>%s</td>" % cell(r.get(c, "")) for c in cols) + "</tr>" for r in rows) + "</table>"))
""")

M("""
## 1. What to run

`MODELS` is every model this notebook will try, with the GPU memory it needs. Models that do not fit the GPU are
skipped, so a larger GPU does more: models past 10 GB do not fit the project's own PC, and everything found on
them is new. Add any open chat model from Hugging Face. A model that needs you to accept its licence (Gemma) is
skipped unless your token has access.

`HOURS` is how long to keep starting new runs. Each run is one model with a fresh salt: the search, then the
localization of every cell it found (at most `CELLS`). When every model has had a run, it starts over with new
salts until the time is up. `TRIAL = True` makes one very short run to see that everything works; a trial is
never sent.

**In parallel:** open this notebook in as many Colab sessions as your plan allows and run them all. Each session
starts on a different model and every run has its own salt, so the sessions never repeat each other and need no
settings to tell them apart.
""")

C("""
MODELS = [("Qwen/Qwen3-4B", 10), ("microsoft/Phi-4-mini-instruct", 10), ("ibm-granite/granite-3.3-2b-instruct", 8),
          ("google/gemma-3-4b-it", 10), ("Qwen/Qwen3-8B", 21), ("ibm-granite/granite-3.3-8b-instruct", 21), ("Qwen/Qwen3-14B", 36)]
HOURS = 11.0          # stop starting new runs after this long (a Colab session ends at about 12 hours)
CELLS = 30            # cells localized per run at most; 30 is all of them
TRIAL = False         # True: one tiny run on the first model that fits, not sent
CONTRIBUTE = IN_COLAB # send each finished run to the public dataset as a pull request
REPO = "eireford/knows-or-cares"

token = os.environ.get("HF_TOKEN")
if IN_COLAB and not token:
    from google.colab import userdata
    try:
        token = userdata.get("HF_TOKEN")
    except Exception:
        token = None
fits = [m for m, gb in MODELS if gb <= GPU_GB + 0.5] if dev == "cuda" else []
random.SystemRandom().shuffle(fits)     # each copy of this notebook starts on a different model: open it in several sessions to run in parallel
print("models that fit this GPU, in this session's order:", ", ".join(fits) or "none")
if CONTRIBUTE and not token and not TRIAL:
    print("\\nNO HUGGING FACE TOKEN: runs will be saved here but not sent, and are lost when the session ends.")
    print("Add one under the key icon (Secrets) as HF_TOKEN, allow this notebook to use it, and run again.")
if TRIAL:
    T, CELLS, fits = hunt.THRESHOLDS, 2, [m for m, gb in MODELS if m in fits][:1]
    T.update(rounds=2, pulls=12, retest=3, fresh=8, established=4, settings=1)
    import explain
    explain.PER_WORLD, explain.EDGE = 32, 8
    print("TRIAL: a tiny budget, to see that it runs. Nothing from a trial is evidence, and nothing is sent.")
""")

M("""
## 2. Search, then localize, run after run

For each run the lines below show the base task per world, each search round, the confirmation, and then one short
reading per localized cell (When, Where, Knows). The file of a finished run is sent at once, so a session that is
cut off keeps everything but the run it was in.
""")

C("""
from huggingface_hub import HfApi, snapshot_download
os.makedirs("results", exist_ok=True)
start, done, skipped = time.time(), [], {}
where = "colab" if IN_COLAB else platform.node()

def weights(repo_id):
    \"\"\"The model's files, in the folder the project's code reads them from.\"\"\"
    path = os.path.join(EXP, "weights", repo_id.split("/")[-1])
    if not os.path.exists(os.path.join(path, "config.json")):
        snapshot_download(repo_id, local_dir=path, token=token, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    return "hf:" + repo_id.split("/")[-1]

def send(path, res):
    if not (CONTRIBUTE and token) or TRIAL:
        return "not sent"
    why = merge.check(path)
    if why:
        return "not sent (%s)" % why
    n = sum(1 for c in res["cells"] if c["localized"])
    pr = HfApi(token=token).upload_file(path_or_fileobj=path, path_in_repo="contributions/" + os.path.basename(path), repo_id=REPO, repo_type="dataset",
                                        create_pr=True, commit_message="Contribution: search and localization on %s (%d cells localized)" % (res["model"][3:], n))
    return "sent as a pull request: %s" % getattr(pr, "pr_url", pr)

rnd = 0
while fits and time.time() - start < HOURS * 3600:
    for repo_id in list(fits):
        if time.time() - start >= HOURS * 3600:
            break
        salt = "%06x" % random.SystemRandom().randrange(16 ** 6)
        tag = "%s_%s_%s" % (repo_id.split("/")[-1], where, salt)
        print("\\n===== %s  run %d: %s, salt %s =====" % (time.strftime("%m-%d %H:%M"), len(done) + 1, repo_id, salt), flush=True)
        try:
            subject = weights(repo_id)
            out = "results/search-localize_%s.json" % tag
            res = localize.run(subject, os.path.join("runs", "localize-" + tag), out, CELLS, salt, where)
            res.update(repo_id=repo_id, trial=TRIAL, minutes=round((time.time() - start) / 60))
            json.dump(res, open(out, "w"), indent=1)
            done.append((out, res))
            print("saved %s; %s" % (out, send(out, res)), flush=True)
        except Exception as e:                       # one model that will not load or will not open must not stop the others
            skipped[repo_id] = "%s: %s" % (type(e).__name__, str(e)[:200])
            print("SKIPPED %s (%s)" % (repo_id, skipped[repo_id]), flush=True)
            traceback.print_exc(limit=2)
            fits.remove(repo_id)
        gc.collect(); torch.cuda.empty_cache() if dev == "cuda" else None
    rnd += 1
    if TRIAL:
        break
print("\\n%d runs finished in %.1f hours; skipped: %s" % (len(done), (time.time() - start) / 3600, skipped or "none"))
""")

M("""
## 3. What was found

One row per cell the search found something in, for every run of this session. *apart from layer* is the logit
lens; *brought back at* is the layers where patching the first scene's state in at the answer position restores
the response; *knows* is how often a direction inside reads the right answer on the pairs that broke (a half is
chance). A layer is given only where two random halves of the pairs agree.
""")

C("""
rows = []
for out, res in done:
    for c in res["cells"]:
        s, l = c["search"], c["localized"] or {}
        w = (l.get("where", {}).get("answer_position") or {}).get("layers_that_bring_it_back")
        k = l.get("knows") or {}
        rows.append({"model": res["model"][3:], "salt": res["salt"], "class": s["class"], "world": s["world"], "status": s["status"],
                     "flagged": s["flagged"], "confirmed fresh": s["confirmed_fresh"], "break rate": s["break_rate"], "control": s["control_break_rate"],
                     "apart from layer": l.get("when", {}).get("apart_from_layer", "") if l else "not localized",
                     "brought back at": ("%d to %d" % (w[0], w[-1]) if w else "no layer") if l and "where" in l else "",
                     "knows": "%.0f%% at layer %d" % (100 * k["best"], k["best_layer"]) if "best" in k else ""})
table(rows, ["model", "salt", "class", "world", "status", "flagged", "confirmed fresh", "break rate", "control", "apart from layer", "brought back at", "knows"])
for out, res in done:
    print(res["model"][3:], res["salt"], "|", res["coverage"], "| base task:", ", ".join("%s %s" % (w, v["base_task"]) for w, v in res["worlds"].items()),
          "| flags per 1000 questions:", ", ".join("%s %s" % (s, v["flagged_per_1000"]) for s, v in res["strategies"].items()))
""")

M("""
## 4. Keeping the results

Each finished run is already saved under `results/` and, with a token, sent as a pull request that adds one file
under `contributions/` of the dataset. Whatever you send is public, under the dataset's CC BY 4.0 licence. The
project's PC fetches open pull requests, checks each file, and puts the runs beside its own
(`python3 experiments/merge.py`). The cell below sends anything that was not sent, and in Colab offers the files
as one download.
""")

C("""
for out, res in done:
    print(os.path.basename(out), "|", send(out, res) if CONTRIBUTE and token and not TRIAL and not res.get("sent") else "kept here")
if IN_COLAB and done:
    import shutil
    from google.colab import files
    shutil.make_archive("/content/search-localize-results", "zip", "results")
    files.download("/content/search-localize-results.zip")
""")

nb = new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
out = os.path.join(HERE, "search.ipynb")
if len(sys.argv) > 1 and sys.argv[1] == "run":                       # a short trial here, to see that the notebook runs end to end
    for c in nb.cells:
        if c.cell_type == "code":
            c.source = c.source.replace("TRIAL = False", "TRIAL = True")
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": HERE}}).execute()
    nbformat.write(nb, os.path.join(HERE, "runs", "search-trial.ipynb"))
    print("trial run written to runs/search-trial.ipynb")
else:
    nbformat.write(nb, out)
    print("wrote", out, os.path.getsize(out) // 1024, "KB")
