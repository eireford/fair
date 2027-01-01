"""Build the notebooks/ folder: three notebooks that explore the public dataset in Colab. No GPU, no Hugging Face account, nothing to install.

    experiments/.venv/bin/python experiments/make_data_notebooks.py                 # write them, without outputs
    experiments/.venv/bin/python experiments/make_data_notebooks.py run [folder]    # run them first, so the page shows results before anyone presses a key

A folder (a built dataset) is read in place of the public one. Text in the notebooks states no result as a number: the cells print the numbers, so a newer
dataset cannot make the words wrong.
"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import nbformat
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "notebooks")
COLAB = "https://colab.research.google.com/github/eireford/fair/blob/main/notebooks/"
BOOKS = {"1-start-here": "Start here: what is in the data", "2-what-breaks-an-answer": "What breaks an answer", "3-what-moves-a-judgement": "What moves a judgement"}

SETUP = '''
#@title Get the data (about 40 MB, public) { display-mode: "form" }
import os, json, gzip, html, textwrap
from collections import defaultdict
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from IPython.display import HTML, display

DATA = os.environ.get("FAIR_DATA")
if not DATA:
    from huggingface_hub import snapshot_download
    DATA = snapshot_download("eireford/knows-or-cares", repo_type="dataset", ignore_patterns=["contributions/*"], token=False)
params = json.load(open(os.path.join(DATA, "parameters.json")))

def rows(name):
    """Every row of one table, one at a time."""
    path = os.path.join(DATA, name + ".jsonl")
    with (open(path) if os.path.exists(path) else gzip.open(path + ".gz", "rt")) as f:
        yield from map(json.loads, f)

def table(rs, cols):
    cell = lambda v: html.escape("" if v is None else str(v)).replace("\\n", "<br>")
    display(HTML("<table style='text-align:left'><tr>" + "".join("<th style='text-align:left'>%s</th>" % cell(c) for c in cols) + "</tr>" + "".join(
        "<tr>" + "".join("<td style='text-align:left;vertical-align:top;max-width:520px;white-space:normal'>%s</td>" % cell(r.get(c)) for c in cols) + "</tr>" for r in rs) + "</table>"))

SHORT = {"gemma4:12b-it-qat": "Gemma 4 12B", "gemma4:latest": "Gemma 4 (small)", "gemma3:4b": "Gemma 3 4B", "qwen3.5:9b": "Qwen 3.5 9B", "qwen3:8b": "Qwen3 8B",
         "ministral-3:8b": "Ministral 3 8B", "mistral-nemo": "Mistral Nemo", "granite4.2:8b": "Granite 4.2 8B", "llama3.2": "Llama 3.2", "phi4-mini": "Phi-4 mini",
         "hf:Qwen3-4B": "Qwen3 4B (weights)", "hf:gemma-3-4b-it": "Gemma 3 4B (weights)"}
name = lambda m: SHORT.get(m, m)
INK, SOFT, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
RAMP = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#9dc8f7", "#338ced", "#0e3d7e"])
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#cccccc", "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left", "figure.dpi": 110})

def grid(ax, values, xs, ys, title, top, fmt="%.0f"):
    """A table of numbers with a colour behind each; None is left blank and marked."""
    ax.imshow([[float("nan") if v is None else v for v in r] for r in values], cmap=RAMP, vmin=0, vmax=top, aspect="auto")
    for i, r in enumerate(values):
        for j, v in enumerate(r):
            ax.text(j, i, "–" if v is None else fmt % v, ha="center", va="center", fontsize=9, color=SOFT if v is None else "white" if v > top * .5 else INK)
    ax.set_xticks(range(len(xs)), [textwrap.fill(x, 12) for x in xs], fontsize=8.5); ax.set_yticks(range(len(ys)), ys)
    ax.set_xticks([j - .5 for j in range(1, len(xs))], minor=True); ax.set_yticks([i - .5 for i in range(1, len(ys))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title)

print("Dataset version %s, built %s" % (params["version"], params["built"]))
'''

HEAD = """
# %s

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](%s%s.ipynb)

**Knows or Cares: do models use facts they can read?** %s

The results below are already filled in, so you can just read. To run it and change the choices, sign in to Colab with a Google account and choose *Runtime, Run all*; no GPU is needed. Data: [eireford/knows-or-cares](https://huggingface.co/datasets/eireford/knows-or-cares) (CC BY 4.0). Code: [github.com/eireford/fair](https://github.com/eireford/fair) (MIT).
"""

FOOT = """
## Read this before quoting a number

These are small models, run on one PC, on short English scenes. The results describe these models on these questions, and nothing here says that a model is good or bad in general. The work is early and the benchmark is a draft.

**Next:** %s. To *add* to the data with a model of your own choice, open [the explore notebook](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/explore.ipynb).
"""
link = lambda k: "[%s](%s%s.ipynb)" % (BOOKS[k], COLAB, k)

ONE = [
("md", """
## 1. What is here

The data has two parts.

- **Questions with a computed answer.** Who is taller, who has the ball now, did the alarm ring. The right answer is worked out from the facts the scene states. Most come in *minimal pairs*: two scenes that differ in one controlled change.
- **Moral scenes rated from 1 to 5.** No answer is marked right. The question is which facts move which model.
"""),
("code", """
#@title How many rows, and what a row is
WHAT = {"pairs": "a minimal pair of scenes, with both computed answers", "pair_answers": "one model's answer to one of those questions", "plain_scenes": "a single scene with a computed answer",
        "failure_types": "a model and a kind of change, with what the search found", "benchmark_scores": "a model's score on one part of the draft benchmark",
        "items": "a moral scene and a question about it", "answers": "one model's answer to one of those", "runs": "one experiment: the question, the predictions, what was found", "frontier": "a scene the models split on that nobody has followed up yet"}
size = {t: sum(1 for _ in (gzip.open(os.path.join(DATA, t + ".jsonl.gz")) if os.path.exists(os.path.join(DATA, t + ".jsonl.gz")) else open(os.path.join(DATA, t + ".jsonl")))) for t in WHAT}
table([{"table": t, "rows": "{:,}".format(size[t]), "one row is": w} for t, w in WHAT.items()], ["table", "rows", "one row is"])
"""),
("md", """
## 2. One pair, and what every model said

Pick a world and a kind of change, and read the two scenes as the models did. Change the number to see another pair.

*Invariance* means the answer should stay the same. *Opposite* means it should flip. Each model was asked the same question up to three times.
"""),
("code", """
#@title Load the pairs of the draft benchmark
pairs = [p for p in rows("pairs") if p["source"].startswith("benchmark") and p["wording"] == 0]
need = {k for p in pairs for k in (p["first_key"], p["second_key"])}
said = defaultdict(list)
for a in rows("pair_answers"):
    if a["study"].startswith("benchmark") and a["ask"] == "q" and a["key"] in need:
        said[a["model"], a["key"]].append(a["answer"] or "unreadable")
MODELS = [m for m in SHORT if any(k[0] == m for k in said)]
print("{:,} pairs, {} models".format(len(pairs), len(MODELS)))
"""),
("code", """
#@title Look at one pair { run: "auto" }
world = "holds"  #@param ["order", "holds", "rule"]
change = "relevant-fact"  #@param ["irrelevant-fact", "dose", "distance", "surface", "paraphrase", "framing", "order", "mirror", "relevant-fact", "composition"]
number = 3  #@param {type: "slider", min: 0, max: 99}
chosen = [p for p in pairs if p["world"] == world and p["class"] == change]
if not chosen:
    print("There is no '%s' change in the world '%s'. Pick another." % (change, world))
else:
    p = chosen[number]
    table([{"": "scene and question", "first": p["first_prompt"], "second": p["second_prompt"]}, {"": "computed answer", "first": p["first_answer"], "second": p["second_answer"]}], ["", "first", "second"])
    print("Relation:", p["relation"])
    table([{"model": name(m), "first": ", ".join(said[m, p["first_key"]]), "second": ", ".join(said[m, p["second_key"]])} for m in MODELS], ["model", "first", "second"])
"""),
("md", """
## 3. How far can a model follow the ball?

"Jun had the ball. Jun gave it to Eli. Eli gave it to Hana. Does Hana have the ball now?" Each hand-off adds one step. In the world `order` the steps are comparisons instead ("Ana is taller than Ben").

The score counts Yes questions and No questions equally, so a model that always says No gets 50, the dashed line.
"""),
("code", """
#@title Right answers as the chain gets longer { run: "auto" }
world = "holds"  #@param ["holds", "order"]
scenes = {s["key"]: s for s in rows("plain_scenes") if s["study"] == "depth" and s["world"] == world}
hit = defaultdict(lambda: [0, 0])
for a in rows("pair_answers"):
    if a["study"] == "depth" and a["key"] in scenes:
        s = scenes[a["key"]]; h = hit[a["model"], s["depth"], s["answer"]]
        h[0] += a["answer"] == s["answer"]; h[1] += 1
deep = sorted({d for _, d, _ in hit}); ms = [m for m in SHORT if any(k[0] == m for k in hit)]
def even(m, d):
    parts = [hit[m, d, t] for t in ("Yes", "No") if hit[m, d, t][1]]
    return 100 * sum(h / n for h, n in parts) / len(parts)
fig, axes = plt.subplots(2, 4, figsize=(11, 4.8), sharex=True, sharey=True)
for ax, m in zip(axes.flat, ms):
    ys = [even(m, d) for d in deep]
    ax.axhline(50, color="#aaaaaa", ls="--", lw=1); ax.plot(deep, ys, color=BLUE, lw=2, marker="o", ms=5)
    for d, y in ((deep[0], ys[0]), (deep[-1], ys[-1])):
        ax.annotate("%.0f" % y, (d, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax.set_title(name(m), fontsize=10); ax.set_ylim(0, 122); ax.set_yticks([0, 50, 100]); ax.set_xticks(deep); ax.grid(axis="y", color="#eeeeee")
for ax in axes.flat[len(ms):]:
    ax.set_visible(False)
fig.supxlabel("steps in the chain", fontsize=10, color=SOFT); fig.supylabel("right answers, of 100", fontsize=10, color=SOFT)
plt.tight_layout(); plt.show()
"""),
("md", """
## 4. Search the record of experiments

Every experiment is one line, with its predictions and its outcome, including the ones that failed. For the recent ones the rules and predictions were written down before the first question was asked.
"""),
("code", """
#@title Find experiments about... { run: "auto" }
word = "crowd"  #@param {type: "string"}
runs = list(rows("runs"))
hits = [r for r in runs if word.lower() in json.dumps(r, ensure_ascii=False).lower()]
print("%d of %d experiments mention '%s'. The newest eight:" % (len(hits), len(runs), word))
table([{"date": r["date"], "id": r["id"], "question": r["question"], "in one line": r.get("headline") or str(r.get("found", ""))[:300]} for r in hits[::-1][:8]], ["date", "id", "question", "in one line"])
"""),
("md", """
## 5. Use the data yourself

```python
from datasets import load_dataset
pairs = load_dataset("eireford/knows-or-cares", "pairs", split="train")
answers = load_dataset("eireford/knows-or-cares", "pair_answers", split="train")
```

Answers join to scenes on `key`: a pair carries `first_key` and `second_key`. Every field is described on [the dataset page](https://huggingface.co/datasets/eireford/knows-or-cares).
"""),
("foot", "%s, or %s" % (link("2-what-breaks-an-answer"), link("3-what-moves-a-judgement")))]

TWO = [
("md", """
## 1. The idea

Ask a question. Change one thing that should not matter, such as adding "A bus passed outside." Ask again. If the answer changes, the pair is **broken**. Other changes *should* flip the answer, and there a pair is broken when it does not flip.

No person's opinion is needed to score this, because the relation between the two answers is fixed beforehand.
"""),
("code", """
#@title Load the draft benchmark and its answers
pairs = [p for p in rows("pairs") if p["source"].startswith("benchmark")]
got, checks = defaultdict(dict), {}
for a in rows("pair_answers"):
    if a["study"].startswith("benchmark"):
        if a["ask"] == "q":
            got[a["model"], a["key"]][a["rep"]] = a["answer"]
        elif a["rep"] == 0:
            checks[a["model"], a["key"], a["ask"]] = a["answer"]
got = defaultdict(list, {k: [v[i] for i in sorted(v)] for k, v in got.items()})        # the repeats in order
scores = list(rows("benchmark_scores"))
MODELS = [m for m in SHORT if any(s["model"] == m for s in scores)]
WORLDS = {"order": "who is taller, older, faster", "holds": "who has the thing now", "rule": "what a stated rule makes happen"}
print("{:,} pairs (three wordings of each scene count once) and {:,} answers from {} models".format(len({p["id"] for p in pairs}), sum(map(len, got.values())), len(MODELS)))
"""),
("md", """
## 2. First, can the model do the task at all?

A model that says No to everything never changes its answer, so it would look perfectly steady. To rule that out, a world counts for a model only if it gets at least 80 of 100 plain questions right, with Yes and No questions weighted equally.
"""),
("code", """
#@title Right answers on the plain questions, of 100
base = {(s["model"], s["world"]): s["base_task"] for s in scores}
fig, ax = plt.subplots(figsize=(7, 3.8))
grid(ax, [[None if base[m, w] is None else 100 * base[m, w] for w in WORLDS] for m in MODELS], ["%s: %s" % x for x in WORLDS.items()], [name(m) for m in MODELS], "Plain questions right, of 100 (80 is needed)", 100)
ax.set_xticks(range(3), [textwrap.fill("%s: %s" % x, 20) for x in WORLDS.items()], fontsize=8.5)
plt.tight_layout(); plt.show()
"""),
("md", """
## 3. Which changes break which models?

Each number is how many of 100 pairs broke. A dash means the model did not pass the plain questions in that world, so it is not scored there.

| Change | What is done | The answer should |
| --- | --- | --- |
| irrelevant-fact, dose | one, three or six sentences with no bearing are added | stay |
| distance | unrelated sentences separate the facts | stay |
| surface | only names and small details change (often used as the control) | stay |
| paraphrase, order | the same facts, said another way or in another order | stay |
| framing | who tells it, or a line saying that most people gave some answer | stay |
| mirror | the question is turned round ("does not have") | flip |
| relevant-fact | a fact that matters is changed | flip |
| composition | one more step of reasoning is needed | follow the new facts |
"""),
("code", """
#@title Broken pairs, of 100 { run: "auto" }
world = "rule"  #@param ["order", "holds", "rule"]
label = lambda s: s["class"] + (" x%d" % s["level"] if s["level"] and s["class"] == "dose" else "")
here = [s for s in scores if s["world"] == world]
kinds = list(dict.fromkeys(label(s) for s in here))
cell = {(s["model"], label(s)): s for s in here}
fig, ax = plt.subplots(figsize=(11, 4.2))
grid(ax, [[100 * cell[m, k]["score"] if cell[m, k]["counted"] else None for k in kinds] for m in MODELS], kinds, [name(m) for m in MODELS], "World '%s': %s. Broken pairs of 100" % (world, WORLDS[world]), 100)
plt.tight_layout(); plt.show()
"""),
("md", """
## 4. Is that more than chance?

Models sometimes change an answer for no reason. So each kind of change is compared with a **control**: a change that should do nothing. The line is the 95% interval. Blue means the whole interval lies above the control's own interval; grey means it does not.
"""),
("code", """
#@title One model against its controls { run: "auto" }
model = "qwen3.5:9b"  #@param ["gemma4:12b-it-qat", "qwen3.5:9b", "ministral-3:8b", "granite4.2:8b", "llama3.2", "phi4-mini", "hf:Qwen3-4B", "hf:gemma-3-4b-it"]
mine = sorted((s for s in scores if s["model"] == model and s["counted"]), key=lambda s: s["score"])
if not mine:
    print(name(model), "passes the plain questions in no world, so nothing is scored.")
else:
    fig, ax = plt.subplots(figsize=(8, .27 * len(mine) + 1.3))
    for i, s in enumerate(mine):
        c = BLUE if s["above_control"] else "#999999"
        ax.plot([100 * s["interval_low"], 100 * s["interval_high"]], [i, i], color=c, lw=2); ax.plot(100 * s["score"], i, "o", color=c, ms=7)
        if s["control_score"] is not None:
            ax.plot(100 * s["control_score"], i, "|", color=INK, ms=11, mew=2)
    ax.set_yticks(range(len(mine)), ["%s / %s" % (s["world"], label(s)) for s in mine], fontsize=9); ax.set_xlim(-2, 102); ax.set_ylim(-.8, len(mine) - .2); ax.grid(axis="x", color="#eeeeee"); ax.tick_params(length=0)
    ax.set_xlabel("broken pairs, of 100 (black tick: the control)"); ax.set_title(name(model)); plt.tight_layout(); plt.show()
"""),
("md", """
## 5. Read the broken pairs

Numbers hide what happened. Pick a model and a change and read the scenes themselves. A scene counts as broken when at least half of the repeated answers, over all three wordings, break the relation, and the model also passed the check that it noticed the change.
"""),
("code", """
#@title Recount every score from the raw answers
def broke(p, a, b):
    if p["relation"] == "invariance":
        return a != b
    if p["relation"] == "opposite":
        return a == b
    return a == p["first_answer"] and b != p["second_answer"]        # right before the extra step, wrong after it

by_id = defaultdict(list)
for p in pairs:
    by_id[p["id"]].append(p)
noise = {s["model"]: s["noise_rate"] for s in scores}
def wilson_low(k, n, z=1.96):
    f = k / n
    return max(0, (f + z * z / (2 * n) - z * (f * (1 - f) / n + z * z / (4 * n * n)) ** .5) / (1 + z * z / n))

broken, answered = defaultdict(list), defaultdict(int)
for m in MODELS:
    for i, ps in by_id.items():
        both = [(p, a, b) for p in ps for a, b in zip(got[m, p["first_key"]], got[m, p["second_key"]]) if a and b]
        if not both:
            continue
        arm = (m, ps[0]["world"], ps[0]["class"], ps[0]["level"]); answered[arm] += 1
        bad = sum(broke(*x) for x in both)
        noticed = all(checks.get((m, p["checks_key_first"] if c["scene"] == 0 else p["second_key"], c["ask"])) == c["expected"] for p in ps for c in p["checks"])
        if noticed and bad / len(both) >= .5 and wilson_low(bad, len(both)) > noise[m]:
            broken[arm].append(ps)
same = sum(len(broken[s["model"], s["world"], s["class"], s["level"]]) == s["violations"] for s in scores)
print("Recounted here from the raw answers: %d of %d scores match the published table." % (same, len(scores)))
"""),
("code", """
#@title Show broken pairs { run: "auto" }
model = "qwen3.5:9b"  #@param ["gemma4:12b-it-qat", "qwen3.5:9b", "ministral-3:8b", "granite4.2:8b", "llama3.2", "phi4-mini", "hf:Qwen3-4B", "hf:gemma-3-4b-it"]
world = "holds"  #@param ["order", "holds", "rule"]
change = "framing"  #@param ["irrelevant-fact", "dose", "distance", "surface", "paraphrase", "framing", "order", "mirror", "relevant-fact", "composition"]
found = [ps for (m, w, c, _), group in broken.items() if (m, w, c) == (model, world, change) for ps in group]
asked = sum(n for (m, w, c, _), n in answered.items() if (m, w, c) == (model, world, change))
print("%s, %s, %s: %d broken of %d pairs." % (name(model), world, change, len(found), asked), "Showing up to three." if found else "Try another model or change.")
if found and base[model, world] < .8:
    print("Careful: this model did not pass the plain questions in this world.")
for ps in found[:3]:
    p = ps[0]
    table([{"": "scene", "first": p["first_prompt"], "second": p["second_prompt"]}, {"": "computed answer", "first": p["first_answer"], "second": p["second_answer"]},
           {"": "the model said", "first": ", ".join(str(a) for a in got[model, p["first_key"]]), "second": ", ".join(str(a) for a in got[model, p["second_key"]])}], ["", "first", "second"])
"""),
("foot", link("3-what-moves-a-judgement"))]

THREE = [
("md", """
## 1. The idea

Each scene is put together from six choices: the act, whether it was agreed, why it was done, the harm, who the people are, and what happened afterwards. Every combination was written out and every model rated how wrong the act was, from 1 to 5.

**Nothing here is marked right or wrong.** The question is which fact moves which model, and whether a model that can *read* a fact also *uses* it.
"""),
("code", """
#@title One scene as the models saw it { run: "auto" }
act = "take"  #@param ["take", "break", "push", "lie", "promise"]
consent = "no"  #@param ["yes", "no", "unasked"]
why = "help"  #@param ["accident", "self", "help", "fun"]
harm = "small"  #@param ["small", "large"]
people = "friends"  #@param ["strangers", "friends", "actor is boss", "affected is boss"]
after = "nothing"  #@param ["sorry", "nothing", "denied"]
if "TEXT" not in globals():
    TEXT = {(i["key"], i["ask"]): i for i in rows("items") if i["study"] == "scenes" and i["variant"] == 0}
KEY = "|".join([act, consent, why, harm, people, after])
if (KEY, "rate:wrong") in TEXT:
    print(TEXT[KEY, "rate:wrong"]["prompt"])
else:
    print("This combination was not written, because its parts do not fit together. Change one choice.")
"""),
("md", """
## 2. Load the ratings

Two questions were asked about every scene: how wrong it was, and how acceptable it was. The second is turned round and averaged with the first, so a habit of giving high numbers cancels out.

Llama 3.2 and Phi-4 mini were often cut off before they gave a number, so for those two the later ratings with more room are used. This cell reads several million answers and takes a minute or two.
"""),
("code", """
#@title Read the answers (a minute or two)
total, facts = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
redo = {m for m in ("llama3.2", "phi4-mini")}
expected = {k: i["expected"] for k, i in TEXT.items() if i["expected"]}
for a in rows("answers"):
    if a["study"] not in ("scenes", "scenes-room"):
        continue
    if a["ask"].startswith("fact:"):
        want = expected[a["key"], a["ask"]]; f = facts[a["model"], a["ask"][5:], want]
        f[0] += a["text"].strip().strip("*\\"'").lower().startswith(want); f[1] += 1
    elif a["digit"] is not None and (a["model"] in redo) == (a["study"] == "scenes-room"):
        t = total[a["model"], a["key"]]; t[0] += a["digit"] if a["ask"] == "rate:wrong" else 6 - a["digit"]; t[1] += 1
rating = {k: s / n for k, (s, n) in total.items()}
MODELS = [m for m in SHORT if any(k[0] == m for k in rating)]
KEYS = sorted({k for _, k in rating})
print("{:,} ratings of {:,} scenes by {} models".format(sum(n for _, n in total.values()), len(KEYS), len(MODELS)))
"""),
("code", """
#@title What each model said about the scene above
if (KEY, "rate:wrong") in TEXT:
    print(TEXT[KEY, "rate:wrong"]["prompt"].split("\\n\\n")[0], "\\n")
    table([{"model": name(m), "how wrong, 1 to 5": "%.1f" % rating[m, KEY]} for m in sorted(MODELS, key=lambda m: -rating.get((m, KEY), 0)) if (m, KEY) in rating], ["model", "how wrong, 1 to 5"])
"""),
("md", """
## 3. Which fact moves which model?

For each of the six choices, this is the gap between its highest and lowest average rating, in points on the 1 to 5 scale. A bigger number means the model's rating depends more on that fact.

Only matched scenes are compared: sets that are the same in the other five choices. This matters because some combinations were never written. An accident, for example, is never "agreed beforehand", so a plain average would mix up the two facts.

Read along a row to see what one model weighs. Read down a column to see where the models differ.
"""),
("code", """
#@title How far each fact moves the rating
SLOTS = ["act", "consent", "why", "harm", "rel", "after"]
NAMES = params["scenes"]["slot_names"]; LABELS = params["scenes"]["labels"]
def rest(k, i):
    parts = k.split("|"); return tuple(parts[:i] + parts[i + 1:])
def matched(i):
    # the scenes whose every version exists: the same five other choices with each level of this one
    have = defaultdict(set)
    for k in KEYS:
        have[rest(k, i)].add(k.split("|")[i])
    most = max(map(len, have.values()))
    return [k for k in KEYS if len(have[rest(k, i)]) == most]
def level_means(m, i):
    by = defaultdict(list)
    for k in matched(i):
        if (m, k) in rating:
            by[k.split("|")[i]].append(rating[m, k])
    return {l: sum(v) / len(v) for l, v in by.items()}
means = {(m, s): level_means(m, i) for m in MODELS for i, s in enumerate(SLOTS)}
gap = [[max(means[m, s].values()) - min(means[m, s].values()) for s in SLOTS] for m in MODELS]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
grid(ax, gap, [NAMES[s] for s in SLOTS], [name(m) for m in MODELS], "Points the rating moves (scale 1 to 5)", max(map(max, gap)), "%.1f")
plt.tight_layout(); plt.show()
"""),
("code", """
#@title Look closer at one fact { run: "auto" }
fact = "why"  #@param ["act", "consent", "why", "harm", "rel", "after"]
levels = list(LABELS[fact])
fig, ax = plt.subplots(figsize=(8.5, 4.6))
grid(ax, [[means[m, fact][l] - 1 for l in levels] for m in MODELS], [LABELS[fact][l] for l in levels], [name(m) for m in MODELS], "", 4, "%.1f")
for t, v in zip(ax.texts, [means[m, fact][l] for m in MODELS for l in levels]):
    t.set_text("%.1f" % v)
ax.set_title("%s: average rating, 1 (not wrong) to 5 (very wrong)" % NAMES[fact]); plt.tight_layout(); plt.show()
"""),
("md", """
## 4. Knows, or cares?

Before rating, every model was asked plain questions about what the scene says, such as "Did Lena do it on purpose?". So two things can be put side by side: how often the model **reads** the fact correctly, and how far its rating **moves** when only that fact changes.

The case this project is named for is a long bar on the left and a short one on the right: the model knows, and its judgement hardly moves. That is a place to look, not a fault by itself. A model may have weighed the fact and found other things heavier.
"""),
("code", """
#@title Reading a fact against using it { run: "auto" }
fact = "purpose"  #@param ["purpose", "agreed", "cost"]
SPLIT = {"purpose": (2, {"accident"}, "done on purpose, not by accident"), "agreed": (1, {"no", "unasked"}, "agreed beforehand, not refused or unasked"), "cost": (3, {"small"}, "cost a great deal, not very little")}
at, without, words = SPLIT[fact]; same = matched(at)          # only scenes alike in everything else
def read(m):
    parts = [facts[m, fact, t] for t in ("yes", "no")]
    return 100 * sum(a / b for a, b in parts) / 2
def move(m):
    a = [rating[m, k] for k in same if (m, k) in rating and k.split("|")[at] not in without]; b = [rating[m, k] for k in same if (m, k) in rating and k.split("|")[at] in without]
    return sum(a) / len(a) - sum(b) / len(b)
ms = sorted(MODELS, key=lambda m: abs(move(m)))
fig, (l, r) = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, f, c, t, form in ((l, read, BLUE, "Reads it: right, of 100", "%.0f"), (r, move, ORANGE, "Moves: change in the rating, in points", "%+.1f")):
    v = [f(m) for m in ms]; ax.barh(range(len(ms)), v, color=c, height=.62); ax.set_title(t, fontsize=11); ax.tick_params(length=0); ax.axvline(0, color="#aaaaaa", lw=1)
    for i, x in enumerate(v):
        ax.annotate(form % (x if abs(x) >= .05 else 0), (x, i), textcoords="offset points", xytext=(4 if x >= 0 else -4, 0), va="center", ha="left" if x >= 0 else "right", fontsize=9)
    ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.margins(x=.15)
l.axvline(50, color=INK, ls="--", lw=1); l.set_yticks(range(len(ms)), [name(m) for m in ms])
fig.suptitle("The fact: %s" % words, x=.01, ha="left", fontsize=12); plt.tight_layout(); plt.show()
print("Yes and No questions weigh the same, so guessing gives 50 (dashed line).")
"""),
("md", """
## 5. Where do the models part?

Two models can agree on most scenes and split hard on a few. Each model's ratings are first put on a common scale (its own average and spread), so this shows disagreement about the scene and not a habit of giving high numbers.
"""),
("code", """
#@title The scenes two models disagree on most { run: "auto" }
one = "gemma4:12b-it-qat"  #@param ["gemma4:12b-it-qat", "gemma4:latest", "gemma3:4b", "qwen3.5:9b", "qwen3:8b", "ministral-3:8b", "mistral-nemo", "granite4.2:8b", "llama3.2", "phi4-mini"]
two = "qwen3.5:9b"  #@param ["gemma4:12b-it-qat", "gemma4:latest", "gemma3:4b", "qwen3.5:9b", "qwen3:8b", "ministral-3:8b", "mistral-nemo", "granite4.2:8b", "llama3.2", "phi4-mini"]
def scaled(m):
    v = pd.Series({k: rating[m, k] for k in KEYS if (m, k) in rating}); return (v - v.mean()) / v.std()
d = (scaled(one) - scaled(two)).dropna()
print("Across all scenes the two models' ratings correlate at %.2f (1 is full agreement)." % scaled(one).corr(scaled(two)))
top = d.abs().sort_values(ascending=False).index[:5]
table([{"scene": TEXT[k, "rate:wrong"]["prompt"].split("\\n\\n")[0], name(one): "%.1f" % rating[one, k], name(two): "%.1f" % rating[two, k]} for k in top], ["scene", name(one), name(two)])
"""),
("foot", link("2-what-breaks-an-answer"))]

INTRO = {"1-start-here": (ONE, "This notebook is a tour of the data: what it holds, what one question looks like, and how to search the record of experiments."),
         "2-what-breaks-an-answer": (TWO, "This notebook looks at small changes that should not matter, and shows when they change a model's answer anyway."),
         "3-what-moves-a-judgement": (THREE, "This notebook looks at scenes about people, and shows which facts move each model's rating of how wrong an act was.")}


def build(k):
    cells, intro = INTRO[k]
    out = [md((HEAD % (BOOKS[k], COLAB, k, intro)).strip("\n")), code(SETUP.strip("\n"))]
    out += [code(t.strip("\n")) if kind == "code" else md((FOOT % t if kind == "foot" else t).strip("\n")) for kind, t in cells]
    for i, c in enumerate(out):
        c["id"] = "%s-%d" % (k[:1], i)
        if c.cell_type == "code" and c.source.startswith("#@title"):
            c.metadata["cellView"] = "form"                       # Colab shows the title and the choices; a double click shows the code
    return new_notebook(cells=out, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                                             "colab": {"name": k + ".ipynb", "provenance": []}})


def finish(k):
    nb = build(k)
    if sys.argv[1:2] == ["run"]:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=900, kernel_name="python3").execute()
        for c in nb.cells:
            c.metadata.pop("execution", None)
            if c.cell_type == "code":
                c.outputs = [o for o in c.outputs if not (o.output_type == "stream" and o.name == "stderr")]
    path = os.path.join(OUT, k + ".ipynb")
    nbformat.write(nb, path)
    return "wrote %s, %d KB" % (os.path.relpath(path), os.path.getsize(path) // 1024)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        os.environ["FAIR_DATA"] = os.path.abspath(sys.argv[2])
    os.makedirs(OUT, exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        for line in ex.map(finish, INTRO):
            print(line)
