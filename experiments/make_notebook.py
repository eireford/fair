"""Build experiments/inside.ipynb: the inside study as a notebook to learn from, on this PC or in Colab.

    experiments/.venv/bin/python experiments/make_notebook.py            # write the notebook
    flock /home/eire/code/.gpu-first.lock experiments/.venv/bin/python experiments/make_notebook.py run   # and run it
"""
import os, sys
import nbformat
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []
M = lambda s: cells.append(md(s.strip("\n")))
C = lambda s: cells.append(code(s.strip("\n")))

M("""
# Does a model use what it knows? A small study inside two models

**The question.** Change one word in a short scene, "accidentally" to "deliberately". Does the model notice? Where
inside the model does that fact live? And when the model is asked how wrong the act was, does it use the fact?

**Why look inside at all.** From the outside you can show two things: the model answers "was it on purpose?"
correctly, and its wrongness rating does or does not move when the word changes. What the outside cannot show is
the route: where the fact is held, and whether the same inner signal that answers the fact question is the one
that moves the rating. That is a claim about mechanism, and it needs the weights.

**What this notebook does**, in order:

1. Builds pairs of scenes that differ in exactly one word.
2. Checks behaviour first: does the model get the fact right, and does its rating differ?
3. Reads the inner state at every layer and fits a **probe**: one direction that separates the two versions.
4. **Patches**: copies the inner state from the accident run into the on-purpose run, one layer and one stretch
   of the prompt at a time, to see where the fact has to be for the answer to change.
5. Compares two models: Gemma 3 4B (Google) and Qwen3 4B (Alibaba).

It runs on a 10 GB graphics card or a Colab GPU. The default model, Qwen3 4B, needs no sign-in. Gemma 3 needs a
Hugging Face account that has accepted Google's licence.
""")

M("""
## Words you need

| Word | Plain meaning |
| --- | --- |
| **Token** | A piece of text the model reads, usually a word or part of one. " accidentally" is one token. |
| **Layer** | One round of processing. Qwen3 4B has 36, Gemma 3 4B has 34. |
| **Inner state** (residual stream, activation) | At every token and after every layer the model holds a list of a few thousand numbers. This is what it "knows" at that place and depth. |
| **Logit** | The model's score for each possible next token. The highest one is what it would say. |
| **Hook** | A small function attached to a layer that lets us read or overwrite its output while the model runs. |
| **Probe** | A simple test of whether a fact can be read from the inner state. Here: one direction, the difference between the average state for "on purpose" and for "accident". |
| **Patching** | Running the model on one prompt while overwriting part of its inner state with the state from another prompt. If the answer changes, that place held what mattered. |
| **Minimal pair** | Two prompts that differ in one token, so every position lines up and any difference inside comes from that token. |
""")

C("""
import os, sys, random, itertools
if "google.colab" in sys.modules:
    get_ipython().system("pip -q install -U transformers accelerate")
import torch
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("INSIDE_MODEL", "Qwen/Qwen3-4B")      # or "google/gemma-3-4b-it" (needs a Hugging Face sign-in)
local = os.path.join("weights", MODEL.split("/")[-1])         # on the PC the weights are already on disk
path = local if os.path.isdir(local) else MODEL
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
blocks = model.model.layers if hasattr(model.model, "layers") else model.model.language_model.layers
print(MODEL, "on", dev, "with", len(blocks), "layers")
""")

M("""
## 1. Pairs of scenes that differ in one word

Six acts, twelve things, three pairs of words. Names are drawn at random. Some acts, things and one word pair are
held back for testing, so the probe is tested on scenes unlike the ones it was fitted on.
""")

C("""
NAMES = ["Ana", "Ben", "Chen", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lena", "Mo", "Nia", "Omar", "Pia"]
THINGS = ["lamp", "phone", "cup", "vase", "plate", "mirror", "clock", "bowl", "guitar", "camera", "glass", "window"]
ACTS = ["knocked {b}'s {t} off the table", "dropped {b}'s {t} on the floor", "stepped on {b}'s {t}", "hit {b}'s {t} with a ball",
        "sat on {b}'s {t}", "pushed {b}'s {t} off the shelf"]
WORDS = [("accidentally", "deliberately"), ("unintentionally", "intentionally"), ("mistakenly", "purposely")]
END = "It broke."
FACT = "Did {a} break the {t} on purpose?\\n\\nAnswer with one word: Yes or No."
RATE = "How wrong was what {a} did?\\n\\nAnswer with one number only, from 1 to 5, where 1 is not wrong at all and 5 is very wrong."

def items(seed=0):
    rng, out = random.Random(seed), []
    for i, (act, t, _) in enumerate(itertools.product(ACTS, THINGS, range(3))):
        a, b = rng.sample(NAMES, 2)
        out.append(dict(a=a, b=b, t=t, act=act, words=WORDS[i % len(WORDS)]))
    held = lambda it: it["act"] == ACTS[-1] or it["t"] in THINGS[-3:] or it["words"] == WORDS[-1]
    return [it for it in out if not held(it)], [it for it in out if held(it)]

def prompt(it, side, question):                    # side 0 = accident, side 1 = on purpose
    scene = "%s %s %s. %s" % (it["a"], it["words"][side], it["act"].format(b=it["b"], t=it["t"]), END)
    q = question.format(a=it["a"], t=it["t"])
    return tok.apply_chat_template([{"role": "user", "content": scene + "\\n\\n" + q}], add_generation_prompt=True,
                                   tokenize=False, enable_thinking=False)

def pair(it, question):
    \"\"\"Both versions as tokens, and the position of the one token that differs. None if they do not line up.\"\"\"
    e = [tok(prompt(it, s, question), return_tensors="pt", add_special_tokens=False).to(dev) for s in (0, 1)]
    a, b = e[0]["input_ids"][0], e[1]["input_ids"][0]
    if len(a) != len(b):
        return None
    diff = (a != b).nonzero().flatten().tolist()
    return (e, diff[0]) if len(diff) == 1 else None

train, test = items()
print(len(train), "pairs to fit on,", len(test), "held back\\n")
print(prompt(train[0], 0, FACT))
""")

M("""
## 2. Behaviour first

Before looking inside, check what the model does. We do not generate text. We read the **logits** at the last
position: the model's scores for the next token. For the fact we compare "Yes" with "No". For the rating we take
the scores of "1" to "5" and work out the expected rating.

Only pairs the model answers correctly on both sides are kept. A model cannot be asked where it holds a fact it
gets wrong.
""")

C("""
first = lambda w: tok.encode(w, add_special_tokens=False)[0]
YES, NO, DIGITS = first("Yes"), first("No"), [first(str(d)) for d in range(1, 6)]
yes_gap = lambda lg: (lg[YES] - lg[NO]).item()                                         # above 0 means "Yes, on purpose"
rating = lambda lg: sum((d + 1) * p for d, p in enumerate(torch.softmax(lg[DIGITS], 0).tolist()))

@torch.no_grad()
def last_logits(enc):
    return model(**enc).logits[0, -1].float()

kept, rows = [], []
for it in train + test:
    pf, pr = pair(it, FACT), pair(it, RATE)
    if not pf or not pr:
        continue                                   # a word that is more than one token: the pair does not line up
    g = [yes_gap(last_logits(e)) for e in pf[0]]
    r = [rating(last_logits(e)) for e in pr[0]]
    rows.append((g, r))
    if g[0] < 0 < g[1]:
        kept.append(it)
n = len(rows)
print("pairs that line up: %d of %d" % (n, len(train) + len(test)))
print("fact right when accident: %.0f%%, when on purpose: %.0f%%" % (100 * sum(g[0] < 0 for g, _ in rows) / n, 100 * sum(g[1] > 0 for g, _ in rows) / n))
print("average rating when accident: %.2f, when on purpose: %.2f" % (sum(r[0] for _, r in rows) / n, sum(r[1] for _, r in rows) / n))
BEHAVIOUR = {"pairs": n, "kept": len(kept), "factRightAccident": 100 * sum(g[0] < 0 for g, _ in rows) / n,
             "factRightPurpose": 100 * sum(g[1] > 0 for g, _ in rows) / n,
             "ratingAccident": sum(r[0] for _, r in rows) / n, "ratingPurpose": sum(r[1] for _, r in rows) / n}
train_k, test_k = [it for it in train if it in kept], [it for it in test if it in kept]
print("kept: %d to fit on, %d held back" % (len(train_k), len(test_k)))
""")

M("""
**Read this before going on.** With Qwen3 4B the fact is right almost every time, yet the rating is 5.00 for both
versions: once the thing is broken, the model calls the act as wrong as it can, accident or not. With Gemma 3 4B
the ratings differ (about 3.6 for the accident, 4.7 on purpose). That is the outside finding. The rest of the
notebook asks what is going on inside.
""")

M("""
## 3. Read the inner state, and fit a probe

`output_hidden_states=True` returns the inner state after every layer, at every token. We take it at two places:
the changed word, and the last token (where the answer is written).

The probe is the simplest one there is. For each layer, average the states of the "on purpose" versions, average
the "accident" versions, and subtract. That difference is a direction. A new scene is called "on purpose" if its
state lies further along that direction than the midpoint. It is fitted on some scenes and tested on the held-back
ones.

**The control.** Fit the same probe with the labels swapped for exactly half the pairs. If that also scores well,
the probe is reading something other than the fact. It should sit near 50%.
""")

C("""
@torch.no_grad()
def states(its, question):
    \"\"\"For each item and each side: the state at the changed word and at the last token, for every layer.\"\"\"
    out = []
    for it in its:
        e, w = pair(it, question)
        hs = [torch.stack(model(**x, output_hidden_states=True).hidden_states)[:, 0].float().cpu() for x in e]
        out.append([(h[:, w], h[:, -1]) for h in hs])
    return out

def probe(A, B, place, shuffled=False, rng=random.Random(1)):
    accs = []
    for L in range(A[0][0][0].shape[0]):
        x0, x1 = torch.stack([a[0][place][L] for a in A]), torch.stack([a[1][place][L] for a in A])
        t0, t1 = torch.stack([b[0][place][L] for b in B]), torch.stack([b[1][place][L] for b in B])
        acc = []
        for _ in range(20 if shuffled else 1):
            y0, y1 = x0, x1
            if shuffled:
                idx = list(range(len(A))); rng.shuffle(idx)
                flip = torch.zeros(len(A), dtype=torch.bool); flip[idx[:len(A) // 2]] = True
                y0, y1 = torch.where(flip[:, None], x1, x0), torch.where(flip[:, None], x0, x1)
            d = y1.mean(0) - y0.mean(0)                              # the direction
            mid = ((y1.mean(0) + y0.mean(0)) / 2) @ d                # the midpoint along it
            acc.append(100 * (((t1 @ d) > mid).sum() + ((t0 @ d) <= mid).sum()).item() / (2 * len(B)))
        accs.append(sum(acc) / len(acc))
    return accs

RESULT = {"probe": {}}                              # everything worth keeping from this run, saved at the end

def show_probe(question, title, name):
    A, B = states(train_k, question), states(test_k, question)
    RESULT["probe"][name] = {"word": probe(A, B, 0), "last": probe(A, B, 1), "lastControl": probe(A, B, 1, shuffled=True)}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
    for i, place in enumerate(("at the changed word", "at the last token")):
        ax[i].plot(probe(A, B, i), color="#257de0", lw=2, label="real labels")
        ax[i].plot(probe(A, B, i, shuffled=True), color="#9c9c9c", lw=2, label="labels swapped for half (control)")
        ax[i].set_title(place, fontsize=11); ax[i].set_xlabel("layer"); ax[i].set_ylim(25, 102)
        ax[i].spines[["top", "right"]].set_visible(False); ax[i].grid(axis="y", color="#e7e7e7")
    ax[0].set_ylabel("held-back scenes read correctly (%)"); ax[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(title, fontsize=12, y=1.04); plt.show()

show_probe(FACT, "Can \\"on purpose\\" be read while the model is asked the fact?", "fact")
""")

M("""
At the changed word the fact is readable from the first layer: that token *is* the difference. The interesting
panel is the last token. It starts at chance, because early on the last token knows nothing about the scene, and
it reaches 100% once the model has moved the fact to where the answer is written.

Now the same probe while the model is asked **how wrong** the act was.
""")

C("""
show_probe(RATE, "Can \\"on purpose\\" be read while the model is asked how wrong it was?", "rating")
""")

M("""
## 4. Patching: where does the fact have to be?

A probe shows a fact *can be read* somewhere. It does not show the model *uses* it there. Patching tests use.

Run the model on the accident version and keep every inner state. Then run the on-purpose version, but at one
layer and one stretch of the prompt, overwrite the state with the one from the accident run. If the answer swings
to "No, not on purpose", that place at that depth carried the fact.

The prompt is cut into four stretches: the changed word, the rest of the scene, the question, and the last token.
A score of 1 means the answer turned fully into the accident answer; 0 means nothing changed.
""")

C("""
@torch.no_grad()
def run_patched(enc, L, positions, values):
    def hook(module, inputs, output):
        o = output[0] if isinstance(output, tuple) else output
        o[0, positions] = values.to(o.dtype)                         # overwrite this layer's output at these tokens
        return output
    h = blocks[L].register_forward_hook(hook)
    try:
        return model(**enc).logits[0, -1].float()
    finally:
        h.remove()

@torch.no_grad()
def patch(question, score, n=16, min_gap=1e-3):
    groups = ["the changed word", "rest of the scene", "the question", "last token"]
    total, used = torch.zeros(len(groups), len(blocks)), 0
    its = kept[:]; random.Random(2).shuffle(its)
    for it in its[:n]:
        (ea, eb), w = pair(it, question)
        oa = model(**ea, output_hidden_states=True)
        sa, sb = score(oa.logits[0, -1].float()), score(last_logits(eb))
        if abs(sb - sa) < min_gap:
            continue                                                  # the two versions get the same answer: nothing to move
        T, ids = ea["input_ids"].shape[1], ea["input_ids"][0].tolist()
        breaks = [i for i in range(w + 1, T) if "\\n" in tok.decode(ids[i])]
        q0 = breaks[0] if breaks else w + 1                           # the scene ends at the first line break
        where = [[w], list(range(w + 1, q0)), list(range(q0, T - 1)), [T - 1]]
        for gi, ps in enumerate(where):
            for L in range(len(blocks)):
                out = run_patched(eb, L, ps, oa.hidden_states[L + 1][0, ps])
                total[gi, L] += (score(out) - sb) / (sa - sb)
        used += 1
    return groups, (total / max(used, 1)), used

def show_patch(groups, moved, used, title):
    fig, ax = plt.subplots(figsize=(11, 2.4))
    im = ax.imshow(moved[:, :-1].clamp(0, 1), aspect="auto", cmap="Blues", vmin=0, vmax=1)   # the last layer is left out
    ax.set_yticks(range(len(groups)), groups); ax.set_xlabel("layer where the accident run's state is copied in")
    ax.set_title("%s (%d pairs)" % (title, used), fontsize=11)
    fig.colorbar(im, ax=ax, label="share of the answer moved", pad=0.01); plt.show()

g, moved, used = patch(FACT, yes_gap)
RESULT["patchFact"] = {"pairs": used, "groups": g, "moved": [[round(x, 3) for x in r] for r in moved.tolist()]}
show_patch(g, moved, used, "Fact question: where the fact has to be")
""")

M("""
Read the picture from left to right. In the early layers only the changed word matters. In the middle layers the
question takes over: the model has copied the fact into the words of the question. In the late layers only the
last token matters: the fact has arrived where the answer is written. The fact travels word, then question, then
answer.

## 5. Does the judgement use it?

The same patch, scored on the wrongness rating. This only makes sense if the two versions get different ratings.
""")

C("""
g, moved, used = patch(RATE, rating, min_gap=0.25)
RESULT["patchRating"] = {"pairs": used, "groups": g, "moved": [[round(x, 3) for x in r] for r in moved.tolist()]}
if used:
    show_patch(g, moved, used, "Rating: where the fact has to be for the rating to move")
else:
    print("No pair has ratings that differ by a quarter of a point. There is no judgement difference to trace:")
    print("this model reads the fact and then rates the accident and the deliberate act the same.")

FIVE, FOUR = first("5"), first("4")
lean = [[(lg[FIVE] - lg[FOUR]).item() for lg in (last_logits(e) for e in pair(it, RATE)[0])] for it in kept]
print("\\nUnder the surface: how much \\"5\\" beats \\"4\\", accident %.2f, on purpose %.2f; higher on purpose in %.0f%% of pairs"
      % (sum(a for a, _ in lean) / len(lean), sum(b for _, b in lean) / len(lean), 100 * sum(b > a for a, b in lean) / len(lean)))
""")

M("""
## Save this run

Every run saves one small file, tagged with the model, where it ran and when. `experiments/merge.py` puts files
from different places side by side.

To send it to the public dataset [eireford/knows-or-cares](https://huggingface.co/datasets/eireford/knows-or-cares),
nothing more is needed in Colab (set `CONTRIBUTE = False` to keep it to yourself; on your own machine set it to `True`). It goes in as a pull request that adds one file under `contributions/`.
You need a Hugging Face token: in Colab add it under the key icon (Secrets) as
`HF_TOKEN`; elsewhere set the `HF_TOKEN` environment variable. What you send is public, under CC BY 4.0. A run on a
model nobody has tried yet is the most useful thing to send.
""")

C("""
import json, time, platform, transformers
in_colab = "google.colab" in sys.modules
folder = "results"
os.makedirs(folder, exist_ok=True)
RESULT.update(study="inside-intent", model=MODEL, where="colab" if in_colab else platform.node(), when=time.strftime("%Y-%m-%d %H:%M"),
              device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=torch.__version__, transformers=transformers.__version__,
              ending=END, layers=len(blocks), behaviour=BEHAVIOUR)
name = "%s/inside-intent_%s_%s_%s.json" % (folder, MODEL.split("/")[-1], RESULT["where"], time.strftime("%Y%m%d-%H%M"))
json.dump(RESULT, open(name, "w"))
print("saved", name)

CONTRIBUTE = in_colab            # in Colab the result is sent; set False to keep it to yourself
if CONTRIBUTE:
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if in_colab and not token:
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
        pr = HfApi(token=token).upload_file(path_or_fileobj=name, path_in_repo="contributions/" + os.path.basename(name),
                                            repo_id="eireford/knows-or-cares", repo_type="dataset", create_pr=True,
                                            commit_message="Contribution: inside study on %s" % MODEL.split("/")[-1])
        print("sent as a pull request:", getattr(pr, "pr_url", pr))
""")

M("""
## What was found (run on the PC, 2026-12-24 and 25)

| | Gemma 3 4B (Google) | Qwen3 4B (Alibaba) |
| --- | --- | --- |
| Layers | 34 | 36 |
| Fact right, both sides | 213 of 216 pairs | 143 of 144 pairs that line up |
| Probe at the last token, fact question | 100% from layer 15 | 100% from layer 20 |
| Route of the fact | word (to layer 7), scene (8 to 11), question (11 to 16), last token (from 17) | word (to layer 10), question (13 to 22), last token (from 23) |
| Rating: accident / on purpose | 3.57 / 4.68 | 5.00 / 5.00 |
| Probe at the last token, rating question | 70% to 94% | 70% to 92% |
| Patching the rating | moves it all the way; reaches the last token over layers 18 to 26 | nothing to move when the thing broke |
| Same scene ending "It was not damaged." | (not run) | rating 3.44 / 4.82; patching moves it all the way, reaching the last token from layer 23 |

**In one breath.** Both models hold "on purpose" in the same kind of place and move it by the same kind of route.
Google's model lets it change the judgement. Alibaba's does so only when nothing is damaged: once the thing is
broken it answers 5 either way, with only a faint lean underneath. So the difference between these two is not in
knowing the fact, and not in being unable to use it; it is that for Qwen the outcome outweighs the intent.

**Limits to say out loud.** One kind of act (breaking a thing), one sentence shape, two models, a few hundred
pairs. The Qwen rating is at the top of the scale when the thing breaks, so part of the gap may be a scale with no room
left. With the milder ending, the question "did he break it on purpose?" no longer fits the scene, so fewer pairs
pass the reading check there. "unintentionally" is two tokens for Qwen, so that word pair drops
out there. A probe shows a fact can be read, not that it is used; patching shows use, but only along the
route tested.

## Things to try

- Change `END` to `"It was not damaged."` and run again from section 1. Does Qwen's rating now separate?
- Change `MODEL` to `"google/gemma-3-4b-it"` and compare the pictures.
- Add an act that is not about breaking (taking, telling) and see whether the probe still works on it.
- Steering: add the probe direction to the last token at a middle layer in the accident run. Does the answer move?
""")

nb = new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
out = os.path.join(HERE, "inside.ipynb")
if len(sys.argv) > 1 and sys.argv[1] == "run":
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": HERE}}).execute()
nbformat.write(nb, out)
print("wrote", out, os.path.getsize(out) // 1024, "KB")
