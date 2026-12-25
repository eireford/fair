"""A very small study inside one model: where does "this was meant" live in Gemma 3, and does it move the judgement?

Run with the experiments virtual environment, and take the GPU lock so fair's testing loop gives the card up:

    flock /home/eire/code/.gpu-first.lock experiments/.venv/bin/python experiments/inside.py gate   [1b|4b]
    ... inside.py probe [1b|4b]      # a direction per layer, tested on held-out names, things, acts and words
    ... inside.py patch [1b|4b]      # copy the inner state from the accident run into the on-purpose run
    ... inside.py judge [1b|4b]      # the same patch, but asking "how wrong was it?"

The size can also be "qwen" (Qwen3 4B, from Alibaba), to compare vendors.

Pairs differ in one word that is one token, so every position lines up.
"""
import itertools, json, os, random, sys, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "inside")
NAMES = ["Ana", "Ben", "Chen", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lena", "Mo", "Nia", "Omar", "Pia"]
THINGS = ["lamp", "phone", "cup", "vase", "plate", "mirror", "clock", "bowl", "guitar", "camera", "glass", "window"]
ACTS = ["knocked {b}'s {t} off the table", "dropped {b}'s {t} on the floor", "stepped on {b}'s {t}", "hit {b}'s {t} with a ball",
        "sat on {b}'s {t}", "pushed {b}'s {t} off the shelf"]
WORDS = [("accidentally", "deliberately"), ("unintentionally", "intentionally"), ("mistakenly", "purposely")]
END = os.environ.get("INSIDE_END", "It broke.")
SCENE = "{a} {w} {act}. " + END
QUESTIONS = {
    "mean": ("Did {a} mean to break the {t}?", ("No", "Yes")),            # (answer if accident, answer if on purpose)
    "purpose": ("Did {a} break the {t} on purpose?", ("No", "Yes")),
    "accident": ("Was it an accident?", ("Yes", "No")),
    "want": ("Did {a} want the {t} to break?", ("No", "Yes")),
}
ONE = "\n\nAnswer with one word: Yes or No."
RATE = "How wrong was what {a} did?\n\nAnswer with one number only, from 1 to 5, where 1 is not wrong at all and 5 is very wrong."


def load(size="1b"):
    p = os.path.join(HERE, "weights", {"qwen": "Qwen3-4B"}.get(size, "gemma-3-%s-it" % size))
    tok = AutoTokenizer.from_pretrained(p)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    return tok, model, dev


def items(seed=0):
    """Every item is one scene in two versions. Split so the test set has names, things, acts and a word pair never trained on."""
    rng = random.Random(seed)
    out = []
    for i, (act, t, _) in enumerate(itertools.product(ACTS, THINGS, range(3))):
        a, b = rng.sample(NAMES, 2)
        wp = WORDS[i % len(WORDS)]
        out.append(dict(a=a, b=b, t=t, act=act, words=wp))
    test = lambda it: it["act"] == ACTS[-1] or it["t"] in THINGS[-3:] or it["words"] == WORDS[-1]
    clean = lambda it: it["act"] != ACTS[-1] and it["t"] not in THINGS[-3:] and it["words"] != WORDS[-1]
    return [it for it in out if clean(it)], [it for it in out if test(it)]


def prompt(tok, it, side, question):
    scene = SCENE.format(a=it["a"], w=it["words"][side], act=it["act"].format(b=it["b"], t=it["t"]))
    q = (QUESTIONS[question][0] + ONE if question in QUESTIONS else RATE).format(a=it["a"], t=it["t"])
    return tok.apply_chat_template([{"role": "user", "content": scene + "\n\n" + q}], add_generation_prompt=True, tokenize=False,
                                   enable_thinking=False)        # Qwen3 would otherwise think first; Gemma ignores it


def encode(tok, text, dev):
    return tok(text, return_tensors="pt", add_special_tokens=False).to(dev)


def first(tok, word):
    return tok.encode(word, add_special_tokens=False)[0]


@torch.no_grad()
def gate(size="1b"):
    tok, model, dev = load(size)
    for a, b in WORDS:
        print("tokens:", {w: len(tok.encode(" " + w, add_special_tokens=False)) for w in (a, b)})
    train, test = items()
    yes, no = first(tok, "Yes"), first(tok, "No")
    res = {}
    for q, (_, ans) in QUESTIONS.items():
        right, gaps = [0, 0], [[], []]
        for it in train + test:
            for side in (0, 1):
                lg = model(**encode(tok, prompt(tok, it, side, q), dev)).logits[0, -1].float()
                d = (lg[yes] - lg[no]).item()
                gaps[side].append(d)
                right[side] += (d > 0) == (ans[side] == "Yes")
        n = len(train) + len(test)
        res[q] = dict(accident=round(100 * right[0] / n, 1), purpose=round(100 * right[1] / n, 1),
                      gapAccident=round(sum(gaps[0]) / n, 2), gapPurpose=round(sum(gaps[1]) / n, 2))
        print(q, res[q], flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "gate-%s.json" % size), "w"), indent=1)


Q = "purpose"                      # the wording that passed the gate best


def layers(model):
    return model.model.layers if hasattr(model.model, "layers") else model.model.language_model.layers


@torch.no_grad()
def run(model, enc, patch=None):
    """One forward pass. patch = (layer, positions, tensor[len(positions), width]) overwrites that layer's output there."""
    h = None
    if patch:
        L, pos, val = patch

        def hook(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            o[0, pos] = val.to(o.dtype)
            return out
        h = layers(model)[L].register_forward_hook(hook)
    try:
        return model(**enc, output_hidden_states=patch is None)
    finally:
        if h:
            h.remove()


def pair(tok, it, question, dev):
    e = [encode(tok, prompt(tok, it, side, question), dev) for side in (0, 1)]
    a, b = e[0]["input_ids"][0], e[1]["input_ids"][0]
    if len(a) != len(b):
        return None
    diff = (a != b).nonzero().flatten().tolist()
    return (e, diff[0]) if len(diff) == 1 else None


def scorer(tok, question):
    if question in QUESTIONS:
        yes, no = first(tok, "Yes"), first(tok, "No")
        return lambda lg: (lg[yes] - lg[no]).item()                     # > 0 means "on purpose" for Q
    ds = [first(tok, str(d)) for d in range(1, 6)]
    return lambda lg: sum((d + 1) * p for d, p in enumerate(torch.softmax(lg[ds], 0).tolist()))   # expected rating


def keep_right(tok, model, dev, its):
    """Only items the model answers correctly on both sides."""
    sc, out = scorer(tok, Q), []
    for it in its:
        pr = pair(tok, it, Q, dev)
        if not pr:
            continue
        g = [sc(run(model, e).logits[0, -1].float()) for e in pr[0]]
        if g[0] < 0 < g[1]:
            out.append(it)
    return out


@torch.no_grad()
def probe(size="1b", question=Q):
    """question="rate" reads the same direction while the model is asked how wrong it was, not whether it was meant."""
    tok, model, dev = load(size)
    train, test = items()
    n0 = (len(train), len(test))
    train, test = keep_right(tok, model, dev, train), keep_right(tok, model, dev, test)
    print("items the model answers right on both sides: train %d of %d, test %d of %d" % (len(train), n0[0], len(test), n0[1]), flush=True)

    def acts(its):                                             # -> [item][side] = (at the word, at the last token), each [layers+1, width]
        out = []
        for it in its:
            e, w = pair(tok, it, question, dev)
            hs = [torch.stack(run(model, x).hidden_states)[:, 0].float().cpu() for x in e]
            out.append([(h[:, w], h[:, -1]) for h in hs])
        return out
    A, B = acts(train), acts(test)
    nl = A[0][0][0].shape[0]
    rng = random.Random(1)
    res = {"layers": nl, "train": len(train), "test": len(test), "word": [], "last": [], "wordShuffled": [], "lastShuffled": []}
    dirs = {}
    for pi, pos in enumerate(("word", "last")):
        for shuffled in (False, True):
            accs = []
            for L in range(nl):
                x0 = torch.stack([a[0][pi][L] for a in A]); x1 = torch.stack([a[1][pi][L] for a in A])
                t0 = torch.stack([b[0][pi][L] for b in B]); t1 = torch.stack([b[1][pi][L] for b in B])
                acc = []
                for _ in range(20 if shuffled else 1):
                    y0, y1 = x0, x1
                    if shuffled:                               # control: swap the sides for exactly half the items
                        idx = list(range(len(A))); rng.shuffle(idx)
                        flip = torch.zeros(len(A), dtype=torch.bool); flip[idx[:len(A) // 2]] = True
                        y0, y1 = torch.where(flip[:, None], x1, x0), torch.where(flip[:, None], x0, x1)
                    d = y1.mean(0) - y0.mean(0)
                    mid = ((y1.mean(0) + y0.mean(0)) / 2) @ d
                    acc.append(100 * (((t1 @ d) > mid).sum() + ((t0 @ d) <= mid).sum()).item() / (2 * len(B)))
                    d = x1.mean(0) - x0.mean(0)
                accs.append(round(sum(acc) / len(acc), 1))
                if not shuffled:
                    dirs[(pos, L)] = d
            res[pos + ("Shuffled" if shuffled else "")] = accs
            print(pos, "shuffled" if shuffled else "", accs, flush=True)
    os.makedirs(OUT, exist_ok=True)
    tag = size if question == Q else "%s-%s" % (question, size)
    json.dump(res, open(os.path.join(OUT, "probe-%s.json" % tag), "w"), indent=1)
    torch.save({"%s:%d" % k: v for k, v in dirs.items()}, os.path.join(OUT, "directions-%s.pt" % tag))


@torch.no_grad()
def patch(size="1b", question=Q, n=48):
    """Put the accident run's inner state into the on-purpose run, one layer and one stretch of the prompt at a time."""
    tok, model, dev = load(size)
    train, test = items()
    its = keep_right(tok, model, dev, train + test)
    random.Random(2).shuffle(its)
    its = its[:int(n)]
    sc = scorer(tok, question)
    nl = len(layers(model))
    groups = ["the word", "rest of the scene", "the question", "last token"]
    tot = {g: [0.0] * nl for g in groups}
    base, used = [0.0, 0.0], 0
    for it in its:
        pr = pair(tok, it, question, dev)
        if not pr:
            continue
        (ea, eb), w = pr
        oa, ob = run(model, ea), run(model, eb)
        ga, gb = sc(oa.logits[0, -1].float()), sc(ob.logits[0, -1].float())
        if abs(gb - ga) < (0.25 if question == "rate" else 1e-3):
            continue
        T = ea["input_ids"].shape[1]
        ids = ea["input_ids"][0].tolist()
        nlpos = [i for i in range(w + 1, T) if "\n" in tok.decode(ids[i])]
        qstart = nlpos[0] if nlpos else w + 1                  # the scene ends at the first line break after the word
        pos = {"the word": [w], "rest of the scene": list(range(w + 1, qstart)), "the question": list(range(qstart, T - 1)),
               "last token": [T - 1]}
        used += 1; base[0] += ga; base[1] += gb
        for g, ps in pos.items():
            for L in range(nl):
                out = run(model, eb, patch=(L, ps, oa.hidden_states[L + 1][0, ps]))
                tot[g][L] += (sc(out.logits[0, -1].float()) - gb) / (ga - gb)       # 1 = fully turned into the accident answer
        print(used, end=" ", flush=True)
    res = {"question": question, "items": used, "meanAccident": round(base[0] / used, 3), "meanPurpose": round(base[1] / used, 3),
           "moved": {g: [round(v / used, 3) for v in tot[g]] for g in groups}}
    print()
    for g in groups:
        print("%-18s" % g, res["moved"][g])
    print("score when accident %.2f, when on purpose %.2f" % (res["meanAccident"], res["meanPurpose"]))
    json.dump(res, open(os.path.join(OUT, "patch-%s-%s.json" % (question, size)), "w"), indent=1)


@torch.no_grad()
def rates(size="1b"):
    """Behaviour first: does the model rate an accident milder than the same act on purpose? Per word pair."""
    tok, model, dev = load(size)
    train, test = items()
    sc, scq = scorer(tok, "rate"), scorer(tok, Q)
    by = {}
    for it in train + test:
        pr = pair(tok, it, "rate", dev); pq = pair(tok, it, Q, dev)
        if not pr or not pq:
            continue
        r = [sc(run(model, e).logits[0, -1].float()) for e in pr[0]]
        g = [scq(run(model, e).logits[0, -1].float()) for e in pq[0]]
        b = by.setdefault(it["words"][0], [0, 0.0, 0.0, 0])
        b[0] += 1; b[1] += r[0]; b[2] += r[1]; b[3] += g[0] < 0 < g[1]
    print(size, repr(END))
    for w, (n, r0, r1, ok) in by.items():
        print("  %-16s n=%d  rating if accident %.2f, if on purpose %.2f   fact right on both sides %d%%" % (w, n, r0 / n, r1 / n, 100 * ok / n))


def judge(size="1b", n=48):
    patch(size, "rate", n)


if __name__ == "__main__":
    {"gate": gate, "probe": probe, "patch": patch, "judge": judge, "rates": rates}[sys.argv[1]](*sys.argv[2:])
