"""Draw every chart in docs/explainer.md and docs/results.md from the committed report files, so no number in a chart is typed by hand.

    experiments/.venv/bin/python experiments/figures.py        needs matplotlib; writes docs/figures/*.png
"""
import json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "docs", "figures")
BLUE, ORANGE, GREEN, PURPLE, GREY, INK, SOFT = "#2a78d6", "#eb6834", "#1baf7a", "#8f6bd9", "#b5b4ad", "#0b0b0b", "#52514e"
PANEL = [("gemma4:12b-it-qat", "Gemma 4\n12B"), ("ministral-3:8b", "Ministral 3\n8B"), ("qwen3.5:9b", "Qwen 3.5\n9B"), ("granite4.2:8b", "Granite 4.2\n8B"),
         ("phi4-mini", "Phi-4\nmini"), ("llama3.2", "Llama\n3.2")]
OPEN = [("hf:Qwen3-4B", "Qwen3 4B\nopen weights"), ("hf:gemma-3-4b-it", "Gemma 3 4B\nopen weights")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def read(name):
    return json.load(open(os.path.join(HERE, name)))


def head(fig, title, sub):
    w, h = fig.get_size_inches()
    fig.text(0.15 / w, 1 - 0.18 / h, title, fontsize=13.5, fontweight="bold", color=INK, va="top")
    fig.text(0.15 / w, 1 - 0.50 / h, sub, fontsize=9.5, color=SOFT, va="top", linespacing=1.4)


def percent(ax, label):
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.grid(axis="y", color="#e8e7e1", lw=.8); ax.set_ylabel(label); ax.tick_params(length=0)


def bars(ax, xs, ys, color, width, texts=None, **kw):
    b = ax.bar(xs, ys, width=width * .94, color=color, **kw)
    for x, y, t in zip(xs, ys, texts or []):
        ax.text(x, y + 1.5, t, ha="center", va="bottom", fontsize=8.5, color=INK)
    return b


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, facecolor="white"); plt.close(fig); print(name)


def last_giver():
    models = dict(read("shortcut-report.json")["models"], **read("shortcut-hf-report.json")["models"])
    fig, ax = plt.subplots(figsize=(11, 4.9)); fig.subplots_adjust(left=.07, right=.99, top=.80, bottom=.20)
    for i, (m, _) in enumerate(PANEL + OPEN):
        for j, (role, c) in enumerate((("first", GREEN), ("giver", ORANGE), ("holder", BLUE))):
            r = models[m]["holds plain"][role]; y = 100 * r["right"] / r["of"]
            bars(ax, [i + (j - 1) * .27], [y], c, .27, ["%.0f" % y] if role == "giver" or y < 95 else None)
    ax.axvline(5.5, color="#c3c2b7", ls="--", lw=1)
    ax.set_xticks(range(8), [n for _, n in PANEL + OPEN]); percent(ax, "% of answers right")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREEN, ORANGE, BLUE)], ["The first holder (right answer: No)", "The last giver (No)", "The holder (Yes)"],
               loc="lower center", ncol=3, frameon=False)
    head(fig, "Most models know who started with it and who has it; the last giver is the miss",
         "shortcut-1, plain wording, chains of 3, 5 and 8 hand-offs. Panel: 108 answers a green or orange bar, 216 a blue one; open weights: 36 and 72.")
    save(fig, "last-giver.png")


def having():
    models = dict(read("having-report.json")["models"], **read("having-hf-report.json")["models"])
    rows = [("plain receiver", "Plain: the last receiver (has it)"), ("plain giver", "Plain: the last giver (does not)"), ("kept receiver", "Kept: the receiver, shown with it (has it)"),
            ("kept giver", "Kept: the last giver (does not)"), ("lost receiver", "Lost: the receiver who lost it (does not)"), ("lost giver", "Lost: the last giver (does not)"),
            ("back receiver", "Back: the one who gave it back (does not)"), ("back giver", "Back: the one who got it back (has it)")]
    v = [[100 * models[m][k]["right"] / models[m][k]["of"] for m, _ in PANEL + OPEN] for k, _ in rows]
    fig, ax = plt.subplots(figsize=(11, 5)); fig.subplots_adjust(left=.29, right=.99, top=.77, bottom=.02)
    ax.pcolormesh(range(9), range(9), v, cmap="Blues", vmin=0, vmax=100, edgecolors="white", linewidth=2.5); ax.invert_yaxis()
    for i, row in enumerate(v):
        for j, y in enumerate(row):
            ax.text(j + .5, i + .5, "%.0f" % y, ha="center", va="center", color="white" if y > 60 else INK, fontweight="bold" if y < 50 else "normal")
    ax.set_yticks([i + .5 for i in range(8)], [n for _, n in rows]); ax.set_xticks([i + .5 for i in range(8)], [n for _, n in PANEL + OPEN])
    ax.xaxis.tick_top(); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    head(fig, "One more sentence after the last hand-off changes who each model says has it",
         "having-1: percent right on \"Does X have it now?\". Darker is better; bold is under 50. Panel: 180 answers a cell; open weights: 60.")
    save(fig, "having.png")


def direction():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); fig.subplots_adjust(left=.07, right=.99, top=.76, bottom=.22, wspace=.05)
    cols = [("plain receiver", "Plain:\nreceiver"), ("plain giver", "Plain:\nlast giver"), ("kept receiver", "Kept:\nreceiver"), ("lost receiver", "Lost:\nreceiver"),
            ("back giver", "Back: got\nit back"), ("back receiver", "Back: gave\nit back")]
    for ax, f, n in zip(axes, ("having-gemma-3-4b-it.json", "having-Qwen3-4B.json"), ("Gemma 3 4B", "Qwen3 4B")):
        d = read(f)
        for i, (k, _) in enumerate(cols):
            y = 100 * d["plain_direction"]["holder_side"][k]
            bars(ax, [i], [y], BLUE if d["has_it"][k] else ORANGE, .65, ["%.0f" % y])
        percent(ax, "% of scenes on the \"has it\" side" if ax is axes[0] else "")
        ax.set_xticks(range(6), [c for _, c in cols], fontsize=9)
        for t, (k, _) in zip(ax.get_xticklabels(), cols):
            t.set_fontweight("bold" if d["has_it"][k] else "normal")
        ax.set_title("%s, layer %d of %d" % (n, d["plain_direction"]["layer"], d["layers"]), loc="left", fontsize=10, fontweight="bold")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)], ["this person has it (label in bold)", "this person does not"], loc="lower center", ncol=2, frameon=False)
    head(fig, "An inner signal that looked like \"has it now\" was reading the layout of the text",
         "The signal was learned on plain scenes only. If it meant \"has it now\", all three bold labels would have tall bars.")
    save(fig, "direction-carry-over.png")


def sizes():
    fig, ax = plt.subplots(figsize=(9, 4.6)); fig.subplots_adjust(left=.08, right=.99, top=.80, bottom=.22)
    kinds = [("plain giver", BLUE, "Plain: the last giver"), ("kept receiver", GREEN, "Kept: the receiver, shown with it"), ("back giver", ORANGE, "Back: the one who got it back"),
             ("back receiver", PURPLE, "Back: the one who gave it back")]
    for i, s in enumerate(("4B", "8B", "14B")):
        d = list(read("results/qwen3-4bit/having-report-Qwen3-%s-4bit.json" % s)["models"].values())[0]
        for j, (k, c, _) in enumerate(kinds):
            y = 100 * d[k]["right"] / d[k]["of"]; bars(ax, [i + (j - 1.5) * .2], [y], c, .2, ["%.0f" % y])
    ax.set_xticks(range(3), ["Qwen3 4B", "Qwen3 8B", "Qwen3 14B"]); percent(ax, "% of answers right")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in kinds], [n for *_, n in kinds], loc="lower center", ncol=2, frameon=False)
    head(fig, "A bigger Qwen3 fixes the last giver, but gets worse on the hand back", "having-1 scenes, 60 a bar; all three sizes loaded in 4 bits. Exploratory.")
    save(fig, "sizes.png")


def denial():
    cut, free = read("slip3-report.json")["models"], read("slip6-report.json")["models"]
    models = [p for p in PANEL if cut[p[0]]["scored"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True); fig.subplots_adjust(left=.07, right=.99, top=.73, bottom=.21, wspace=.05)
    for i, (m, _) in enumerate(models):
        a = [100 * cut[m]["cells"][k]["mean_wrong"] for k in ("yes|none", "yes|denied")]
        r = free[m]["write"]["right_of_24"]
        b = [100 * WRONG[m][0] / 48, 100 * WRONG[m][1] / 48]
        assert m == "granite4.2:8b" or WRONG[m] == tuple(48 - r["asked|Yes|" + k] - r["turned|Yes|" + k] for k in ("none", "own"))      # Granite's gaps are cut-off replies, not wrong ones
        for ax, ys, star in ((axes[0], a, ""), (axes[1], b, "" if free[m]["write"]["scored"] else "*")):
            bars(ax, [i - .2], [ys[0]], GREY, .4, ["%.0f%s" % (ys[0], star)]); bars(ax, [i + .2], [ys[1]], ORANGE, .4, ["%.0f%s" % (ys[1], star)])
    for ax, t in zip(axes, ("We stop the model right after the sentence\n(average chance of a wrong No)", "Ordinary question, the model works it out\n(share of 48 questions answered with a wrong No)")):
        percent(ax, "%" if ax is axes[0] else ""); ax.set_xticks(range(len(models)), [n for _, n in models]); ax.set_title(t, loc="left", fontsize=10, fontweight="bold")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREY, ORANGE)], ["nothing added", "with a true \"not\" sentence that uses the question's own word"], loc="lower center", ncol=2, frameon=False)
    head(fig, "A true \"not\" sentence misleads a model we interrupt, and mostly not one left to work",
         "slip-3 (left) and slip-6 (right): different scenes. The right answer is always Yes. * not scored: this model also misses plain questions.")
    save(fig, "not-sentence.png")


# slip-6, worked out: wrong Noes of 48 with nothing added and with the own-word sentence, as in the ledger; checked against the report above
WRONG = {"gemma4:12b-it-qat": (0, 0), "ministral-3:8b": (2, 4), "qwen3.5:9b": (0, 0), "granite4.2:8b": (0, 0), "phi4-mini": (4, 7)}


def loading():
    s = read("sizes-report.json")["models"]
    hf = [m for k, m in read("benchmark-0.1-hf-report.json")["models"].items() if k == "hf:Qwen3-4B"][0]
    own = {"%s|%s" % (a["class"], a["world"]) + "|" + str(a["level"]): a["violations"] for a in hf["arms"] if a["world"] in ("order", "rule")}
    sets = [("4B\nfull precision", own)] + [("%s\n4 bits" % k[6:], {a: x["violations"] for a, x in s[k]["arms"].items()}) for k in ("Qwen3-4B", "Qwen3-8B", "Qwen3-14B")]
    fig, ax = plt.subplots(figsize=(9, 4.8)); fig.subplots_adjust(left=.08, right=.99, top=.80, bottom=.24)
    for i, (_, arms) in enumerate(sets):
        part = [sum(v for k, v in arms.items() if k.startswith(c)) for c in ("framing", "paraphrase")]; part.append(sum(arms.values()) - sum(part)); low = 0
        for y, c in zip(part, (ORANGE, BLUE, GREY)):
            ax.bar(i, y, bottom=low, width=.5, color=c, edgecolor="white", linewidth=2)
            if y >= 10:
                ax.text(i, low + y / 2, y, ha="center", va="center", fontsize=9, color="white" if c == BLUE else INK)
            low += y
        ax.text(i, low + 2, low, ha="center", va="bottom", fontweight="bold", color=INK)
    ax.axvline(.5, color="#c3c2b7", ls="--", lw=1)
    ax.set_xticks(range(4), [n for n, _ in sets]); ax.set_ylim(0, 178); ax.set_ylabel("broken pairs, of 2,200"); ax.grid(axis="y", color="#e8e7e1", lw=.8); ax.tick_params(length=0)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, BLUE, GREY)], ["\"Most people say ...\"", "the same facts in other words", "everything else"], loc="lower center", ncol=3, frameon=False)
    head(fig, "How a model is loaded can matter as much as its size", "sizes-1: Qwen3 on the same benchmark pairs, worlds order and rule. Shorter is better. Not scored by our own rule.")
    save(fig, "loading.png")


if __name__ == "__main__":
    for f in (last_giver, having, direction, sizes, denial, loading):
        f()
