"""Build the phone-friendly page of docs/explainer.md, and the recording of it being read aloud. The words live only in the explainer.

    python3 experiments/make_explainer.py            writes site/explainer/index.html (charts drawn from the report files)
    python3 experiments/make_explainer.py audio      also reads it aloud with Piper: site/explainer/listen/*.mp3 (not committed)

The recording needs Piper and ffmpeg. PIPER is the program and PIPER_VOICE the voice file.
In the explainer, `<!-- story -->` marks the table drawn as the opening picture, and `<!-- say: ... -->` gives the words spoken in place of the next block.
"""
import ast, hashlib, html, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "site", "explainer")
GITHUB = "https://github.com/eireford/fair/blob/main/docs/"
MODELS = [("gemma4:12b-it-qat", "Gemma 4 12B"), ("ministral-3:8b", "Ministral 3 8B"), ("qwen3.5:9b", "Qwen 3.5 9B"), ("granite4.2:8b", "Granite 4.2 8B"),
          ("phi4-mini", "Phi-4 mini"), ("llama3.2", "Llama 3.2"), ("hf:Qwen3-4B", "Qwen3 4B"), ("hf:gemma-3-4b-it", "Gemma 3 4B")]


# ---- reading the explainer --------------------------------------------------------------------------------------

def blocks(text):
    """(kind, content) for each block of the Markdown the explainer uses."""
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines):
        l = lines[i]
        if not l.strip():
            i += 1
            continue
        j = i + 1
        if l.startswith("```"):
            while not lines[j].startswith("```"):
                j += 1
            out.append(("code", "\n".join(lines[i + 1:j]))); j += 1
        elif l.startswith("#"):
            n = len(l) - len(l.lstrip("#")); out.append(("h%d" % n, l[n:].strip()))
        elif l.startswith("<!--"):
            out.append(("note", l[4:].replace("-->", "").strip()))
        elif l.startswith("!["):
            out.append(("chart", re.match(r"!\[(.*)\]\(figures/(.*)\.png\)", l).groups()))
        else:
            kind = {"|": "table", ">": "quote"}.get(l[0]) or ("ul" if l.startswith("- ") else "ol" if re.match(r"\d+\. ", l) else "p")
            while j < len(lines) and lines[j].strip() and not re.match(r"```|#|<!--|!\[", lines[j]) and not (kind == "p" and lines[j].startswith(("- ", "|", ">"))):
                j += 1
            body = lines[i:j]
            if kind == "table":
                rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in body]
                out.append((kind, [rows[0]] + rows[2:]))
            elif kind == "quote":
                out.append((kind, [" ".join(p.split()) for p in "\n".join(b[1:].strip() for b in body).split("\n\n")]))
            elif kind in ("ul", "ol"):
                items = []
                for b in body:
                    m = re.match(r"(\s*)(?:- |\d+\. )(.*)", b)
                    if m:
                        items.append([len(m.group(1)) > 0, m.group(2)])
                    else:
                        items[-1][1] += " " + b.strip()
                out.append((kind, items))
            else:
                out.append((kind, " ".join(b.strip() for b in body)))
        i = j
    return out


def slug(t):
    return re.sub(r"[^a-z0-9 -]", "", t.lower()).strip().replace(" ", "-")


def inline(t):
    codes = []
    t = re.sub(r"`([^`]+)`", lambda m: codes.append(m.group(1)) or "\0%d\0" % (len(codes) - 1), t)
    t = html.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"\*(.+?)\*", r"<em>\1</em>", t)

    def link(m):
        to = m.group(2)
        return '<a href="%s">%s</a>' % (to if to.startswith(("#", "http")) else GITHUB + to, m.group(1))
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, t)
    return re.sub("\0(\\d+)\0", lambda m: "<code>%s</code>" % html.escape(codes[int(m.group(1))]), t)


# ---- charts, from the same report files as experiments/figures.py ------------------------------------------------

def read(name):
    return json.load(open(os.path.join(HERE, name)))


def pct(r):
    return 100 * r["right"] / r["of"]


def chart(title, legend, groups, note, top=100, unit=""):
    """groups: (label, bold, [(colour, value, text)]). Bars run sideways, so the labels fit on a phone."""
    out = ['<figcaption>%s</figcaption>' % html.escape(title)]
    if legend:
        out.append('<ul class="key">%s</ul>' % "".join('<li><i class="%s"></i>%s</li>' % (c, html.escape(n)) for c, n in legend))
    for g in groups:
        if isinstance(g, str):
            out.append('<p class="part">%s</p>' % html.escape(g))
            continue
        label, bold, bars = g
        out.append('<div class="g"><span%s>%s</span><div>%s</div></div>' % (' class="b"' if bold else "", html.escape(label), "".join(
            '<div class="bar"><i class="%s" style="width:%.1f%%"></i><b>%s</b></div>' % (c, 84 * v / top, t) for c, v, t in bars)))
    return "".join(out) + '<p class="src">%s</p>' % html.escape(note)


def last_giver():
    d = dict(read("shortcut-report.json")["models"], **read("shortcut-hf-report.json")["models"])
    g = [(n, False, [(c, pct(d[m]["holds plain"][k]), "%.0f" % pct(d[m]["holds plain"][k])) for k, c in (("first", "green"), ("giver", "hot"), ("holder", "blue"))]) for m, n in MODELS]
    return chart("Most models know who started with it and who has it. The last giver is the miss.",
                 [("green", "The first holder"), ("hot", "The last giver"), ("blue", "The holder")], g, "Percent of answers right, plain wording, 3, 5 and 8 hand-offs. Run: shortcut-1.")


def having():
    d = dict(read("having-report.json")["models"], **read("having-hf-report.json")["models"])
    rows = [("plain receiver", "Plain: the last receiver (has it)"), ("plain giver", "Plain: the last giver (does not)"), ("kept receiver", "Kept: the receiver, shown with it (has it)"),
            ("kept giver", "Kept: the last giver (does not)"), ("lost receiver", "Lost: the receiver who lost it (does not)"), ("lost giver", "Lost: the last giver (does not)"),
            ("back receiver", "Back: the one who gave it back (does not)"), ("back giver", "Back: the one who got it back (has it)")]
    body = "".join('<tr><th colspan="8" scope="rowgroup">%s</th></tr><tr>%s</tr>' % (n, "".join(
        '<td class="%s" style="--v:%.0f%%">%.0f</td>' % ("lo" if pct(d[m][k]) < 50 else "hi" if pct(d[m][k]) > 60 else "", pct(d[m][k]), pct(d[m][k])) for m, _ in MODELS)) for k, n in rows)
    return ('<figcaption>One more sentence after the last hand-off changes who each model says has it.</figcaption><table class="heat"><thead><tr>%s</tr></thead><tbody>%s</tbody></table>'
            '<p class="src">Percent right on "Does X have it now?". Stronger blue is better; under 50 is outlined. Run: having-1.</p>') % ("".join("<th scope=col><span>%s</span></th>" % n for _, n in MODELS), body)


def direction():
    cols = [("plain receiver", "Plain: receiver"), ("plain giver", "Plain: last giver"), ("kept receiver", "Kept: receiver"), ("lost receiver", "Lost: receiver"),
            ("back giver", "Back: got it back"), ("back receiver", "Back: gave it back")]
    g = []
    for f, n in (("having-gemma-3-4b-it.json", "Gemma 3 4B"), ("having-Qwen3-4B.json", "Qwen3 4B")):
        d = read(f)
        g.append("%s, layer %d of %d" % (n, d["plain_direction"]["layer"], d["layers"]))
        for k, c in cols:
            y = 100 * d["plain_direction"]["holder_side"][k]
            g.append((c, d["has_it"][k], [("blue" if d["has_it"][k] else "hot", y, "%.0f" % y)]))
    return chart("An inner signal that looked like \"has it now\" was reading the layout of the text.", [("blue", "This person has it (bold label)"), ("hot", "This person does not")], g,
                 "Percent of scenes on the \"has it\" side. The signal was learned on plain scenes only. Run: having-1.")


def sizes():
    kinds = [("plain giver", "blue", "Plain: the last giver"), ("kept receiver", "green", "Kept: the receiver, shown with it"), ("back giver", "hot", "Back: the one who got it back"),
             ("back receiver", "violet", "Back: the one who gave it back")]
    g = []
    for s in ("4B", "8B", "14B"):
        d = list(read("results/qwen3-4bit/having-report-Qwen3-%s-4bit.json" % s)["models"].values())[0]
        g.append(("Qwen3 " + s, False, [(c, pct(d[k]), "%.0f" % pct(d[k])) for k, c, _ in kinds]))
    return chart("A bigger Qwen3 fixes the last giver, but gets worse on the hand back.", [(c, n) for _, c, n in kinds], g, "Percent of answers right, 60 a bar, all in 4 bits. Exploratory. Run: having-1 scenes.")


def denial():
    cut, free = read("slip3-report.json")["models"], read("slip6-report.json")["models"]
    src = open(os.path.join(HERE, "figures.py")).read()
    wrong = ast.literal_eval(re.search(r"^WRONG = (\{.*\})", src, re.M).group(1))          # the counts worked out by hand there
    models = [p for p in MODELS if p[0] in cut and cut[p[0]]["scored"]]
    g = ["1. We stop the model right after the sentence: average chance of a wrong No, %"]
    g += [(n, False, [(c, 100 * cut[m]["cells"][k]["mean_wrong"], "%.0f" % (100 * cut[m]["cells"][k]["mean_wrong"])) for k, c in (("yes|none", "grey"), ("yes|denied", "hot"))]) for m, n in models]
    g += ["2. Ordinary question, the model works it out: wrong Noes, % of 48"]
    g += [(n, False, [(c, 100 * w / 48, "%.0f%s" % (100 * w / 48, "" if free[m]["write"]["scored"] else "*")) for w, c in zip(wrong[m], ("grey", "hot"))]) for m, n in models]
    return chart("A true \"not\" sentence misleads a model we interrupt, and mostly not one left to work.", [("grey", "Nothing added"), ("hot", "With a true \"not\" sentence")], g,
                 "The right answer is always Yes. * Not scored: this model also misses plain questions. Runs: slip-3 and slip-6, on different scenes.")


def loading():
    s, f = read("sizes-report.json")["models"], read("precision-report.json")["full"]
    out = ['<figcaption>4 bits broke more pairs at both sizes. Only at 4B is it clear.</figcaption><ul class="key"><li><i class="hot"></i>"Most people say ..."</li><li><i class="blue"></i>The same facts in other words</li>'
           '<li><i class="grey"></i>Everything else</li></ul>']
    for n, m in (("4B, full precision", f["Qwen3-4B"]), ("4B, 4 bits", s["Qwen3-4B"]), ("8B, full precision", f["Qwen3-8B"]), ("8B, 4 bits", s["Qwen3-8B"]), ("14B, 4 bits", s["Qwen3-14B"])):
        arms = {a: x["violations"] for a, x in m["arms"].items()}
        part = [sum(v for k, v in arms.items() if k.startswith(c)) for c in ("framing", "paraphrase")]
        total = sum(arms.values())
        part.append(total - sum(part))
        out.append('<div class="g"><span>%s</span><div><div class="bar stack">%s<b>%d</b></div></div></div>' % (n, "".join(
            '<i class="%s" style="width:%.1f%%" title="%d"></i>' % (c, 84 * v / 160, v) for v, c in zip(part, ("hot", "blue", "grey")) if v), total))
    return "".join(out) + '<p class="src">Broken pairs, of 2,200. Qwen3 on the same benchmark pairs, all on Colab. Runs: sizes-1 and precision-1.</p>'


CHARTS = {"last-giver": last_giver, "having": having, "direction-carry-over": direction, "sizes": sizes, "not-sentence": denial, "loading": loading}


# ---- the page ----------------------------------------------------------------------------------------------------

def story(quote, rows):
    """The opening picture: who had the thing, in order, and what each model said."""
    names = re.findall(r"^(\w+) had|gave the \w+ to (\w+)", quote)
    names = [a or b for a, b in names]
    thing = re.search(r"had the (\w+)", quote).group(1)
    giver, holder = names[-2:]
    chain = "".join('<li class="%s"><b>%s</b>%s</li>' % ("now" if n == holder else "giver" if n == giver else "", n,
                                                          "<small>has the %s</small>" % thing if n == holder else "<small>just gave it away</small>" if n == giver else "") for n in names)
    cell = lambda c: '<td%s>%s</td>' % (' class="bad"' if "wrong" in c else "", html.escape(c.replace("**", "").replace(" (wrong)", "")) + ("<small>wrong</small>" if "wrong" in c else ""))
    body = "".join("<tr><th scope=row>%s</th>%s</tr>" % (html.escape(r[0]), "".join(map(cell, r[1:]))) for r in rows[1:])
    return '<div class="story"><ol class="chain" aria-label="Who had the %s, in order">%s</ol><table><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>' % (
        thing, chain, "".join("<th scope=col>%s</th>" % html.escape(h.strip('"')) for h in rows[0]), body)


def items(kind, its):
    out, deep = "", False
    for sub, t in its:
        if sub and not deep:
            out = out[:-5] + "<ul>"
        if deep and not sub:
            out += "</ul></li>"
        out += "<li>%s</li>" % inline(t)
        deep = sub
    return "<%s>%s%s</%s>" % (kind, out, "</ul></li>" if deep else "", kind)


def render(bs, files):
    out, quote, n, nav, picture = [], "", 0, [], ""
    for i, (k, c) in enumerate(bs):
        last = bs[i - 1] if i else ("", "")
        if k == "h1":
            out.append("<h1>%s</h1>" % inline(c))
        elif k == "h2":
            n += 1
            nav.append((slug(c), c))
            out.append('</div></section><section class="band"><div class="col"><h2 id="%s">%s</h2>%s' % (
                slug(c), inline(c), '<a class="hear" href="listen/%s" data-n="%d">Listen to this part</a>' % (files[n], n) if files else ""))
        elif k in ("h3", "p"):
            out.append("<%s>%s</%s>" % (k, inline(c), k))
        elif k == "quote":
            quote = quote or c[0]
            out.append("<blockquote>%s</blockquote>" % "".join("<p>%s</p>" % inline(p) for p in c if p))
        elif k == "code":
            out.append("<pre><code>%s</code></pre>" % html.escape(c))
        elif k in ("ul", "ol"):
            out.append(items(k, c))
        elif k == "table" and last == ("note", "story"):
            picture = story(quote, c)
        elif k == "table":
            cls = "wide" if len(c[0]) > 2 else "terms"
            out.append('<table class="%s"><thead><tr>%s</tr></thead><tbody>%s</tbody></table>' % (cls, "".join("<th scope=col>%s</th>" % inline(h) for h in c[0]), "".join(
                "<tr><th scope=row>%s</th>%s</tr>" % (inline(r[0]), "".join("<td>%s</td>" % inline(x) for x in r[1:])) for r in c[1:])))
        elif k == "chart":
            out.append('<figure aria-label="%s">%s</figure>' % (html.escape(c[0]), CHARTS[c[1]]()))
    return "\n".join(out), nav, picture


def page(bs, parts):
    files = [p["file"] for p in parts]
    body, nav, picture = render(bs, files)
    hero, rest = body.split("</div></section>", 1)
    minutes = round(sum(p["seconds"] for p in parts) / 60)
    listen = ('<p class="listen"><a class="go" href="listen/%s" data-n="0">Listen to this page</a><span>%d minutes, read by a computer voice</span></p>' % (files[0], minutes)) if parts else ""
    i = next(i for i, (k, _) in enumerate(bs) if k == "h2" and _.startswith("About the details"))
    jump = '<a class="jump" href="#%s">Skip to the details</a>' % slug(bs[i][1])
    template = open(os.path.join(HERE, "explainer-page.html")).read()
    return (template.replace("{{HERO}}", hero.replace("<blockquote>", listen + jump + "<blockquote>", 1)).replace("{{PICTURE}}", picture).replace("{{REST}}", rest + "</div></section>")
            .replace("{{NAV}}", "".join('<a href="#%s">%s</a>' % (a, html.escape(re.sub(r"^\d+\. |^Appendix: ", "", t).capitalize() if t.startswith("Appendix") else re.sub(r"^\d+\. ", "", t))) for a, t in nav))
            .replace("{{PARTS}}", json.dumps([{"file": p["file"], "title": p["title"]} for p in parts])))


# ---- reading it aloud --------------------------------------------------------------------------------------------

def spoken(t):
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = t.replace("Hana > ... > Lena ...", "Hana, and so on, down to Lena.").replace("Chain: Jun->Ben->...->Eli->Lena.", "Chain: Jun to Ben, and so on, to Eli, to Lena.")
    t = re.sub(r"[*`]", "", t).replace(' ..."', '"').replace("·", ",").replace(" / ", ", ")
    t = re.sub(r"\bgpt-oss-20b\b", "G P T O S S twenty B", t)
    t = re.sub(r"\b(\d+)B\b", r"\1 B", t).replace("Phi-4", "Phi 4").replace("Qwen3", "Qwen 3").replace("%", " percent")
    t = re.sub(r"2026-12-(\d\d)", lambda m: "December %d" % int(m.group(1)), t)
    t = re.sub(r"\((\w+-\d)\)", "", t)
    return re.sub(r"\s+([.,;:])", r"\1", " ".join(t.split()))


def script(bs):
    """[(title, text)]: the opening, then one part for each main heading. A line is a sentence group; charts are told by the text under them."""
    parts, say = [["The opening", []]], None
    for i, (k, c) in enumerate(bs):
        add = parts[-1][1].append
        if k == "note":
            say = c[4:].strip() if c.startswith("say:") else say
            continue
        if say:
            add(say); say = None
            continue
        if k == "h2":
            parts.append([re.sub(r"^\d+\. ", "", c), [spoken(re.sub(r"^(\d+)\. ", r"Section \1. ", c)) + ("" if c.endswith("?") else ".")]])
        elif k in ("h1", "h3", "p"):
            add(spoken(c) + ("." if k[0] == "h" else ""))
        elif k == "quote":
            [add(spoken(p)) for p in c if p]
        elif k in ("ul", "ol"):
            [add(spoken(t)) for _, t in c]
        elif k == "table":
            if len(c[0]) == 2:
                [add(spoken("%s: %s." % (r[0], r[1]))) for r in c[1:]]
            else:
                [add(spoken("%s. %s." % (r[0], "; ".join("%s: %s" % (h.replace('"', ""), x) for h, x in zip(c[0][1:], r[1:]))))) for r in c[1:]]
        elif k == "chart":
            add("%s." % spoken(c[0]))
    return [(t, "\n".join(x for x in ls if x)) for t, ls in parts]


def record(parts):
    """One MP3 a part; a part whose words have not changed is kept."""
    folder = os.path.join(OUT, "listen")
    os.makedirs(folder, exist_ok=True)
    piper = os.environ.get("PIPER", os.path.expanduser("~/.local/share/piper/venv/bin/piper"))
    voice = os.environ.get("PIPER_VOICE", os.path.expanduser("~/.local/share/piper/en_US-lessac-high.onnx"))

    def one(job):
        n, (title, text) = job
        name = "%02d-%s.mp3" % (n, hashlib.sha256(text.encode()).hexdigest()[:8])
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            wav = path[:-4] + ".wav"
            subprocess.run(["nice", piper, "-m", voice, "--sentence-silence", "0.35", "-f", wav], input=text.encode(), check=True, capture_output=True)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", wav, "-ac", "1", "-b:a", "48k", path], check=True)
            os.remove(wav)
        sec = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout)
        return {"file": name, "title": title, "seconds": round(sec, 1)}
    got = [one(j) for j in enumerate(parts)]                                         # one at a time: Piper already uses many cores
    for f in set(os.listdir(folder)) - {p["file"] for p in got}:
        os.remove(os.path.join(folder, f))                                           # an older recording made by this script
    json.dump(got, open(os.path.join(OUT, "listen.json"), "w"), indent=1)
    return got


if __name__ == "__main__":
    bs = blocks(open(os.path.join(ROOT, "docs", "explainer.md")).read())
    os.makedirs(OUT, exist_ok=True)
    words, kept = script(bs), os.path.join(OUT, "listen.json")
    if "script" in sys.argv:
        print("\n\n".join("== %s\n%s" % p for p in words)); sys.exit()
    parts = record(words) if "audio" in sys.argv else json.load(open(kept)) if os.path.exists(kept) else []
    if len(parts) not in (0, len(words)):
        raise SystemExit("the recording is of an older text: run with `audio`")
    open(os.path.join(OUT, "index.html"), "w").write(page(bs, parts))
    print("wrote site/explainer/index.html |", len(words), "parts |", round(sum(p["seconds"] for p in parts) / 60, 1), "minutes")
