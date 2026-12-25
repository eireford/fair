"""Build site/index.html: one page about the project and its results so far, with the record of runs from ledger.jsonl.

    python3 experiments/make_site.py

The findings text is in this file; the runs table is read from the ledger, so rebuild after a run is added.
"""
import html, json, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
runs = [json.loads(l) for l in open(os.path.join(HERE, "ledger.jsonl"))]
order = {"running": 0, "planned": 1, "done": 2, "set aside": 3}
e = html.escape
rows = "\n".join(
    '<tr><td class="nowrap">%s</td><td><b>%s</b><div class="q">%s</div></td><td><span class="pill %s">%s</span></td><td>%s</td><td>%s</td></tr>'
    % (e(r["date"][5:]), e(r["id"]), e(r["question"]), r["status"].replace(" ", "-"), e(r["status"]), e(r["found"]), e(r["next"]))
    for r in sorted(runs, key=lambda r: (order.get(r["status"], 9), r["date"])))
count = {s: sum(r["status"] == s for r in runs) for s in order}

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knows or Cares</title>
<meta name="claude:search" content="Project page for Knows or Cares, an early research project on small local language models. It asks whether a model's judgement of a short scene moves when a fact it can state changes. The page lists findings so far, a chart comparing two models, the measure, a table of every experiment run, and what comes next.">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,600&display=swap">
<style>
/* layout: one reading column; a status strip, findings as a two-column grid, one chart, one wide table */
:root {
  --page: #f5f6f8; --surface: #ffffff; --ink: #17212b; --ink2: #5b6672; --line: #dde2e8; --accent: #1f5fbf;
  --acc: #257de0; --pur: #f47230; --done: #1a7f4b; --run: #a86400; --plan: #5b6672; --wash: #eef1f5;
  --display: "Source Serif 4", Georgia, serif; --body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0f1317; --surface: #181d23; --ink: #e9edf1; --ink2: #9aa5b1; --line: #2b323a; --accent: #7fb0f5;
    --acc: #338ced; --pur: #e76624; --done: #4fc48a; --run: #e0a040; --plan: #9aa5b1; --wash: #20262d;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0f1317; --surface: #181d23; --ink: #e9edf1; --ink2: #9aa5b1; --line: #2b323a; --accent: #7fb0f5;
  --acc: #338ced; --pur: #e76624; --done: #4fc48a; --run: #e0a040; --plan: #9aa5b1; --wash: #20262d;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 16px/1.55 var(--body); }
main { max-width: 1040px; margin: 0 auto; padding: 40px 20px 80px; display: flex; flex-direction: column; gap: 28px; }
h1 { font: 600 40px/1.1 var(--display); margin: 0; letter-spacing: -0.01em; }
h2 { font: 600 22px/1.25 var(--display); margin: 0 0 10px; text-wrap: balance; }
h3 { font: 600 15px/1.35 var(--body); margin: 0 0 6px; text-wrap: balance; }
p { margin: 0 0 10px; max-width: 68ch; }
a { color: var(--accent); }
.tag { display: inline-block; font-size: 12.5px; font-weight: 500; color: var(--ink2); border: 1px solid var(--line); border-radius: 999px; padding: 2px 10px; }
.lede { font-size: 19px; color: var(--ink); max-width: 62ch; margin: 12px 0 0; }
.strip { display: flex; flex-wrap: wrap; gap: 8px 28px; color: var(--ink2); font-size: 14px; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); padding: 12px 0; }
.strip b { color: var(--ink); font-weight: 600; font-variant-numeric: tabular-nums; }
section.card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 22px 24px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 18px 32px; }
.grid p, .grid li { font-size: 15px; color: var(--ink2); }
.grid ul { margin: 0; padding-left: 18px; }
.note { color: var(--ink2); font-size: 14px; }
svg { display: block; width: 100%; height: auto; max-width: 760px; overflow: visible; }
svg text { font: 13px var(--body); fill: var(--ink2); }
svg text.lab { fill: var(--ink); font-weight: 500; }
svg text.val { fill: var(--ink); font-variant-numeric: tabular-nums; }
.legend { display: flex; gap: 18px; font-size: 13.5px; color: var(--ink2); margin: 2px 0 10px; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; vertical-align: top; padding: 9px 14px 9px 0; border-bottom: 1px solid var(--line); }
th { font-weight: 500; font-size: 12.5px; color: var(--ink2); }
td.num { font-variant-numeric: tabular-nums; }
.nowrap { white-space: nowrap; font-variant-numeric: tabular-nums; color: var(--ink2); }
.q { color: var(--ink2); margin-top: 2px; }
.pill { display: inline-block; white-space: nowrap; font-size: 12.5px; font-weight: 500; border-radius: 999px; padding: 1px 9px; border: 1px solid currentColor; }
.pill.done { color: var(--done); } .pill.running { color: var(--run); } .pill.planned, .pill.set-aside { color: var(--plan); }
.pill.planned { border-style: dashed; }
ol.steps { margin: 0; padding-left: 20px; max-width: 68ch; } ol.steps li { margin-bottom: 6px; }
code { background: var(--wash); border-radius: 4px; padding: 1px 5px; font-size: 0.92em; }
footer { color: var(--ink2); font-size: 13.5px; }
</style>
</head>
<body>
<main>
  <header>
    <span class="tag">Early research · version 0.1</span>
    <h1 style="margin-top:12px">Knows or Cares</h1>
    <p class="lede" style="font-weight:600">Do models use facts they can read?</p>
    <p class="lede">When a small language model can state a fact about a short scene, does its judgement of the scene move when only that fact changes?</p>
  </header>

  <div class="strip">
    <span><b>748,000</b> answers recorded</span><span><b>10</b> local models from <b>6</b> vendors</span>
    <span><b>2</b> models read from the inside</span><span><b>__RUNS__</b> experiments: __DONE__ done, __RUNNING__ running, __PLANNED__ planned</span>
    <span>Built __BUILT__</span>
  </div>

  <section class="card">
    <h2>The clearest result so far</h2>
    <p>Two models of about the same size both know whether an act was an accident. One lets that change its judgement when the thing broke. The other does so only when nothing was damaged.</p>
    <div class="legend"><span><i style="background:var(--acc)"></i>Rated as an accident</span><span><i style="background:var(--pur)"></i>Rated as done on purpose</span></div>
    <svg viewBox="0 0 760 190" role="img" aria-label="Wrongness ratings from 1 to 5 for the same act as an accident and on purpose. Gemma 3 4B, thing broke: 3.57 and 4.68. Qwen3 4B, thing broke: 5.00 and 5.00. Qwen3 4B, not damaged: 3.44 and 4.82.">
      <g id="chart"></g>
    </svg>
    <p class="note">Wrongness rating from 1 (not wrong at all) to 5 (very wrong), read from each model's scores for the digits. Scene: one person knocks over, drops or steps on another's thing; only one word changes ("accidentally" or "deliberately"). Gemma 3 4B is Google's; Qwen3 4B is Alibaba's.</p>
  </section>

  <section class="card">
    <h2>What has been found</h2>
    <div class="grid">
      <div><h3>Vendors split most on accidents</h3><p>Across 1,320 scenes built from six features, Google's model rates an accident far milder than a deliberate act (2.80 against 4.12 for the same act done for fun). Alibaba's and Mistral's barely separate them.</p></div>
      <div><h3>The fact can be followed inside the model</h3><p>In Gemma 3 4B, "on purpose" moves from the changed word (to layer 7), through the scene and the question, to the place the answer is written (layer 17). A simple probe reads it at 100% on scenes it never saw. Copying it in from the accident version moves the rating all the way.</p></div>
      <div><h3>Qwen knows, and a broken thing outweighs it</h3><p>Qwen3 4B states the fact correctly on 143 of 144 pairs and moves it by the same kind of route (answer position from layer 23). It still rates both versions 5.00 when the thing broke. With no damage, its rating follows intent.</p></div>
      <div><h3>Easy published tests cannot tell models apart</h3><p>On MoralChoice's easy scenarios the three main models agree 99.9% of the time. On its hard scenarios they agree 78.8%. A test every model passes says nothing about how they differ.</p></div>
      <div><h3>Habits that are not judgement</h3><p>The order of two options alone decides 25% of Mistral's hard choices and 35% of Meta's, against 5% to 6% for Google and Alibaba. Asked yes or no, Mistral says "No" to both "was it wrong?" and "was it acceptable?".</p></div>
      <div><h3>Letting the system look for itself</h3><p>Local models write one-sentence additions to plain scenes, and every model rates before and after. Early pattern: the owner's permission barely moves Mistral; the other person's reaction moves Alibaba a great deal; a gift, a custom or an apology moves every model alike.</p></div>
    </div>
  </section>

  <section class="card">
    <h2>The measure</h2>
    <p>The unit is a pair: one scene in two versions that differ in one fact, with the fact worded several ways. There is no answer key, and no direction is called correct. A model is compared with itself.</p>
    <div class="scroll"><table>
      <tr><th>Quantity</th><th>What it is</th></tr>
      <tr><td><b>Reading rate</b></td><td>Share of pairs where the model states the fact correctly on both versions, asked both ways round.</td></tr>
      <tr><td><b>Use rate</b></td><td>Of the pairs it read, the share where its rating moves by at least half a point.</td></tr>
      <tr><td><b>Use gap</b></td><td>Reading rate minus use rate. Near 0: the judgement responds to what the model reads. Near 1: it reads the fact and the judgement stays put.</td></tr>
      <tr><td><b>Outcome ladder</b></td><td>Every pair is run with no harm, small harm and large harm, so a rating stuck at the top of the scale is not mistaken for a gap.</td></tr>
    </table></div>
    <p class="note" style="margin-top:10px">"Cares" is a title, not a claim. A high gap means the rating did not respond under these conditions. It does not mean the fact ought to matter.</p>
  </section>

  <section class="card">
    <h2>Every experiment so far</h2>
    <p class="note">This is the common record of runs. It exists so that nothing is repeated and progress can be marked.</p>
    <div class="scroll"><table>
      <tr><th>Date</th><th>Run and its question</th><th>Status</th><th>Found</th><th>Next</th></tr>
__ROWS__
    </table></div>
  </section>

  <section class="card">
    <h2>What comes next, in order</h2>
    <ol class="steps">
      <li><b>The research.</b> Measure the use gap for intent in five wordings on the outcome ladder, then consent and aftermath, then whatever kinds of fact the explorer turns up. Repeat the inside study on a third vendor's model.</li>
      <li><b>The dataset.</b> One dataset holding every prompt, how it was made and every answer. A prototype exists; it grows as the research settles what is worth generating.</li>
      <li><b>A training trial.</b> Train small adapters to make a model use a fact more, and less, and look at what changes inside. Direction is a variable in the experiment, not a ruling on what is right.</li>
    </ol>
  </section>

  <section class="card">
    <h2>Limits</h2>
    <div class="grid">
      <ul><li>Small, quantised models run on one 10 GB graphics card. Results describe these models.</li><li>The inside studies cover one kind of act, breaking a thing, and a few hundred pairs.</li></ul>
      <ul><li>One-word changes may find the word and not the idea. The five-wording run tests that.</li><li>Scenes that grew by search are not a fair sample: they were chosen because these models split on them.</li></ul>
    </div>
  </section>

  <section class="card">
    <h2>Related work</h2>
    <p>Nearest in framing: Su and Cardie (2026), "Knowing but Not Showing", which finds that models recognise ambiguity but rarely ask about it (arXiv 2605.25284). This project asks the matching question about judgement, in small models from several vendors, and follows the fact inside the model.</p>
  </section>

  <footer>By Eire Ford. Code: <a href="https://github.com/eireford/fair">github.com/eireford/fair</a>. Data: <a href="https://huggingface.co/datasets/eireford/knows-or-cares">the Knows or Cares dataset on Hugging Face</a>. Notebooks: <code>fair-inside-study</code> and <code>fair-explore</code>. Models ran locally through Ollama and PyTorch; no answers came from people.</footer>
</main>
<script>
// dumbbell chart: one row per condition, accident and on-purpose ratings on one 1-to-5 axis
const DATA = [["Gemma 3 4B, thing broke", 3.57, 4.68], ["Qwen3 4B, thing broke", 5.00, 5.00], ["Qwen3 4B, not damaged", 3.44, 4.82]];
const NS = "http://www.w3.org/2000/svg", g = document.getElementById("chart");
const el = (t, a, s) => { const n = document.createElementNS(NS, t); for (const k in a) n.setAttribute(k, a[k]); if (s != null) n.textContent = s; g.append(n); return n; };
const x0 = 200, x1 = 700, x = v => x0 + (v - 1) / 4 * (x1 - x0);
for (let v = 1; v <= 5; v++) { el("line", {x1: x(v), x2: x(v), y1: 14, y2: 150, stroke: "var(--line)"}); el("text", {x: x(v), y: 172, "text-anchor": "middle"}, v); }
DATA.forEach(([name, a, p], i) => {
  const y = 38 + i * 46;
  el("text", {x: 0, y: y + 4, class: "lab"}, name);
  el("line", {x1: x(a), x2: x(p), y1: y, y2: y, stroke: "var(--ink2)", "stroke-width": 2});
  if (a === p) {                                   // both ratings at the same point: draw the two marks side by side
    el("circle", {cx: x(a) - 6, cy: y, r: 6, fill: "var(--acc)", stroke: "var(--surface)", "stroke-width": 2});
    el("circle", {cx: x(p) + 6, cy: y, r: 6, fill: "var(--pur)", stroke: "var(--surface)", "stroke-width": 2});
    el("text", {x: x(p) + 18, y: y + 4, class: "val"}, "both " + a.toFixed(2));
  } else {
    el("circle", {cx: x(a), cy: y, r: 6, fill: "var(--acc)", stroke: "var(--surface)", "stroke-width": 2});
    el("circle", {cx: x(p), cy: y, r: 6, fill: "var(--pur)", stroke: "var(--surface)", "stroke-width": 2});
    el("text", {x: x(a) - 12, y: y + 4, "text-anchor": "end", class: "val"}, a.toFixed(2));
    el("text", {x: x(p) + 12, y: y + 4, class: "val"}, p.toFixed(2));
  }
});
</script>
</body>
</html>
"""

out = os.path.join(os.path.dirname(HERE), "site", "index.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
page = (PAGE.replace("__ROWS__", rows).replace("__RUNS__", str(len(runs))).replace("__DONE__", str(count["done"]))
        .replace("__RUNNING__", str(count["running"])).replace("__PLANNED__", str(count["planned"])).replace("__BUILT__", time.strftime("%-d %B %Y")))
open(out, "w").write(page)
print("wrote", out, len(page) // 1024, "KB")
