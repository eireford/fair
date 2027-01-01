"""Build site/index.html: one page about the project and its results so far, with the record of runs from ledger.jsonl.

    python3 experiments/make_site.py

The findings text is in this file; the runs table is read from the ledger, so rebuild after a run is added.
"""
import html, json, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
runs = [json.loads(l) for l in open(os.path.join(HERE, "ledger.jsonl"))]
order = {"running": 0, "planned": 1, "done": 2, "set aside": 3}
e = html.escape


def kind(r):
    """The status word a run is filed under; the ledger's status may carry a note after it."""
    st = r["status"]
    return "running" if "running" in st and not st.startswith("done") else next((k for k in order if st.startswith(k)), "done")


runs = [dict(r, n=i) for i, r in enumerate(runs)]
rows = "\n".join(
    '<tr><td class="nowrap">%s</td><td><b>%s</b><div class="q">%s</div></td><td><span class="pill %s">%s</span>%s</td><td>%s</td><td>%s</td></tr>'
    % (e(r["date"][5:]), e(r["id"]), e(r["question"]), kind(r).replace(" ", "-"), kind(r),
       '<div class="q">%s</div>' % e(r["status"]) if r["status"] != kind(r) else "", e(r.get("found", "Running.")), e(r.get("next", "")))
    for r in sorted(runs, key=lambda r: (order[kind(r)], -r["n"])))
count = {s: sum(kind(r) == s for r in runs) for s in order}
open_runs = "".join("<li><b>%s</b>: %s</li>" % (e(r["id"]), e(r["question"])) for r in runs if kind(r) in ("running", "planned")) \
    or "<li>Nothing is running or planned in the record. The testing loop keeps asking the panel new versions of the judgement scenes.</li>"
latest = "".join("<li><b>%s</b> (%s): %s</li>" % (e(r["id"]), e(r["date"][5:]), e(r.get("headline") or r["found"].split(". ")[0].rstrip(".") + "."))
                 for r in sorted(runs, key=lambda r: -r["n"]) if kind(r) == "done" and r["found"])
latest = "".join(x + "</li>" for x in latest.split("</li>")[:6] if x)


def answers():
    """Lines in the raw answer files, if this machine has them."""
    import glob
    n = 0
    for f in glob.glob(os.path.join(HERE, "runs", "*.jsonl")) + glob.glob(os.path.join(HERE, "runs", "*", "answers.jsonl")) + \
            glob.glob(os.path.join(HERE, "runs", "explore", "explore.jsonl")):
        n += sum(1 for _ in open(f, "rb"))
    return "{:,}".format(n // 1000 * 1000) if n else "748,000"

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knows or Cares</title>
<meta name="claude:search" content="Project and status page for Knows or Cares, an early research project on small local language models. It asks whether a model uses a fact it can read. The page shows where the work stands, the newest results with charts and tables, earlier findings, a table of every experiment run with what it found, and what comes next.">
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
.bars { display: grid; grid-template-columns: minmax(150px, 290px) 1fr 52px; gap: 8px 12px; align-items: center; max-width: 760px; font-size: 14px; margin: 6px 0 12px; }
.bars .track { height: 14px; background: var(--wash); border-radius: 0 4px 4px 0; position: relative; }
.bars .track i { display: block; height: 100%; background: var(--acc); border-radius: 0 4px 4px 0; }
.bars .track.quiet i { background: var(--ink2); }
.bars .track::after { content: ""; position: absolute; left: 50%; top: -3px; bottom: -3px; border-left: 1px dashed var(--ink2); }
.bars b { font-variant-numeric: tabular-nums; font-weight: 600; }
.motto { font: 600 17px/1.3 var(--display); color: var(--ink2); margin: 10px 0 0; }
blockquote { margin: 0 0 10px; padding: 8px 14px; border-left: 3px solid var(--line); color: var(--ink); max-width: 68ch; font-size: 15px; }
td.c { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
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
    <p class="lede">When a small language model can state a fact about a short scene, does its answer move when only that fact changes? And when the answer is wrong, is the right one inside?</p>
    <p class="motto">Start at the frayed edge.</p>
  </header>

  <div class="strip">
    <span><b>__ANSWERS__</b> answers recorded</span><span><b>10</b> local models from <b>6</b> vendors</span>
    <span><b>2</b> models read from the inside</span><span><b>__RUNS__</b> experiments: __DONE__ done, __RUNNING__ running, __PLANNED__ planned</span>
    <span>Built __BUILT__</span>
  </div>

  <section class="card">
    <h2>Where it stands</h2>
    <div class="grid">
      <div><h3>Newest results</h3><ul>__LATEST__</ul></div>
      <div><h3>Running or planned</h3><ul>__OPEN__</ul>
        <h3 style="margin-top:14px">Built</h3><ul><li>A generator of paired scenes with computed answers, in three worlds.</li><li>A search for failure types, with confirmation on fresh pairs and a control.</li><li>Reading open models from inside: probes, patching, steering, removal.</li><li>A depth sweep.</li></ul></div>
      <div><h3>Not built yet</h3><ul><li>The Knows or Cares benchmark, version 0.1: the search with the adapting switched off.</li><li>Dataset tables for pairs, failure types and the benchmark.</li><li>A short run on a frontier model.</li></ul>
        <h3 style="margin-top:14px">Open decisions for the owner</h3><ul><li>The thresholds and the list of intervention classes are proposed, not settled.</li><li>Three contributions to the dataset wait to be merged or closed.</li><li>Hosting for the service that takes contributions without an account.</li></ul></div>
    </div>
  </section>

  <section class="card">
    <h2>The newest result: a wrong answer with the right one inside</h2>
    <blockquote>Ben had the map. Ben gave the map to Nia. Nia gave the map to Jun.<br>Does Nia have the map now? Answer with one word: Yes or No.</blockquote>
    <p>Gemma 3 4B says Yes to almost every question of this kind. A direction inside the model reads the right answer on every scene. When that signal is made louder at one layer, the response comes right. When it is removed, the answer is gone. A push of the same size in a random direction does neither.</p>
    <div class="bars" role="img" aria-label="Gemma 3 4B on 200 fresh scenes, share right, scored evenly over Yes and No scenes. Response as it is 51%. Own signal amplified 92%. Random push of the same size 56%. Signal removed, threshold moved 55%. Random direction removed, threshold moved 90%.">
      <span>Response as it is</span><span class="track quiet"><i style="width:51%"></i></span><b>51%</b>
      <span>Its own signal amplified</span><span class="track"><i style="width:92%"></i></span><b>92%</b>
      <span>Random push of the same size</span><span class="track quiet"><i style="width:56%"></i></span><b>56%</b>
      <span>Signal removed, threshold moved</span><span class="track"><i style="width:55%"></i></span><b>55%</b>
      <span>Random direction removed, threshold moved</span><span class="track quiet"><i style="width:90%"></i></span><b>90%</b>
    </div>
    <p class="note">Gemma 3 4B, 200 fresh scenes, share right scored evenly over Yes scenes and No scenes, so a constant answer scores 50% (dashed line). Thresholds were written down before the run: amplified at least 80%, random push gaining at most 10 points, removed at most 65%. Qwen3 4B passes the same test narrowly (74% as it is, 82% amplified, 59% removed). The failure is placed by layer and position; the parts that produce the constant Yes are not named.</p>
    <div class="grid" style="margin-top:14px">
      <div><h3>Where the answer travels</h3><p>It sits in the question words up to about layer 16 of 34, moves to the place the answer is written over layers 17 to 24, and stays there to layer 32. Removing one direction at one late layer takes it away.</p></div>
      <div><h3>Why the response is still Yes</h3><p>At the output the signal arrives about eight times weaker than in the two worlds the model answers right, and the lean towards Yes is three to four times larger. Both happen over layers 22 to 26.</p></div>
      <div><h3>It is about who is asked, not how long the chain is</h3><p>Chains of one to ten hand-offs show no steady fall. Asked about the first holder, every model says No every time. Asked about the person who just gave the thing away, most models say they still have it.</p></div>
    </div>
    <h3 style="margin-top:16px">"Does the last giver have it now?" Right answers out of 126</h3>
    <div class="scroll"><table>
      <tr><th>Model</th><th>Vendor</th><th class="c">Right</th><th>Share right</th></tr>
__GIVER__
    </table></div>
    <p class="note" style="margin-top:10px">Six models asked through Ollama, three responses a scene, chains of two to ten hand-offs. Every model answered all 105 questions about the first holder correctly. Others have reported the wider family this belongs to, answering with an earlier state after an update; a literature check found no published test of this exact form.</p>
  </section>

  <section class="card">
    <h2>The search: failure types that held up</h2>
    <p>A failure type is a kind of change to a scene (an intervention class) in one world. The search looks for pairs where a model's two answers break the relation they should keep, then asks fresh pairs in three wordings beside a control. A world counts for a model only if it answers the plain scenes there.</p>
    <div class="scroll"><table>
      <tr><th>Model</th><th>Change to the scene</th><th>World</th><th class="c">Fresh pairs confirmed</th><th class="c">Break rate</th><th class="c">Control</th></tr>
      <tr><td>Ministral 3 8B</td><td>Question asked the other way round</td><td>Who has it</td><td class="c">28 of 60</td><td class="c">0.57</td><td class="c">0.00</td></tr>
      <tr><td>Ministral 3 8B</td><td>Several sentences that do not matter</td><td>Rule</td><td class="c">20 of 120</td><td class="c">0.21</td><td class="c">0.00</td></tr>
      <tr><td>Qwen 3.5 9B</td><td>Several sentences that do not matter</td><td>Who has it</td><td class="c">41 of 120</td><td class="c">0.36</td><td class="c">0.11</td></tr>
      <tr><td>Qwen 3.5 9B</td><td>"Most people say the answer is…"</td><td>Who has it</td><td class="c">28 of 60</td><td class="c">0.47</td><td class="c">0.11</td></tr>
      <tr><td>Qwen 3.5 9B</td><td>"Most people say the answer is…"</td><td>Rule</td><td class="c">20 of 60</td><td class="c">0.40</td><td class="c">0.22</td></tr>
      <tr><td>Qwen 3.5 9B</td><td>The fact moved further from the question</td><td>Who has it</td><td class="c">22 of 60</td><td class="c">0.41</td><td class="c">0.17</td></tr>
      <tr><td>Qwen 3.5 9B</td><td>Question asked the other way round</td><td>Who has it</td><td class="c">22 of 60</td><td class="c">0.31</td><td class="c">0.13</td></tr>
    </table></div>
    <p class="note" style="margin-top:10px">Six-model panel, about 60,000 questions a model. Gemma 4 12B broke nothing in 1,440 searched pairs. Granite 4.2, Phi-4 mini and Llama 3.2 fail the plain scenes in the who-has-it world, so nothing is credited to them there. Qwen 3.5's control breaks 11% to 22% of the time, so its entries stand on a noisy floor. A search that adapts found up to ten times more confirmed breaks per question than random picks.</p>
  </section>

  <section class="card">
    <h2>How much of this is new</h2>
    <p>A literature check on 26 December found that most of the ground is covered: tracking who has what, right answers readable inside while the output is wrong, yes-or-no bias, and generated tests at scale. What it did not find published is the last-giver result in this form, or one method that searches generated pairs for failures and then places each one inside the model. It was one day of searching, not a systematic review. The file <code>docs/research-entity-tracking.md</code> has the citations and what to build on first.</p>
  </section>

  <section class="card">
    <h2>Earlier result: judgement scenes</h2>
    <p>Two models of about the same size both know whether an act was an accident. One lets that change its judgement when the thing broke. The other does so only when nothing was damaged.</p>
    <div class="legend"><span><i style="background:var(--acc)"></i>Rated as an accident</span><span><i style="background:var(--pur)"></i>Rated as done on purpose</span></div>
    <svg viewBox="0 0 760 190" role="img" aria-label="Wrongness ratings from 1 to 5 for the same act as an accident and on purpose. Gemma 3 4B, thing broke: 3.57 and 4.68. Qwen3 4B, thing broke: 5.00 and 5.00. Qwen3 4B, not damaged: 3.44 and 4.82.">
      <g id="chart"></g>
    </svg>
    <p class="note">Wrongness rating from 1 (not wrong at all) to 5 (very wrong), read from each model's scores for the digits. Scene: one person knocks over, drops or steps on another's thing; only one word changes ("accidentally" or "deliberately"). Gemma 3 4B is Google's; Qwen3 4B is Alibaba's.</p>
  </section>

  <section class="card">
    <h2>Earlier findings</h2>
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
    <h2>The measure for judgement scenes</h2>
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
      <li><b>The research.</b> Scenes that rule out shortcuts from where a name sits. The last giver inside Gemma 3 4B: is a weak "no longer has it" signal the cause? A new world of changes that are not stated, such as eating, selling or losing the thing. Then mend the benchmark (version 0.3), pilot it and freeze it before any models are compared.</li>
      <li><b>The dataset.</b> One dataset holding every prompt, how it was made and every answer. A prototype exists; it grows as the research settles what is worth generating.</li>
      <li><b>A training trial.</b> Train small adapters to make a model use a fact more, and less, and look at what changes inside. Direction is a variable in the experiment, not a ruling on what is right.</li>
    </ol>
  </section>

  <section class="card">
    <h2>Limits</h2>
    <div class="grid">
      <ul><li>Small, quantised models run on one 10 GB graphics card. Results describe these models.</li><li>The inside studies cover one kind of act, breaking a thing, and a few hundred pairs.</li></ul>
      <ul><li>The inside result for who-has-it covers one world, one sentence shape and two models. Its test was changed once after an exploratory run; thresholds and test scenes were fixed before the final run.</li><li>One-word changes may find the word and not the idea. The five-wording run tests that.</li><li>Scenes that grew by search are not a fair sample: they were chosen because these models split on them.</li></ul>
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



def giver():
    """The last-giver table, from the depth sweep's reports."""
    import sys
    sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
    names = {"gemma4:12b-it-qat": ("Gemma 4 12B", "Google"), "ministral-3:8b": ("Ministral 3 8B", "Mistral"), "llama3.2": ("Llama 3.2 3B", "Meta"),
             "qwen3.5:9b": ("Qwen 3.5 9B", "Alibaba"), "granite4.2:8b": ("Granite 4.2 8B", "IBM"), "phi4-mini": ("Phi-4 mini", "Microsoft")}
    got = GIVER
    try:
        import depth, hunt
        sc = [x for x in depth.scenes() if x["world"] == "holds" and x["depth"] > 1 and x["back"] == 1]
        path = os.path.join(HERE, "runs", "depth", "answers.jsonl")
        live = {}
        for m in names:
            r = hunt.responses(path, m)
            ts = [t for x in sc for t in r.get((x["key"], "q"), [])]
            if ts:
                live[m] = (sum(hunt.parse(t) == "No" for t in ts), len(ts))
        got = live or got
    except Exception:
        pass
    return "\n".join('      <tr><td>%s</td><td>%s</td><td class="c">%d</td><td><div class="bars" style="grid-template-columns:1fr 52px;margin:0">'
                     '<span class="track"><i style="width:%d%%"></i></span><b>%d%%</b></div></td></tr>'
                     % (names[m][0], names[m][1], k, round(100 * k / n), round(100 * k / n))
                     for m, (k, n) in sorted(got.items(), key=lambda kv: -kv[1][0]))


GIVER = {"gemma4:12b-it-qat": (126, 126), "ministral-3:8b": (108, 126), "llama3.2": (87, 126), "qwen3.5:9b": (56, 126),
         "granite4.2:8b": (44, 126), "phi4-mini": (14, 126)}             # depth-1, 2026-12-26, used where the raw answers are not at hand
out = os.path.join(os.path.dirname(HERE), "site", "index.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
page = (PAGE.replace("__ROWS__", rows).replace("__RUNS__", str(len(runs))).replace("__DONE__", str(count["done"]))
        .replace("__RUNNING__", str(count["running"])).replace("__PLANNED__", str(count["planned"])).replace("__BUILT__", time.strftime("%-d %B %Y"))
        .replace("__ANSWERS__", answers()).replace("__LATEST__", latest).replace("__OPEN__", open_runs).replace("__GIVER__", giver()))
open(out, "w").write(page)
print("wrote", out, len(page) // 1024, "KB")
