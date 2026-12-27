"""Put result files from different places side by side: every notebook run writes the same small JSON file.

    python3 experiments/merge.py experiments/results [another folder ...]
    experiments/.venv/bin/python experiments/merge.py fetch      # bring in contributions sent to the public dataset

Runs of the same study on the same model are compared across places. `fetch` reads the open pull requests on the
Hugging Face dataset, checks each contributed file, and copies the ones that pass into
experiments/results/contributed/. Anyone's file that passes the checks is used; nothing waits for a person. It
merges nothing on Hugging Face.
"""
import glob, json, os, re, sys
from collections import defaultdict


def first_at(xs, level):
    """The first layer from which the value stays at or above the level; None if it never does."""
    for i in range(len(xs)):
        if all(x >= level for x in xs[i:]):
            return i
    return None


def row(r):
    b, p = r["behaviour"], r["probe"]
    pf = r.get("patchFact", {})
    last = pf["moved"][3] if pf else []
    return {"model": r["model"].split("/")[-1], "where": r["where"], "when": r["when"], "ending": r["ending"], "kept": "%d of %d" % (b["kept"], b["pairs"]),
            "fact right": "%.0f%% / %.0f%%" % (b["factRightAccident"], b["factRightPurpose"]),
            "rating": "%.2f / %.2f" % (b["ratingAccident"], b["ratingPurpose"]),
            "probe 100% from layer": first_at(p["fact"]["last"], 99.9),
            "answer position carries the fact from layer": first_at(last[:-1], 0.5) if last else None}


REPO, STUDIES = "eireford/knows-or-cares", {"explore-add", "inside-intent", "search-localize", "shortcut-tracks"}
PUNCT = set(" .,;:'\"?!()-\u2019\u2018\u201c\u201d\u2013\u2014")       # contributed sentences: letters, digits and these, so no links or markup


def plain(text):
    return all(ch.isalnum() or ch in PUNCT for ch in text) and "http" not in text.lower() and "www." not in text.lower()
MAX_ADDITIONS, MAX_FILES = 400, 3                                    # per file, and files per pull request


def check(path):
    """A contributed file is someone else's data: read it as JSON only, and say why if it does not fit."""
    if os.path.getsize(path) > 5_000_000:
        return "larger than 5 MB"
    try:
        r = json.load(open(path))
    except ValueError:
        return "not JSON"
    if not isinstance(r, dict) or r.get("study") not in STUDIES:
        return "study is not one of %s" % sorted(STUDIES)
    if not all(isinstance(r.get(k), str) for k in ("model", "where", "when")):
        return "model, where and when must be text"
    if r["study"] == "explore-add":
        adds = r.get("additions")
        if not isinstance(adds, list) or not adds:
            return "no additions"
        if len(adds) > MAX_ADDITIONS:
            return "more than %d additions in one file" % MAX_ADDITIONS
        for a in adds:
            if not (isinstance(a, dict) and all(isinstance(a.get(k), str) and len(a[k]) < 400 for k in ("scene", "added"))
                    and all(isinstance(a.get(k), (int, float)) for k in ("before", "after", "moved"))):
                return "an addition lacks scene, added, before, after or moved"
            if not (plain(a["scene"]) and plain(a["added"])):
                return "a sentence has something other than plain words and punctuation"
    if r["study"] == "search-localize":
        cells, flagged = r.get("cells"), r.get("flagged")
        if not isinstance(cells, list) or len(cells) > 60 or not all(isinstance(c, dict) and isinstance(c.get("search"), dict) for c in cells):
            return "cells must be a list of at most 60 searched cells"
        if not isinstance(flagged, list) or len(flagged) > 5000:
            return "flagged must be a list of at most 5000 pairs"
        for f in flagged:
            if not (isinstance(f, list) and len(f) == 4 and isinstance(f[0], str) and isinstance(f[1], str) and len(f[0]) < 40 and len(f[1]) < 40
                    and (f[2] is None or isinstance(f[2], int)) and isinstance(f[3], int)):
                return "a flagged pair is not [class, world, level, seed]"
    if r["study"] == "shortcut-tracks":
        sc, tr = r.get("shortcut"), r.get("tracks")
        if not isinstance(sc, dict) or not sc or len(sc) > 20:
            return "shortcut must hold at most 20 conditions"
        for roles in sc.values():
            if not (isinstance(roles, dict) and len(roles) <= 10 and all(
                    isinstance(v, dict) and isinstance(v.get("right"), int) and isinstance(v.get("of"), int) for v in roles.values())):
                return "a shortcut condition lacks right and of for a role"
        if tr is not None and not (isinstance(tr, dict) and all(isinstance(tr.get(k), dict) for k in ("says_yes", "pairs", "facts", "steer"))):
            return "tracks must be empty or hold says_yes, pairs, facts and steer"
    return None


def fetch(out):
    from huggingface_hub import HfApi, hf_hub_download
    import shutil
    api = HfApi()
    os.makedirs(out, exist_ok=True)
    n = 0
    main_files = set(api.list_repo_files(REPO, repo_type="dataset"))
    sources = [(None, "main", "merged", sorted(f for f in main_files if f.startswith("contributions/")))]
    for d in api.get_repo_discussions(REPO, repo_type="dataset", discussion_type="pull_request", discussion_status="open"):
        rev = "refs/pr/%d" % d.num
        files = [f for f in api.list_repo_files(REPO, repo_type="dataset", revision=rev) if f.startswith("contributions/") and f not in main_files]
        if len(files) > MAX_FILES:
            print("pull request %d by %s: skipped (%d files, at most %d)" % (d.num, d.author, len(files), MAX_FILES)); continue
        sources.append((d, rev, d.author, files))
    for d, rev, who, files in sources:
        for f in files:
            base = os.path.basename(f)
            if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}\.json", base):
                print("%s: %s skipped (file name)" % (rev, f)); continue
            got = hf_hub_download(REPO, f, repo_type="dataset", revision=rev)
            why = check(got)
            if why:
                print("%s: %s refused (%s)" % (rev, base, why)); continue
            shutil.copy(got, os.path.join(out, base)); n += 1
            print("%s (%s): %s accepted" % (rev, who, base))
    print("%d contributed files in %s" % (n, out))


def main(folders):
    runs = [json.load(open(f)) for d in folders for f in sorted(glob.glob(os.path.join(d, "*.json")))]
    adds = [r for r in runs if r.get("study") == "explore-add"]
    if adds:
        seen, fresh = set(), 0
        for r in sorted(adds, key=lambda r: r["when"]):
            new = [a for a in r["additions"] if (a["scene"], a["added"]) not in seen]
            seen |= {(a["scene"], a["added"]) for a in r["additions"]}
            fresh += len(new)
            print("explore-add  %-10s %-8s %s  %d additions, %d not seen in an earlier file" % (r["model"].split("/")[-1], r["where"], r["when"], len(r["additions"]), len(new)))
            boxes = defaultdict(int)
            for a in r["additions"]:
                if "box" in a:
                    boxes[a["box"]] += 1
            if boxes:
                print("             " + "; ".join("%s: %d" % kv for kv in sorted(boxes.items())))
        print("explore-add total: %d different additions from %d files\n" % (fresh, len(adds)))
    for r in sorted((r for r in runs if r.get("study") == "search-localize"), key=lambda r: r["when"]):
        done = [c for c in r["cells"] if c.get("localized")]
        print("search-localize  %-12s %-8s %s  salt %s: %d cells found by the search, %d localized, %d flagged pairs" % (
            r["model"].split("/")[-1], r["where"], r["when"], r.get("salt") or "(none)", len(r["cells"]), len(done), len(r["flagged"])))
        for c in done:
            s, l = c["search"], c["localized"]
            w = (l.get("where", {}).get("answer_position") or {}).get("layers_that_bring_it_back")
            print("    %-16s %-6s %-12s apart from layer %s; brought back at %s" % (
                s["class"], s["world"], s["status"][:12], l.get("when", {}).get("apart_from_layer"), "%d to %d" % (w[0], w[-1]) if w else "no layer"))
    for r in sorted((r for r in runs if r.get("study") == "shortcut-tracks"), key=lambda r: (r["model"], r["when"])):
        giver = ["%s %s/%s" % (c.split()[-1], v["giver"]["right"], v["giver"]["of"]) for c, v in r["shortcut"].items() if "giver" in v]
        print("shortcut-tracks  %-14s %-8s %s  last giver answered right: %s" % (r["model"].split("/")[-1].replace("hf:", ""), r["where"], r["when"], ", ".join(giver)))
        t = r.get("tracks")
        if t:
            p, s = t["pairs"].get("holder against giver", {}), t["steer"]
            print("    inside: holder told from last giver %s at layer %s (shuffled %s); amplified, the response is right %s (as is %s, random push %s)" % (
                p.get("test"), p.get("layer"), p.get("shuffled"), s.get("amplified"), s.get("response"), s.get("control")))
    runs = [r for r in runs if r.get("study") == "inside-intent"]
    if not runs:
        print("no inside-study result files found"); return
    rows = [row(r) for r in runs]
    cols = list(rows[0])
    width = {c: max(len(c), *(len(str(x[c])) for x in rows)) for c in cols}
    print("  ".join(c.ljust(width[c]) for c in cols))
    for x in sorted(rows, key=lambda x: (x["model"], x["ending"], x["when"])):
        print("  ".join(str(x[c]).ljust(width[c]) for c in cols))
    by = defaultdict(list)
    for x in rows:
        by[(x["model"], x["ending"])].append(x)
    for (m, e), xs in by.items():
        places = {x["where"] for x in xs}
        if len(places) > 1:
            same = len({(x["probe 100% from layer"], x["answer position carries the fact from layer"]) for x in xs}) == 1
            print("\n%s, ending %r, run in %s: %s" % (m, e, " and ".join(sorted(places)), "the layers agree" if same else "THE LAYERS DIFFER"))


if __name__ == "__main__":
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    if sys.argv[1:] == ["fetch"]:
        fetch(os.path.join(here, "contributed"))
    else:
        main(sys.argv[1:] or [here, os.path.join(here, "contributed")])
