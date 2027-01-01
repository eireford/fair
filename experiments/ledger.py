"""The common record of runs: one line per experiment, so nothing is repeated and progress can be marked.

    python3 experiments/ledger.py                     # show the record as a table
    python3 experiments/ledger.py add '{"id": "...", "date": "...", "study": "...", ...}'

Each line of ledger.jsonl: id, date, study, question (what the run asks), varied (what was changed on purpose),
models, size, files (where the answers and numbers are), status (planned, running, done, set aside), found (one or
two plain sentences), next (what it points to). The file is committed and is copied into the dataset as runs.jsonl.
"""
import json, os, sys

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ledger.jsonl")
FIELDS = ["id", "date", "study", "question", "varied", "models", "size", "files", "status", "found", "next"]


def read():
    return [json.loads(l) for l in open(PATH)] if os.path.exists(PATH) else []


def add(entry):
    """Add a run, or replace the line with the same id."""
    missing = [f for f in FIELDS if f not in entry]
    if missing:
        raise SystemExit("missing fields: %s" % missing)
    rows = [r for r in read() if r["id"] != entry["id"]] + [entry]
    with open(PATH, "w") as f:
        for r in sorted(rows, key=lambda r: (r["date"], r["id"])):
            f.write(json.dumps({k: r[k] for k in FIELDS}) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "add":
        add(json.loads(sys.argv[2]))
    for r in read():
        print("%-10s %-22s %-9s %s\n%33s found: %s\n%33s next:  %s" % (r["date"], r["id"], r["status"], r["question"], "", r.get("found", "(running)"), "", r.get("next", "")))
