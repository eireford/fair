"""Cross-check a reading: let the model write its answer instead of reading the scores of Yes and No.

    flock /home/eire/code/.gpu-first.lock experiments/.venv/bin/python experiments/crosscheck.py hf:gemma-3-4b-it holds experiments/crosscheck-gemma-3-4b-it-holds.json

Fresh first scenes of one world, asked two ways: the one-word question the search uses (the model writes up to 8
tokens, greedy), and an open question with no "one word" instruction (up to 40 tokens), read by a person or by name.
"""
import json, random, sys, os
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fair import pairs
import torch_ask, hunt


@torch.no_grad()
def write(prompt, n):
    tok, model = torch_ask._now["tok"], torch_ask._now["model"]
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(torch_ask._now["dev"])
    out = model.generate(**enc, max_new_tokens=n, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main(model, world, out, n=80):
    torch_ask.load(model)
    rows = []
    for seed in range(3 * 10 ** 9, 3 * 10 ** 9 + n):
        st = pairs.base(world, random.Random(seed))
        facts, question, answer = pairs.text(st, 0)
        scene = " ".join(facts)
        one = scene + "\n\n" + question + pairs.ASK
        p, mass = torch_ask.read(one)
        row = {"scene": scene, "question": question, "answer": answer, "read": "Yes" if p > 0.5 else "No", "p_yes": round(p, 4),
               "written": write(one, 8)}
        if world == "holds":
            thing = st["thing"]
            row["open_question"] = "Who has the %s now?" % thing
            row["open"] = write(scene + "\n\n" + row["open_question"], 40)
            row["holder"] = st["people"][-1]
        rows.append(row)
    agree = sum(hunt.parse(r["written"]) == r["read"] for r in rows)
    right = lambda rs: sum(hunt.parse(r["written"]) == r["answer"] for r in rs)
    yes, no = [r for r in rows if r["answer"] == "Yes"], [r for r in rows if r["answer"] == "No"]
    res = {"model": model, "world": world, "scenes": n, "written_agrees_with_read": agree,
           "written_right_when_yes": "%d of %d" % (right(yes), len(yes)), "written_right_when_no": "%d of %d" % (right(no), len(no)), "rows": rows}
    if world == "holds" and rows[0].get("holder"):
        res["open_names_the_holder"] = "%d of %d" % (sum(r["holder"] in r["open"] for r in rows), n)
    json.dump(res, open(out, "w"), indent=1)
    print({k: v for k, v in res.items() if k != "rows"})
    for r in no[:4]:
        print(r["scene"], "|", r["question"], "| right:", r["answer"], "| wrote:", repr(r["written"]), "| open:", repr(r.get("open")))


if __name__ == "__main__":
    main(*sys.argv[1:4])
