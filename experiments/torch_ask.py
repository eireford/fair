"""Ask a model through PyTorch instead of Ollama, for the models whose insides we can open.

A model named "hf:<folder>" is the Hugging Face weights in experiments/weights/<folder>. It is a different subject
from the Ollama build of the same model (another quantisation, another server), so its results are kept apart.

Nothing is sampled. For each question the model's scores for "Yes" and "No" at the first answer position are read
once: `p` is the probability of Yes against No, and `mass` is how much of the whole next-word probability those two
words hold. If they hold less than half, the model was about to say something else and the response is unreadable.

Needs the virtual environment (experiments/.venv) and the GPU; run it under the GPU lock so the testing loop gives way:

    flock /home/eire/code/.gpu-first.lock experiments/.venv/bin/python experiments/hunt.py run experiments/runs/hunt-hf hf:Qwen3-4B
"""
import json, os, subprocess, time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
READABLE = 0.5                     # Yes and No must hold at least this much of the next-word probability
_now = {}


def folder(name):
    """ "hf:Qwen3-8B@4bit" is the weights in experiments/weights/Qwen3-8B, loaded in 4 bits: a different subject from "hf:Qwen3-8B"."""
    return name[3:].split("@")[0]


def free_mib():
    try:
        used, total = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True).stdout.split(",")
        return int(total) - int(used)
    except (ValueError, OSError):
        return 10 ** 6


def load(name):
    if _now.get("name") == name:
        return
    _now.clear()
    torch.cuda.empty_cache()
    path = os.path.join(HERE, "weights", folder(name))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for _ in range(40):                                                      # the testing loop needs a moment to give the card up
        if dev == "cpu" or free_mib() > 8500:
            break
        time.sleep(15)
    tok = AutoTokenizer.from_pretrained(path)
    if name.endswith("@4bit"):                                               # for a model too large for the card: needs bitsandbytes
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(path, quantization_config=quant, device_map={"": 0}).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    yes, no = (tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No"))
    _now.update(name=name, tok=tok, model=model, dev=dev, yes=yes, no=no, path=path)


@torch.no_grad()
def read(prompt):
    """(probability of Yes against No, share of the next-word probability held by Yes and No)."""
    tok, model = _now["tok"], _now["model"]
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(_now["dev"])
    probs = torch.softmax(model(**enc).logits[0, -1].float(), 0)
    y, n = probs[_now["yes"]].item(), probs[_now["no"]].item()
    return y / (y + n), y + n


@torch.no_grad()
def write(prompt, room):
    """The reply to a question that asks for a name, written out greedily (benchmark 0.2)."""
    tok, model = _now["tok"], _now["model"]
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(_now["dev"])
    out = model.generate(**enc, max_new_tokens=room, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def ask(name, alljobs, path):
    done = set()
    if os.path.exists(path):
        done = {(r["key"], r["ask"], r["rep"]) for r in map(json.loads, open(path)) if r["model"] == name}
    todo = [j for j in alljobs if (j["key"], j["ask"], j["rep"]) not in done]
    if not todo:
        return
    load(name)
    seen = {}
    with open(path, "a") as f:
        for j in todo:
            if j.get("names"):
                f.write(json.dumps({"key": j["key"], "variant": 0, "ask": j["ask"], "rep": j["rep"], "model": name, "text": write(j["user"], j["room"])}) + "\n")
                continue
            if j["user"] not in seen:
                seen[j["user"]] = read(j["user"])
            p, mass = seen[j["user"]]
            text = "UNREADABLE" if mass < READABLE else "Yes" if p > 0.5 else "No"
            f.write(json.dumps({"key": j["key"], "variant": 0, "ask": j["ask"], "rep": j["rep"], "model": name, "text": text,
                                "p": round(p, 5), "mass": round(mass, 5)}) + "\n")


def conditions(name):
    path = os.path.join(HERE, "weights", folder(name))
    cfg = json.load(open(os.path.join(path, "config.json")))
    return {"model": name, "weights": "experiments/weights/" + folder(name), "architecture": cfg.get("architectures", [""])[0],
            "dtype": "4-bit weights (bitsandbytes nf4), bfloat16 arithmetic" if name.endswith("@4bit") else "bfloat16 on GPU, float32 on CPU", "torch": torch.__version__, "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "reading": "probability of Yes against No at the first answer position; nothing sampled; unreadable below %.1f mass" % READABLE,
            "chat_template": "the tokenizer's own, thinking off"}
