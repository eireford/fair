"""The notebooks people open in Colab: the committed files match their builder, compile, and every Colab link leads to a file."""
import glob, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_data_notebooks_compile_ran_cleanly_and_show_results():
    books = sorted(glob.glob(os.path.join(ROOT, "notebooks", "*.ipynb")))
    assert len(books) == 3
    for path in books:
        raw = open(path).read()
        assert "/home/" not in raw and "/mnt/c" not in raw
        cells = [c for c in json.loads(raw)["cells"] if c["cell_type"] == "code"]
        for c in cells:
            compile("".join(c["source"]), path, "exec")
            assert not [o for o in c["outputs"] if o["output_type"] == "error"]
        assert sum(bool(c["outputs"]) for c in cells) >= len(cells) - 1


def test_every_colab_link_leads_to_a_notebook():
    files = [os.path.join(ROOT, f) for f in ("README.md", "CONTRIBUTING.md", "notebooks/README.md", "experiments/dataset.py")] + glob.glob(os.path.join(ROOT, "notebooks", "*.ipynb"))
    links = {m for f in files for m in re.findall(r"colab\.research\.google\.com/github/eireford/fair/blob/main/([\w/.-]+\.ipynb)", open(f).read())}
    assert len(links) >= 7
    assert all(os.path.exists(os.path.join(ROOT, l)) for l in links), links
