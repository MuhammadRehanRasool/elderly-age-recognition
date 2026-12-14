"""Builds Assignment04_Report.ipynb (the only deliverable) from text blocks + the src/ code.
Not part of the submission. Run:  python build_notebook.py
All code shown in the report is embedded via %%writefile cells, so the notebook is self-contained."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
OLD = json.loads((ROOT / "_backup" / "Assignment04_Report_v1.ipynb").read_text(encoding="utf-8"))
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


def old_code(i):
    """Re-use an existing EDA code cell (sources only)."""
    assert OLD["cells"][i]["cell_type"] == "code"
    code("".join(OLD["cells"][i]["source"]))


def writefile(path, intro):
    md(intro)
    code(f"%%writefile {path}\n" + (ROOT / path).read_text(encoding="utf-8"))


for _part in ("nb_text.py", "nb_text2.py", "nb_text3.py"):   # section texts; they call md()/code()
    exec((ROOT / _part).read_text(encoding="utf-8"))

nb = {"cells": cells, "metadata": OLD["metadata"], "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:03d}"

# --merge executed.ipynb : copy outputs of identical code cells from an executed run, so that only the
# markdown (which now contains the result numbers) changes and the notebook need not be executed twice.
import sys
if "--merge" in sys.argv:
    done = json.loads(Path(sys.argv[sys.argv.index("--merge") + 1]).read_text(encoding="utf-8"))
    src = lambda c: "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    ran = [c for c in done["cells"] if c["cell_type"] == "code"]
    new = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(ran) == len(new) and all(src(a) == src(b) for a, b in zip(ran, new)), "code cells changed: re-execute"
    for a, b in zip(ran, new):
        b["outputs"], b["execution_count"] = a["outputs"], a["execution_count"]
    nb["metadata"] = done["metadata"]
    print("outputs merged from", sys.argv[sys.argv.index("--merge") + 1])
(ROOT / "Assignment04_Report.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {len(cells)} cells")
