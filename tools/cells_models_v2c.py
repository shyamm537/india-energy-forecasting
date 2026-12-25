exec(open("../tools/cells_models_v2b.py").read())
_base = CELLS
exec(open("../tools/cells_boxcox.py").read())
_bc = [(k, t.replace("## Does a Box-Cox", "## 5. Does a Box-Cox") if k == "md" else t) for k, t in CELLS]
CELLS = _base + _bc
