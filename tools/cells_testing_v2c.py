exec(open("../tools/cells_testing_v2.py").read())
_base = CELLS
exec(open("../tools/cells_boxcox.py").read())
_bc = [(k, t.replace("## Does a Box-Cox", "## 7. Does a Box-Cox") if k == "md" else t) for k, t in CELLS]
CELLS = _base + _bc
