"""Tiny notebook builder/runner (no nbformat/ipykernel needed): executes each code cell in one namespace,
captures stdout, the last expression (DataFrames as text + html) and matplotlib figures, and writes a
real .ipynb with those outputs. Usage: python run_nb.py cells.py out.ipynb  (cells.py defines CELLS)."""
import ast, base64, contextlib, io, json, sys, traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def src_lines(text):
    lines = text.strip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def run(cells):
    ns, out_cells, count = {"__name__": "__main__"}, [], 0
    for kind, text in cells:
        if kind == "md":
            out_cells.append({"cell_type": "markdown", "metadata": {}, "source": src_lines(text)})
            continue
        count += 1
        outputs = []
        buf = io.StringIO()
        tree = ast.parse(text)
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(tree, "<cell>", "exec"), ns)
                val = eval(compile(ast.Expression(last.value), "<cell>", "eval"), ns) if last else None
        except Exception:
            val = None
            buf.write(traceback.format_exc())
            outputs.append({"output_type": "error", "ename": "Error", "evalue": "see traceback",
                            "traceback": traceback.format_exc().split("\n")})
        if buf.getvalue():
            outputs.insert(0, {"output_type": "stream", "name": "stdout", "text": src_lines(buf.getvalue())})
        if val is not None:
            data = {"text/plain": src_lines(repr(val))}
            if hasattr(val, "to_html"):
                data["text/html"] = src_lines(val.to_html())
            outputs.append({"output_type": "execute_result", "execution_count": count, "metadata": {}, "data": data})
        for num in plt.get_fignums():
            fig = plt.figure(num)
            b = io.BytesIO(); fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(b.getvalue()).decode(),
                                     "text/plain": ["<Figure>"]}})
        plt.close("all")
        out_cells.append({"cell_type": "code", "execution_count": count, "metadata": {},
                          "source": src_lines(text), "outputs": outputs})
        print(f"cell {count} done", flush=True)
    return {"cells": out_cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


if __name__ == "__main__":
    ns = {}
    exec(open(sys.argv[1]).read(), ns)
    nb = run(ns["CELLS"])
    json.dump(nb, open(sys.argv[2], "w"), indent=1)
    print("wrote", sys.argv[2])
