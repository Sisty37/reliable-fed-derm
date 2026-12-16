"""
Build paper/paper_single.tex for Overleaf: paper/main.tex with every \\input{sections/...} and every
\\inputtable{...} replaced by the file's content (tables from tables/). Usage: python scripts/build_single.py
"""
import os
import re

P = "paper"
main = open(os.path.join(P, "main.tex"), encoding="utf-8").read()


def sec(m):
    return open(os.path.join(P, m.group(1) + ".tex"), encoding="utf-8").read().rstrip("\n")


def tab(m):
    return open(os.path.join("tables", m.group(1) + ".tex"), encoding="utf-8").read().rstrip("\n")


out = re.sub(r"\\input\{(sections/[^}]+)\}", lambda m: sec(m), main)
out = re.sub(r"(?<!newcommand\{)\\inputtable\{([^}]+)\}", lambda m: tab(m), out)
assert "\\input{sections/" not in out

# inline the bibliography (Vancouver items from paper/bibitems_vancouver.tex) in order of first citation
items = {}
src = open(os.path.join(P, "bibitems_vancouver.tex"), encoding="utf-8").read()
for chunk in re.split(r"(?=\\bibitem\{)", src)[1:]:
    items[re.match(r"\\bibitem\{([^}]+)\}", chunk).group(1)] = chunk.strip()
body = out[: out.index("\\bibliography{refs}")]
order = []
for group in re.findall(r"\\cite[tp]?\{([^}]+)\}", body):
    for k in group.split(","):
        k = k.strip()
        if k not in order:
            order.append(k)
missing = [k for k in order if k not in items]
assert not missing, f"no bibitem for {missing}"
bib = "\\begin{thebibliography}{99}\n\n" + "\n\n".join(items[k] for k in order) + "\n\n\\end{thebibliography}"
out = out.replace("\\bibliography{refs}", bib)
open(os.path.join(P, "paper_single.tex"), "w", encoding="utf-8").write(out)
print(f"saved {P}/paper_single.tex ({len(out.splitlines())} lines, {len(order)} references)")
