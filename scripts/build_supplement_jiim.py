"""
Make the JIIM versions of the supplement (Electronic Supplementary Material, "Online Resource 1")
from paper/supplement.tex (run scripts/make_supplement.py first). Writes, in paper/jiim/:
  ESM1_full.tex     with title, journal, authors and the corresponding author's address
  ESM1_blinded.tex  for double-blind review: no names, no affiliation, anonymized repository link
FigS1_proximity_examples.pdf must be in the same folder. Usage: python scripts/build_supplement_jiim.py
"""
import os
import re

P = "paper"
OUT = os.path.join(P, "jiim")
src = open(os.path.join(P, "supplement.tex"), encoding="utf-8").read()
REPO = "https://github.com/Sisty37/reliable-fed-derm"
ANON = "https://anonymous.4open.science/r/reliable-fed-derm"  # TODO: replace with the anonymized link
TITLE = "Lesion-level leakage and client-level reliability in Fed-ISIC2019: an audit of federated skin lesion classification"

def tidy(d):
    """Presentation fixes only (no result changes)."""
    d = re.sub(r"(?<!\\)\bneighbor", "neighbour", d)
    d = re.sub(r"(?<!\\)\bcentered\b", "centred", d)
    d = re.sub(r"(?<!\\)\bcentering\b", "centring", d)
    for a, b in [("effb0frozen\\_pooled\\_e20 - effb0frozen\\_fedavg\\_r9", "A-frozen: pooled $-$ FedAvg"),
                 ("effb0frozen\\_local\\_e20 - effb0frozen\\_fedavg\\_r9", "A-frozen: local-only $-$ FedAvg"),
                 ("pandermfrozen\\_fedper\\_r9 - pandermfrozen\\_fedavg\\_r9", "B: FedPer-style head $-$ FedAvg"),
                 ("pandermfrozen\\_pooled\\_e20 - pandermfrozen\\_fedavg\\_r9", "B: pooled $-$ FedAvg"),
                 ("pandermfrozen\\_local\\_e20 - pandermfrozen\\_fedavg\\_r9", "B: local-only $-$ FedAvg"),
                 ("fedper\\_r9 - fedavg\\_r9", "A: FedPer $-$ FedAvg"),
                 ("pooled\\_e20 - fedavg\\_r9", "A: pooled $-$ FedAvg"),
                 ("local\\_e20 - fedavg\\_r9", "A: local-only $-$ FedAvg"),
                 ("Values below 1 mean that the pre-specified approximation is overestimated by the approximation",
                  "Values below 1 mean that the pre-specified approximation overestimates the variance")]:
        assert d.count(a) == 1, a
        d = d.replace(a, b)
    d = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}",
               lambda m: re.sub(r"(?<=[\s\[(&/])-(?=\d)", "$-$", m.group(0)), d, flags=re.S)
    d = re.sub(r"\n*(\\begin\{(?:table\*?|figure)\})", r"\n\n\1", d)          # floats never inside a sentence
    d = re.sub(r"(\\end\{(?:table\*?|figure)\})\n*", r"\1\n\n", d)
    # a section that starts with a table keeps its heading on the same page as the table
    d = d.replace("\\usepackage[section]{placeins}", "\\usepackage[section]{placeins}\n\\usepackage{float}", 1)

    def keep(m):
        rows = d[m.end():d.find("\\end{", m.end())].count("\\\\")
        if rows > 45:
            return "\\clearpage\n" + m.group(1) + "\\begin{" + m.group(2) + "}[H]\\renewcommand{\\arraystretch}{0.92}"
        return m.group(1) + "\\begin{" + m.group(2) + "}[H]"
    d = re.sub(r"(\\section\*\{[^}]*\}\s*)\\begin\{(table\*?|figure)\}\[[^\]]*\]", keep, d)
    return d.replace("\\begin{table*}", "\\begin{table}").replace("\\end{table*}", "\\end{table}")


src = tidy(src)

old_title = src[src.index("\\title{"): src.index("\\date{}")]

full_head = ("\\title{Online Resource 1\\\\[4pt]\\large " + TITLE + "}\n"
             "\\author{Journal of Imaging Informatics in Medicine\\\\[4pt]\n"
             "Abu Jafar Sisty, Md. Mintajur Rahman Emon, Niloy Roy, Abhijit Bhowmik, Md. Saef Ullah Miah\\\\\n"
             "Department of Computer Science, American International University-Bangladesh, Dhaka, Bangladesh\\\\\n"
             "Corresponding author: Abu Jafar Sisty, \\url{22-49133-3@student.aiub.edu}}\n")
blind_head = ("\\title{Online Resource 1\\\\[4pt]\\large " + TITLE + "}\n"
              "\\author{Journal of Imaging Informatics in Medicine (manuscript blinded for review)}\n")

for name, head, url in (("ESM1_full.tex", full_head, REPO), ("ESM1_blinded.tex", blind_head, ANON)):
    doc = src.replace(old_title, head).replace(REPO, url)
    doc = doc.replace("\\graphicspath{{../figures/}{figures/}}", "\\graphicspath{{figures/}{figure/}{Figures/}{./}{../figures/}}")
    if "blinded" in name:
        for s in ("Sisty", "Emon", "Niloy", "Bhowmik", "Miah", "aiub", "American International"):
            assert s not in doc, s
    open(os.path.join(OUT, name), "w", encoding="utf-8").write(doc)
    print("saved", os.path.join(OUT, name))
