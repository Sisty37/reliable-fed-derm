"""
Make the JIIM versions of the supplement (Electronic Supplementary Material, "Online Resource 1")
from paper/supplement.tex (run scripts/make_supplement.py first). Writes, in paper/jiim/:
  ESM1_full.tex     with title, journal, authors and the corresponding author's address
  ESM1_blinded.tex  for double-blind review: no names, no affiliation, anonymized repository link
FigS1_proximity_examples.pdf must be in the same folder. Usage: python scripts/build_supplement_jiim.py
"""
import os

P = "paper"
OUT = os.path.join(P, "jiim")
src = open(os.path.join(P, "supplement.tex"), encoding="utf-8").read()
REPO = "https://github.com/Sisty37/reliable-fed-derm"
ANON = "https://anonymous.4open.science/r/reliable-fed-derm"  # TODO: replace with the anonymized link
TITLE = "Lesion-level leakage and client-level reliability in Fed-ISIC2019: an audit of federated skin lesion classification"
old_title = src[src.index("\\title{"): src.index("\\date{}")]

full_head = ("\\title{Online Resource 1\\\\[4pt]\\large " + TITLE + "}\n"
             "\\author{Journal of Imaging Informatics in Medicine\\\\[4pt]\n"
             "Abu Jafar Sisty, Md. Mintajur Rahman Emon, Niloy Roy, Abhijit Bhowmik, Md. Saef Ullah Miah\\\\\n"  # TODO: confirm authors
             "Department of Computer Science, American International University-Bangladesh, Dhaka, Bangladesh\\\\\n"
             "Corresponding author: Abu Jafar Sisty, \\url{22-49133-3@student.aiub.edu}}\n")  # TODO: corresponding author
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
