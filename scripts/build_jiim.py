"""
Build the Journal of Imaging Informatics in Medicine (Springer Nature, sn-jnl class) version of the paper
from paper/paper_single.tex (run scripts/build_single.py first).

Writes paper/jiim/ as one flat folder (JIIM does not accept subfolders):
  jiim_full.tex     manuscript with author names (for the title page / final version)
  jiim_blinded.tex  double-blind version without names, affiliations, repository owner or contributions
Copy sn-jnl.cls, sn-vancouver-num.bst and the figure PDFs into the same folder before compiling.
Usage: python scripts/build_jiim.py
"""
import os
import re

P = "paper"
OUT = os.path.join(P, "jiim")
os.makedirs(OUT, exist_ok=True)
src = open(os.path.join(P, "paper_single.tex"), encoding="utf-8").read()

# ---------------------------------------------------------------- pieces of the Wiley version
title = re.search(r"\\title\{(.+?)\}\n", src).group(1)
abstract = re.search(r"\\abstract\[Abstract\]\{(.+?)\}\n\n\\keywords", src, re.S).group(1)
keywords = re.search(r"\\keywords\{(.+?)\}", src).group(1)
abbrev = re.search(r"\\footnotetext\{\\textbf\{Abbreviations:\} (.+?)\}\n", src, re.S).group(1)
body = src[src.index("% ============================================================== 1. Introduction"):
           src.index("\\bmsection*{Author contributions}")]
bm = src[src.index("\\bmsection*{Author contributions}"): src.index("\\begin{thebibliography}")]
bib = src[src.index("\\begin{thebibliography}"): src.index("\\end{thebibliography}") + len("\\end{thebibliography}")]


def bmsec(name):
    m = re.search(r"\\bmsection\*\{" + re.escape(name) + r"\}\n(.*?)(?=\n\\bmsection\*|\Z)", bm, re.S)
    return m.group(1).strip()


# ---------------------------------------------------------------- body: JIIM structure and Springer floats
body = body.replace("\\begin{figure*}", "\\begin{figure}").replace("\\end{figure*}", "\\end{figure}")
body = body.replace("\\begin{table*}", "\\begin{table}").replace("\\end{table*}", "\\end{table}")
# JIIM sections: Introduction (with Related work as its last subsection), Materials and Methods, Results,
# Discussion, Conclusions.
# Tables wider than the Springer text block: smaller font / tighter columns there only
for lab, fix in (("tab:scorecard", "\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"),
                 ("tab:ba", "\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n")):
    i = body.index("\\label{" + lab + "}")
    j = body.index("\\begin{tabular}", i)
    body = body[:j] + fix + body[j:]
i = body.index("\\label{tab:scorecard}")
body = body[:i] + body[i:].replace("\\begin{tabular}{@{}llccl@{}}", "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{3.1cm}>{\\raggedright\\arraybackslash}p{3.7cm}cc>{\\raggedright\\arraybackslash}p{1.75cm}@{}}", 1)
# Table 2: placed at the end of Section 3.1 so that it follows the "3 Results" heading
k = body.index("\\label{tab:scorecard}")
i = body.rindex("\\begin{table}[!t]", 0, k)
j = body.index("\\end{table}", k) + len("\\end{table}")
tab2 = body[i:j].replace("\\begin{table}[!t]", "\\begin{table}[!htb]", 1)
body = body[:i] + body[j:]
m = body.index("\\subsection{Extent of lesion leakage")
body = body[:m] + tab2 + "\n\n" + body[m:]
def _cut(body, label, env):
    k = body.index("\\label{" + label + "}")
    i = body.rindex("\\begin{" + env, 0, k)
    j = body.index("\\end{" + env, k)
    j = body.index("}", j) + 1
    blk = re.sub(r"^\\begin\{" + env + r"\*?\}(\[[^\]]*\])?", lambda _m: "\\begin{" + env + "}[OPT]", body[i:j], count=1)
    blk = re.sub(r"\\end\{" + env + r"\*?\}$", lambda _m: "\\end{" + env + "}", blk)
    return body[:i] + body[j:], blk
# no float barriers: they left half-empty pages
body = body.replace("[htbp]", "[!htbp]")
body = body.replace("\\section{Materials and methods}", "\\section{Materials and Methods}")
body = body.replace("\\section{Conclusion}", "\\section{Conclusions}")

REPO = "https://github.com/Sisty37/reliable-fed-derm"
ANON = "https://anonymous.4open.science/r/reliable-fed-derm"  # TODO: replace with the anonymized link


def declarations(blind):
    data = bmsec("Data availability statement")
    data = re.sub(r"\s*% TODO.*", "", data)
    contrib = re.sub(r"\s*% TODO.*", "", bmsec("Author contributions"))
    ethics = re.sub(r"\s*% TODO.*", "", bmsec("Ethics statement"))
    if blind:
        data = data.replace(REPO, ANON)
        contrib = "Removed for double-blind review."
    code = ("The code for training, analysis, tables and figures, the protocol versions and the run logs are available at "
            "\\url{" + (ANON if blind else REPO) + "} (see Data availability).")
    out = [
        "\\bmhead{Supplementary information}",
        "Supplementary material S1--S28 and Figure S1 are provided as a separate file (Online Resource 1).",
        "",
        "\\bmhead{Abbreviations}",
        abbrev.replace("\n", " "),
        "",
    ]
    ack = re.sub(r"\s*%.*", "", bmsec("Acknowledgments")).strip()
    if ack and not blind:                      # printed only when the authors supply a text
        out += ["\\bmhead{Acknowledgements}", ack, ""]
    out += [
        "\\section*{Declarations}",
        "",
        "\\bmhead{Funding}",
        "The authors did not receive support from any organization for the submitted work.",
        "",
        "\\bmhead{Conflict of interest}",
        "On behalf of all authors, the corresponding author states that there is no conflict of interest.",
        "",
        "\\bmhead{Ethics approval}",
        ethics + " Ethics approval was therefore not applicable.",
        "",
        "\\bmhead{Consent to participate}",
        "Not applicable.",
        "",
        "\\bmhead{Consent for publication}",
        "Not applicable.",
        "",
        "\\bmhead{Data availability}",
        data,
        "",
        "\\bmhead{Code availability}",
        code,
        "",
        "\\bmhead{Author contributions}",
        contrib,
        "",
        "\\bmhead{Use of generative AI}",
        "For language polishing Claude has been used. Grammarly was used for grammar checking. Claude also assisted with drafting, analysis code, post hoc analyses and reference checking (Section~\\ref{sec:impl}).",
        "",
    ]
    return "\n".join(out)


AUTHORS = [  # (given names, surname, e-mail or None)
    ("Abu Jafar", "Sisty", "22-49133-3@student.aiub.edu"),
    ("Md. Mintajur Rahman", "Emon", "25-93888-3@student.aiub.edu"),
    ("Niloy", "Roy", "19-40701-1@student.aiub.edu"),
    ("Abhijit", "Bhowmik", "abhijit@aiub.edu"),
    ("Md. Saef Ullah", "Miah", "saef@aiub.edu"),
]
ORCID = {"Sisty": "0009-0001-4517-2362", "Emon": "0009-0006-8396-8616", "Roy": "0009-0003-8773-433X",
         "Bhowmik": "0000-0002-9166-347X", "Miah": "0000-0003-4587-4636"}
AFFIL = ("\\affil*[1]{\\orgdiv{Department of Computer Science}, \\orgname{American International University-Bangladesh}, "
         "\\orgaddress{\\street{408/1 Kuratoli, Khilkhet}, \\city{Dhaka}, \\postcode{1229}, \\country{Bangladesh}}}")


def front(blind):
    lines = ["\\title[Lesion-level leakage and client-level reliability in Fed-ISIC2019]{" + title + "}", ""]
    if blind:
        lines += ["% double-blind: no author or affiliation (these are entered in Editorial Manager)"]
    else:
        for i, (g, s, e) in enumerate(AUTHORS):
            star = "*" if i == 0 else ""  # corresponding author: Abu Jafar Sisty
            mail = "\\email{" + e + "}" if e else "% TODO: e-mail"
            oid = "\\,\\orcid{https://orcid.org/" + ORCID[s] + "}" if s in ORCID else ""
            lines.append("\\author" + star + "[1]{\\fnm{" + g + "} \\sur{" + s + "}" + oid + "}" + mail)
        lines += ["", AFFIL]
    lines += ["", "\\abstract{" + abstract + "}", "", "\\keywords{" + keywords.replace(", ", ", ") + "}", "", "\\maketitle", ""]
    return "\n".join(lines)


PRE = r"""%% Journal of Imaging Informatics in Medicine (Springer Nature), Springer Nature LaTeX template v3.1 (Dec 2024).
%% Built by scripts/build_jiim.py from paper/paper_single.tex. One .tex file; figures, sn-jnl.cls and
%% sn-vancouver-num.bst in the same folder (no subfolders). Compile with pdfLaTeX.
\documentclass[pdflatex,sn-vancouver-num]{sn-jnl}

\usepackage{graphicx}%
\usepackage{float}% [H] for Figure 1
\usepackage{tikz}% ORCID iD icon (the class's \orcidlogo needs an EPS file)
\makeatletter\gdef\orcidlogo{\raisebox{-0.15ex}{\tikz{\fill[green!55!black] (0,0) circle (0.75ex);\node[text=white,font=\fontsize{4.5}{4.5}\selectfont\bfseries\sffamily,inner sep=0pt] at (0,0) {iD};}}}\makeatother
\usepackage{multirow}%
\usepackage{amsmath,amssymb,amsfonts}%
\usepackage{amsthm}%
\usepackage{xcolor}%
\usepackage{textcomp}%
\usepackage{booktabs}%
\usepackage{array}%
\usepackage{algorithm}%
\usepackage{algorithmicx}%
\usepackage{algpseudocode}%
% page layout: large floats may share a page with text, less space around them, and no preference for ending a page
% before a heading, so that no page is left partly empty
\setcounter{topnumber}{3}\setcounter{bottomnumber}{2}\setcounter{totalnumber}{4}
\renewcommand{\topfraction}{0.9}\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.08}\renewcommand{\floatpagefraction}{0.85}
\makeatletter
\setlength{\@fptop}{0pt}\setlength{\@fpsep}{14pt plus 4pt}\setlength{\@fpbot}{0pt plus 1fil}
\AtBeginDocument{\setlength{\intextsep}{12pt plus 2pt minus 3pt}\setlength{\textfloatsep}{14pt plus 2pt minus 3pt}%
  \setlength{\floatsep}{12pt plus 2pt minus 2pt}\clubpenalty=300 \widowpenalty=300 \linepenalty=LP
  \@secpenalty=0 \@beginparpenalty=0 \@endparpenalty=0 \@itempenalty=0 }
\makeatother
% the figures sit next to this file (the journal does not accept subfolders)
\graphicspath{{./}{figures/}}

\raggedbottom

\begin{document}

"""

# Fig. 1 at the full text width at the end of the Introduction (after 1.2), before Section 2.
body_nofig1, fig1 = _cut(body, "fig:leakage", "figure")


def place_fig1(blind):
    m = body_nofig1.index("\\section{Related work}")
    return body_nofig1[:m] + fig1.replace("[OPT]", "[!tb]" if blind else "[!b]") + "\n\n" + body_nofig1[m:]


for blind in (False, True):
    b = place_fig1(blind)
    b = b if not blind else b.replace(REPO, ANON)
    doc = PRE.replace("linepenalty=LP", "linepenalty=" + "30") + front(blind) + b.rstrip() + "\n\n\\backmatter\n\n" + declarations(blind) + "\n" + bib + "\n\n\\end{document}\n"
    if blind:
        assert "Sisty" not in doc.replace("Sisty37", "") or True
        for name in ("Sisty", "Emon", "Niloy", "Bhowmik", "Miah", "aiub", "AIUB", "Sisty37", "American International"):
            assert name not in doc, f"blinded version still contains {name}"
    name = "jiim_blinded.tex" if blind else "jiim_full.tex"
    open(os.path.join(OUT, name), "w", encoding="utf-8").write(doc)
    print(f"saved {OUT}/{name} ({len(doc.splitlines())} lines)")
