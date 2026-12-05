"""Convert the Markdown draft sections to LaTeX fragments without touching their wording.

Usage: python3 -I build.py <draft_paper_dir> <out_dir>
Only typesetting changes: headings, math, citations -> natbib, cross-references -> \ref,
Markdown tables -> booktabs. Section 6 is not generated here (hand-written file).
"""
import re, subprocess, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from human_text import FIG_CAPTIONS, TABLE_CAPTIONS

SRC, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
SEC = OUT / "sections"

KEYS = {
    ("Witt", "2020"): "dewitt2020", ("Du", "2023"): "du2023", ("Foerster", "2018"): "foerster2018",
    ("Gupta", "2017"): "gupta2017", ("Hughes", "2018"): "hughes2018", ("Jaques", "2019"): "jaques2019",
    ("Leibo", "2021"): "leibo2021", ("Leibo", "2017"): "leibo2017", ("Lu", "2022"): "lu2022",
    ("McKee", "2020"): "mckee2020", ("McMahan", "2017"): "mcmahan2017", ("Ndousse", "2021"): "ndousse2021",
    ("Ng", "1999"): "ng1999", ("Perolat", "2017"): "perolat2017", ("Schulman", "2016"): "schulman2016",
    ("Schulman", "2017"): "schulman2017", ("Suarez", "2019"): "suarez2019", ("Sunehag", "2018"): "sunehag2018",
    ("Yu", "2022"): "yu2022",
}

# exact Markdown -> math replacements (whitespace-insensitive); each must match exactly `n` times
TYPOS = {
    # file: [(as in the draft, corrected)]
    "03_environment.md": [(r"0\.75 and\s+1/\.", "0.75 and 1.")],
}

MATH = {
    "03_environment.md": [
        (r"At tick \*t\* the state \*s_t\*", r"At tick $t$ the state $s_t$", 1),
        (r"Each agent \*i\* receives", r"Each agent $i$ receives", 1),
        (r"\*o_t\^i\*", r"$o_t^i$", 1), (r"\*a_t\^i\*", r"$a_t^i$", 1), (r"\*r_t\^i\*", r"$r_t^i$", 1),
        (r"well-being \*W\* \(", r"well-being $W$ (", 1),
        (r"γ·\*W\*\(after\) − \*W\*\(before\)", r"$\\gamma \\cdot W(\\text{after}) - W(\\text{before})$", 1),
        (r"\*r'_i\* = \(1 − α\) · \*r_i\* \+ α · \(1/N\) Σ_j \*r_j\*,",
         r"\\begin{equation}\\label{eq:alpha}\n r'_i = (1 - \\alpha)\\, r_i + \\alpha \\cdot \\frac{1}{N} \\sum_j r_j ,\n\\end{equation}", 1),
        (r"over all \*N\* = 8 agents", r"over all $N = 8$ agents", 1),
        (r"weight \(1 − α\) \+ α/8:", r"weight $(1 - \\alpha) + \\alpha/8$:", 1),
    ],
    "02_related_work.md": [
        (r"\(1 − α\)·R_i \+ α·R_j", r"$(1 - \\alpha) \\cdot R_i + \\alpha \\cdot R_j$", 1),
    ],
    "04_methods.md": [(r"\(3 × 10⁻⁴\)", r"($3 \\times 10^{-4}$)", 1)],
}

FIGS = {
    "1": ("fig1_survival_by_alpha.png", 0.80,
          "Survival on held-out worlds by α. Dots are seeds at 10M agent-steps, the line is the 10M seed mean, "
          "and hollow markers are the same seeds at 20M. Dashed lines are the reference policies (Section~\\ref{sec:4.4})."),
    "2": ("fig2_violence_by_alpha.png", 0.80,
          "Inter-agent violence on held-out worlds by α at 10M agent-steps: strikes landing on other agents (left) "
          "and the share of deaths by violence (right). Dots are seeds; the line is the seed mean."),
    "3": ("fig3_training.png", 0.95,
          "Mean age at death in the training worlds. Left: the α sweep to 10M agent-steps, mean over seeds. "
          "Right: α = 0.5 and α = 1 extended to 20M (thick: mean of 3 seeds; thin: each seed)."),
    "4": ("fig4_causes_by_alpha.png", 0.85,
          "Causes of death on held-out worlds by α (mean over 3 seeds, 10M agent-steps)."),
}


def cell(s):
    s = s.strip()
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    return s.replace("%", r"\%").replace("&", r"\&")


def md_table(lines):
    rows = [[cell(c) for c in ln.strip().strip("|").split("|")] for ln in lines if not re.match(r"^\|\s*-", ln)]
    return rows


def tabular(rows, spec, size=""):
    out = [size, r"\begin{tabular}{%s}" % spec, r"\toprule", " & ".join(rows[0]) + r" \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows[1:]]
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(x for x in out if x)


def figure(n):
    f, w, _ = FIGS[n]
    cap = FIG_CAPTIONS[n]
    return ("\\begin{\\widefig}[t]\n\\centering\n\\includegraphics[width=%.2f\\dimexpr\\figscale\\linewidth\\relax]{figures/%s}\n"
            "\\setfigno{%s}\\caption{%s}\\label{fig:%s}\n\\end{\\widefig}" % (w, f, n, cap, n))


def cites(t):
    def key(name, year):
        return KEYS[(name.split()[-1], year)]
    t = re.sub(r"De Witt et al\.[ ~]\((\d{4})\)", lambda m: r"\Citet{%s}" % key("Witt", m[1]), t)
    t = re.sub(r"((?:de )?[A-Z][A-Za-z]+) et al\.[ ~]\((\d{4})\)", lambda m: r"\citet{%s}" % key(m[1], m[2]), t)
    t = t.replace("Peysakhovich and Lerer (2018)", r"\citet{peysakhovich2018}")
    t = re.sub(r"((?:de )?[A-Z][A-Za-z]+) et al\., (\d{4})", lambda m: r"\citealp{%s}" % key(m[1], m[2]), t)
    t = t.replace(r"Sutton \& Barto, 2018", r"Sutton \& Barto, \citeyear{sutton2018}")
    assert "et al." not in t, [m for m in re.findall(r".{30}et al\..{20}", t)]
    return t


def refs(t):
    t = re.sub(r"Sections (\d) and (\d)", r"Sections~\\ref{sec:\1} and~\\ref{sec:\2}", t)
    t = re.sub(r"Section (\d(?:\.\d)?)", r"Section~\\ref{sec:\1}", t)
    t = t.replace("Tables A–C", r"Tables~\ref{tab:A}–\ref{tab:C}")
    t = re.sub(r"Table ([ABC])\b", r"Table~\\ref{tab:\1}", t)
    t = re.sub(r"Figure (\d)", r"Figure~\\ref{fig:\1}", t)
    t = t.replace("Appendix A", r"Appendix~\ref{app:A}")
    return t


def convert(name):
    md = (SRC / name).read_text(encoding="utf8")
    for pat, rep in TYPOS.get(name, []):
        md, k = re.subn(pat, rep, md)
        assert k == 1, (name, pat, k)
        print("typo fixed in", name, ":", pat, "->", rep)
    for pat, rep, n in MATH.get(name, []):
        pat = re.sub(r" ", r"\\s+", pat)
        md, k = re.subn(pat, rep, md)
        assert k == n, (name, pat, k)
    md = re.sub(r"(\*\*Contributions\.\*\*)\n(1\. )", r"\1\n\n\2", md)
    # headings -> raw LaTeX with stable labels
    def head(m):
        level, num, title = len(m[1]), m[2], m[3].strip()
        cmd = {1: "section", 2: "subsection"}[level]
        return "\\%s{%s}\\label{sec:%s}" % (cmd, title, num)
    md = re.sub(r"^(#{1,2}) (\d(?:\.\d)?) (.+)$", head, md, flags=re.M)
    # figure comments -> placeholders ; other comments dropped by pandoc
    md = re.sub(r"<!-- Figure (\d): [^>]*-->", r"FIGUREPLACEHOLDER\1", md)
    # pipe tables -> placeholders
    tables = []
    def tab(m):
        tables.append(md_table(m[0].strip().splitlines()))
        return "TABLEPLACEHOLDER%d\n" % (len(tables) - 1)
    md = re.sub(r"(?:^\|.*\n)+", tab, md, flags=re.M)
    tex = subprocess.run(["pandoc", "-f", "markdown", "-t", "latex", "--wrap=none"], input=md,
                         capture_output=True, text=True, check=True).stdout
    tex = refs(cites(tex))
    tex = re.sub(r"FIGUREPLACEHOLDER(\d)", lambda m: figure(m[1]), tex)
    return tex, tables


def main():
    SEC.mkdir(parents=True, exist_ok=True)
    for name in ["01_introduction.md", "02_related_work.md", "03_environment.md", "04_methods.md",
                 "05_results.md", "07_discussion.md", "08_conclusion.md"]:
        tex, tables = convert(name)
        if name == "01_introduction.md":
            assert tex.count("Agon asks whether") == 1
            tex = tex.replace("Agon asks whether", "\\dropcap{A}{gon} asks whether")
        if name == "05_results.md":
            gap = tabular(tables[0], "@{}>{\\raggedright\\arraybackslash}p{0.30\\gapw}>{\\centering\\arraybackslash}p{0.20\\gapw}>{\\centering\\arraybackslash}p{0.20\\gapw}>{\\centering\\arraybackslash}p{0.22\\gapw}@{}", r"\footnotesize\setlength{\tabcolsep}{3pt}\setlength{\gapw}{\linewidth}\ifdim\gapw>11.5cm\setlength{\gapw}{11.5cm}\fi")
            tex = tex.replace("TABLEPLACEHOLDER0", "\\begin{center}\n%s\n\\end{center}" % gap)
            for num, tab in (("5.1", "B"), ("5.3", "A"), ("5.6", "C")):
                k = "\\label{sec:%s}" % num
                assert tex.count(k) == 1
                tex = tex.replace(k, k + "\n\n\\input{sections/table%s}" % tab)
        assert "PLACEHOLDER" not in tex, name
        (SEC / name.replace(".md", ".tex")).write_text(tex, encoding="utf8")

    # Tables A-C from tables.md, numbers copied by the parser, not by hand
    tm = (SRC / "tables.md").read_text(encoding="utf8")
    blocks = [md_table(b.strip().splitlines()) for b in re.findall(r"(?:^\|.*\n?)+", tm, flags=re.M)]
    A, B, C = blocks
    A[0] = [A[0][0]] + [re.sub(r" \(3\)", "", h) for h in A[0][1:]]
    out = []
    out.append("\\begin{\\widetab}[t]\n\\centering\n\\settabno{1}\\caption{The α sweep at 10M agent-steps on held-out worlds: "
               "seed mean, with the lowest and highest seed in parentheses (3 seeds per α).}\\label{tab:A}\n"
               "\\resizebox{\\linewidth}{!}{%%\n%s}\n\\end{\\widetab}" % tabular(A, "@{}>{\\raggedright\\arraybackslash}p{3.4cm}ccccc@{}", "\\small"))
    out.append("\\begin{\\widetab}[t]\n\\centering\n\\settabno{2}\\caption{The development path, experiments 01, 02 and 04, per seed. "
               "References (living ticks per death): random (8 agents) 190; scripted forager (8) 1,171; "
               "one learner alone 1,433; harmless strikes, α = 0, 2,275.}\\label{tab:B}\n"
               "%s\n\\end{\\widetab}" % tabular(B, "@{}>{\\raggedright\\arraybackslash}p{4.4cm}*{4}{>{\\centering\\arraybackslash}p{2.5cm}}@{}", "\\small"))
    out.append("\\begin{\\widetab}[t]\n\\centering\n\\settabno{3}\\caption{Training length, 10M → 20M agent-steps. Each 20M run is its "
               "10M run trained for another 10M.}\\label{tab:C}\n"
               "%s\n\\end{\\widetab}" % tabular(C, "@{}>{\\raggedright\\arraybackslash}p{2.5cm}>{\\centering\\arraybackslash}p{3.5cm}*{4}{>{\\centering\\arraybackslash}p{1.9cm}}@{}", "\\small"))
    names = ["tableA.tex", "tableB.tex", "tableC.tex"]
    for n, t in zip(names, out):
        key = n[5]                                   # tableA.tex -> "A"
        t, k = re.subn(r"\\caption\{.*?\}\\label\{tab:%s\}" % key,
                       lambda m: "\\caption{%s}\\label{tab:%s}" % (TABLE_CAPTIONS[key], key), t, flags=re.S)
        assert k == 1, (n, k)
        (SEC / n).write_text(t + "\n", encoding="utf8")
    print("ok")

main()
