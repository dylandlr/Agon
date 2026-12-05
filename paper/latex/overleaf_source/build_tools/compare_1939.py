"""Independent check: every one of the 40 passages in the paper sources, compared word by word with the text
Dylan sent at 19:39. Prints each difference. Run from anywhere: python3 build_tools/compare_1939.py"""
import re, difflib, importlib.util, pathlib
P = pathlib.Path(__file__).resolve().parents[1]   # the paper folder (this file lives in build_tools/)
sent_raw = (P / 'build_tools/as_sent_1939.txt').read_text(encoding='utf8')
sent = [p.strip() for p in re.split(r'\n\s*\n', sent_raw) if p.strip()]

def plain(t):
    t = re.sub(r'(?m)^[ \t]*%.*\n', '', t)                 # whole-line comments
    t = re.sub(r'(?<!\\)%.*', '', t)                     # trailing comments
    t = re.sub(r'\\authornote\{[^{}]*\}', '', t)
    t = t.replace(r'\citet{du2023}', 'Du et al. (2023)').replace(r'\citep{lu2022}', '(Lu et al., 2022)')
    t = t.replace(r'Table~\ref{tab:params}', 'Table D')
    t = re.sub(r'~?\\ref\{(?:sec|app|tab|fig):([0-9A-Za-z.]+)\}', lambda m: ' ' + m.group(1), t)
    t = re.sub(r'(\d)–\s+(\d)', r'\1–\2', t)             # "3– 5" -> "3–5" after ref expansion
    t = re.sub(r'\\texttt\{([^{}]*)\}', r'\1', t)
    t = t.replace(r'\%', '%').replace('``', '"').replace("''", '"').replace(r'\{', '{').replace(r'\}', '}')
    t = t.replace(r'$\alpha$', 'α')
    t = t.replace(r'\textasciitilde{}', '\x00').replace('~', ' ').replace('\x00', '~')   # ties become spaces; a printed tilde stays
    return re.sub(r'\s+', ' ', t).strip()

now = []
# --- Section 6
s6 = (P / 'sections/06_exploratory_work.tex').read_text(encoding='utf8')
s6 = re.sub(r'(?m)^[ \t]*%.*\n', '', s6)
s6 = re.sub(r'\\(?:sub)?section\{[^{}]*\}\\label\{[^{}]*\}', '', s6)
s6 = s6.replace(r'\begin{itemize}', '').replace(r'\end{itemize}', '')
s6 = re.sub(r'\\item \\textbf\{[^{}]*\}', '', s6)
now += [plain(p) for p in re.split(r'\n\s*\n', s6) if p.strip()]
assert len(now) == 10, len(now)
# --- captions
spec = importlib.util.spec_from_file_location('ht', P / 'build_tools/human_text.py'); ht = importlib.util.module_from_spec(spec); spec.loader.exec_module(ht)
now += [plain(ht.FIG_CAPTIONS[k]) for k in ('2', '1', '4', '3')]
now += [plain(ht.TABLE_CAPTIONS[k]) for k in ('B', 'A', 'C')]
A = (P / 'sections/A_appendix.tex').read_text(encoding='utf8')
now.append(plain(re.search(r'\\caption\{(.*?)\}\\label\{tab:params\}', A, re.S).group(1)))
# --- abstract
ab = (P / 'sections/00_abstract.tex').read_text(encoding='utf8')
now.append(plain(re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', ab, re.S).group(1)))
# --- appendix A opening
now.append(plain(re.search(r'\\section\{Parameters\}\\label\{app:A\}\s*(.*?)\n\\authornote', A, re.S).group(1)))
# --- the reasons, in table order
body = re.search(r'\\midrule(.*?)\\bottomrule', A, re.S).group(1)
body = re.sub(r'(?m)^[ \t]*%.*\n', '', body)
rows = []
for line in body.split('\\\\'):
    cells = [c.strip() for c in re.split(r'(?<!\\)&', line)]
    if len(cells) == 3 and 'multicolumn' not in cells[0]:
        r = plain(cells[2])
        if r: rows.append((plain(cells[0].replace('\\midrule', '')), r))
now += [r for _, r in rows]
# --- appendix B
now.append(plain(re.search(r'\\section\{Code and assistance statement\}\\label\{app:B\}\s*(.*)', A, re.S).group(1)))

assert len(now) == len(sent) == 40, (len(now), len(sent))
norm = lambda s: re.sub(r'\s+', ' ', s.replace('$\\alpha$', 'α')).strip()
changed, nchanges = 0, 0
for i, (a, b) in enumerate(zip(sent, now), 1):
    a, b = norm(a), norm(b)
    if a == b: continue
    changed += 1
    aw, bw = a.split(), b.split()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, aw, bw, autojunk=False).get_opcodes():
        if tag != 'equal':
            nchanges += 1
            print(f'[{i:2d}] {tag:7s} sent: "{" ".join(aw[i1:i2])}"  ->  now: "{" ".join(bw[j1:j2])}"')
print(f'\npassages: 40   identical to what was sent: {40 - changed}   with changes: {changed}   word-level edit spans: {nchanges}')
print('reason rows:', [r for r, _ in rows])
