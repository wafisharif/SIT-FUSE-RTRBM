"""Colour-code version 14 by the review round in which each piece of text was added or changed.
Chain: O (original submission, Copy_(26)) -A-> v9 -B-> R19 (v9 + ZNAr edits) -N-> v10 -B-> v11 -N-> v12 -C-> v13 -C-> v14.
A = Reviewer W18h round (blue), B = Reviewer ZNAr round (orange), C = Reviewer xLgA round (purple), N = not reviewer-driven (uncoloured).
Colour is inserted only around runs of plain text atoms (words, inline math, citations/references, \textbf{..}) inside one brace/cell/paragraph segment;
never in the preamble, verbatim, tikzpicture, section titles, labels or command arguments. Changed display equations get \color after \begin{equation}.
Round-A runs need >= 3 non-space atoms or a digit/math/reference (single-word stylistic edits of that round stay black).
usage: rv_colorize_revisions.py CHAIN_DIR OUT_TEX"""
import re, sys, difflib
D, OUT = sys.argv[1], sys.argv[2]
import os
MACRO = os.environ.get("MACRO") == "1"  # emit \\RA{..}/\\RB{..}/\\RC{..} macros defined in revcolors.tex
STEPS = [("O.tex", None), ("v9/m.tex", "A"), ("R19n.tex", "B"), ("v10/m.tex", "B"), ("v11/m.tex", "B"), ("v12/m.tex", "N"), ("v13/m.tex", "C"), ("v14/m.tex", "C")]
COLOR = {"A": "revA", "B": "revB", "C": "revC"}
ATOMIC_ARGS = {"ref": 1, "eqref": 1, "cite": 1, "citep": 1, "citet": 1, "label": 1, "texttt": 1, "textit": 1, "emph": 1, "textbf": 1, "url": 1,
               "includegraphics": 1, "begin": 1, "end": 1, "section": 1, "subsection": 1, "subsubsection": 1, "paragraph": 1, "multicolumn": 2,
               "resizebox": 2, "setlength": 2, "usepackage": 1, "input": 1, "definecolor": 3, "hspace": 1, "vspace": 1, "bibliography": 1,
               "bibliographystyle": 1, "title": 1, "author": 1, "newcommand": 2, "usetikzlibrary": 1, "name": 0, "addr": 0, "caption": 0, "textcolor": 2}
RUNOK_CMDS = {"ref", "eqref", "cite", "citep", "citet", "S", "texttt", "textit", "emph", "textbf", "ldots", "dots"}
TOK = re.compile(r"(?P<math>\$[^$]*\$)|(?P<num>[0-9]+(?:\{,\}[0-9]+)+)|(?P<cmd>\\[a-zA-Z]+\*?)|(?P<esc>\\[^a-zA-Z])|(?P<lb>\{)|(?P<rb>\})|(?P<amp>&)"
                 r"|(?P<com>%[^\n]*)|(?P<ws>\s+)|(?P<word>[^\s{}$&%\\]+)")

def tokenize(s):
    """Returns list of (text, kind). kinds: ws, word, math, runcmd (run-ok atom), bound (boundary atom), lb, rb, raw (protected region)."""
    out = []; i = 0; n = len(s)
    body = s.index("\\begin{document}")
    out.append((s[:body], "raw")); i = body
    while i < n:
        for env in ("verbatim", "tikzpicture"):
            tag = "\\begin{" + env + "}"
            if s.startswith(tag, i):
                j = s.index("\\end{" + env + "}", i) + len("\\end{" + env + "}"); out.append((s[i:j], "raw")); i = j; break
        else:
            m = TOK.match(s, i); k = m.lastgroup; t = m.group(0)
            if k == "cmd":
                name = t[1:].rstrip("*"); j = m.end(); nargs = ATOMIC_ARGS.get(name)
                if nargs is not None:
                    while j < n and s[j] == "[":  # optional args
                        j = s.index("]", j) + 1
                    for _ in range(nargs if name != "begin" else 99):
                        if name == "begin":
                            while j < n and s[j] == "[": j = s.index("]", j) + 1
                            if not (j < n and s[j] == "{"): break
                        while j < n and s[j] in " \t": j += 1
                        if j < n and s[j] == "{":
                            d = 0; st = j
                            while True:
                                if s[j] == "\\": j += 2; continue
                                if s[j] == "{": d += 1
                                elif s[j] == "}":
                                    d -= 1
                                    if d == 0: j += 1; break
                                j += 1
                    t = s[i:j]
                out.append((t, "runcmd" if name in RUNOK_CMDS else "bound")); i = j; continue
            kind = {"math": "word", "num": "word", "word": "word", "ws": "ws", "lb": "lb", "rb": "rb", "amp": "bound", "com": "bound"}.get(k)
            if k == "esc": kind = "bound" if t in ("\\\\",) else "word"
            out.append((t, kind)); i = m.end()
    return out

texts = [open(f"{D}/{f}").read() for f, _ in STEPS]
toks = [tokenize(t) for t in texts]
for t, tk in zip(texts, toks): assert "".join(x for x, _ in tk) == t  # lossless tokenization
labels = [None] * len(toks[0]); labels = ["O"] * len(toks[0])
for (f, lab), prev, cur in zip(STEPS[1:], toks[:-1], toks[1:]):
    a = [x for x, _ in prev]; b = [x for x, _ in cur]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False); new = [lab] * len(b)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(j2 - j1): new[j1 + k] = labels[i1 + k]
    labels = new
final = toks[-1]; assert len(labels) == len(final)
# ---- build output
out = []; i = 0; N = len(final); n_runs = {"A": 0, "B": 0, "C": 0}
def is_runatom(k): return k in ("word", "runcmd")
eq_open = None
while i < N:
    t, k = final[i]
    if k == "bound" and re.match(r"\\begin\{(equation|align)\*?\}", t):
        # display math: collect to \end, colour whole env if any changed atom
        j = i + 1
        while not re.match(r"\\end\{(equation|align)\*?\}", final[j][0]): j += 1
        labs = [labels[x] for x in range(i, j + 1) if final[x][1] not in ("ws",) and labels[x] in COLOR]
        out.append(t)
        if labs: lab = max(labs, key="ABC".index); out.append("\\color{" + COLOR[lab] + "}"); n_runs[lab] += 1
        out.extend(x for x, _ in final[i + 1:j + 1]); i = j + 1; continue
    if is_runatom(k) and labels[i] in COLOR:
        lab = labels[i]; j = i; last = i
        while j + 1 < N:
            t2, k2 = final[j + 1]
            if k2 == "ws" and "\n\n" not in t2: j += 1; continue
            if is_runatom(k2) and labels[j + 1] == lab: j += 1; last = j; continue
            break
        run = [x for x in range(i, last + 1) if final[x][1] != "ws"]
        txt = "".join(x for x, _ in final[i:last + 1])
        sec = re.search(r"\\(section|subsection|subsubsection|paragraph)\b", "".join(x for x, _ in final[max(0, i - 3):i]))
        small = False  # every change since the original submission is coloured
        if small:
            out.append(txt)
        else:
            out.append(("\\R" + lab + "{" + txt + "}") if MACRO else ("{\\color{" + COLOR[lab] + "}" + txt + "}")); n_runs[lab] += 1
        i = last + 1; continue
    out.append(t); i += 1
res = "".join(out)
if MACRO:
    res = res.replace("\\begin{document}", "\\input{revcolors}\n\\begin{document}", 1).replace("\\end{abstract}\n", "\\end{abstract}\n\\revisionnote\n", 1)
    open(OUT, "w").write(res); print("coloured runs:", n_runs); sys.exit(0)
# colours and legend
res = res.replace("\\begin{document}", "\\definecolor{revA}{RGB}{0,90,200}\n\\definecolor{revB}{RGB}{204,85,0}\n\\definecolor{revC}{RGB}{140,0,160}\n\\begin{document}", 1)
leg = ("\n\\noindent{\\small\\textbf{Revision note.} Text added or changed since the original submission is coloured by the revision round in which it changed: "
       "{\\color{revA}blue, first round (Reviewer W18h)}; {\\color{revB}orange, second round (Reviewer ZNAr)}; {\\color{revC}purple, third round (Reviewer xLgA)}.}\n")
res = res.replace("\\end{abstract}\n", "\\end{abstract}\n" + leg, 1)
open(OUT, "w").write(res)
print("coloured runs:", n_runs)
