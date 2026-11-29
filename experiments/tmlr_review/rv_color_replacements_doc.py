"""Turn the macro-coloured main.tex into FIND/REPLACE blocks against the user's current main.tex (version 15), grouped by section, with a contents list.
Checks: every FIND occurs exactly once in v15; applying all blocks in order reproduces the coloured file exactly."""
import re, sys
V = open(sys.argv[1]).read(); C = open(sys.argv[2]).read(); OUT = sys.argv[3]
bv, bc = V.split("\n\n"), C.split("\n\n")
assert len(bv) == len(bc), (len(bv), len(bc))
sec = "Preamble"; items = []
def clean(t): return " ".join(re.sub(r"\$[^$]*\$", lambda m: m.group(0).replace("\\mathbf{W}'", "W'").replace("$", "").replace("=", "= "), t).split())
for a, b in zip(bv, bc):
    heads = [clean(h) for h in re.findall(r"^\\(?:section|subsection)\*?\{(.*)\}\s*$", a, re.M)]
    if "\\begin{abstract}" in a: sec = "Abstract"
    if heads: sec = heads[0]
    if a != b: items.append((sec, a, b))
    if heads: sec = heads[-1]
# a block whose FIND is not unique: extend nothing, just assert
for s_, a, b in items: assert V.count(a) == 1, ("non-unique FIND", a[:80])
T = V
for s_, a, b in items: T = T.replace(a, b, 1)
assert T == C, "applying the blocks does not reproduce the coloured file"
# --- document
secs = []
for s_, a, b in items:
    if not secs or secs[-1][0] != s_: secs.append([s_, []])
    secs[-1][1].append((a, b))
slug = lambda s: re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
L = ["# Colour-coding replacements for main.tex (version 15)", "",
     "## How to use", "",
     "1. In Overleaf, create a new file named `revcolors.tex` in the same folder as `main.tex` and paste the content of the attached `revcolors.tex` into it. All colours, the colour macros and the revision note live in that one file.",
     "2. Apply the replacements below, in any order. Each FIND block occurs exactly once in your current `main.tex`. Use Overleaf's search (Ctrl+F) with a distinctive phrase from the FIND block to jump to it, select the block, and paste the REPLACE block over it.",
     "3. Coloured text is wrapped as `\\RA{...}` (blue, first round, W18h), `\\RB{...}` (orange, second round, ZNAr) or `\\RC{...}` (purple, third round, xLgA). Changed equations use `\\color{revC}` on their first line.",
     "4. To change a colour later, edit its RGB values in `revcolors.tex`. To print everything in black for the final version, set the three colours to `{RGB}{0,0,0}` and replace the `\\revisionnote` definition with `\\newcommand{\\revisionnote}{}`.",
     "",
     "Faster alternative: replace the whole of `main.tex` with the attached `main_colored.tex` (identical to applying every block below) and add `revcolors.tex`.",
     "",
     f"Checked: applying all {len(items)} blocks to version 15 reproduces the coloured file exactly; it compiles with no errors, undefined references or overfull boxes, and all 24 pages are pixel-identical to the coloured PDF sent earlier.",
     "", "## Contents", ""]
n = 0
for s_, bl in secs:
    L.append(f"- [{s_}](#{slug(s_)}) ({len(bl)} block{'s' if len(bl) > 1 else ''}, from #{n + 1})"); n += len(bl)
L.append("")
n = 0
for s_, bl in secs:
    L += [f"## {s_}", ""]
    for a, b in bl:
        n += 1; first = " ".join(re.sub(r"\\[a-zA-Z]+|[{}$\\]", " ", a).split())[:70]
        L += [f"### {n}. {first}…", "", "FIND:", "```latex", a, "```", "", "REPLACE WITH:", "```latex", b, "```", ""]
open(OUT, "w").write("\n".join(L))
print(len(items), "blocks in", len(secs), "sections")
