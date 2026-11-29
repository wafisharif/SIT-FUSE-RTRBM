"""Batch 22: development table and the pre-registered selection rule (PREREGISTRATION_22, development step 4).
usage: python3 cm_ph22_select.py [--freeze]   (without --freeze only prints the table)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/ph22"
GROUPS = ["LG", "RA", "RD", "SA", "SD", "TR", "ALL"]


def load(inp):
    return [json.load(open(f"{OUT}/dev_{inp}_s{s}.json")) for s in range(1, 11)]


def table(runs):
    """candidate -> group -> mean over the 40 (split, held-out subject) cells; plus per-cell ALL values."""
    out = {}
    for cfg in runs[0]["est"]:
        cells = {g: [] for g in GROUPS}
        for r in runs:
            for s in r["held"]:
                for g in GROUPS:
                    cells[g].append(r["est"][cfg][s]["R"][g][0])
        out[cfg] = {g: float(np.mean(v)) for g, v in cells.items()}
        out[cfg]["cells_ALL"] = cells["ALL"]
    return out


def simplicity(cfg):
    f, pl, t = cfg.split("|")
    trk = 0 if t == "none" else 1
    wn = 0 if t == "none" else float(t[3:].rstrip("w"))
    return (trk, 0 if pl == "pca2" else 1, wn, 1 if t.endswith("w") else 0)


def main(freeze):
    tabs = {inp: table(load(inp)) for inp in ("P14", "R3")}
    ao = {inp: tabs[inp]["AO"] for inp in tabs}
    assert all(abs(ao["P14"][g] - ao["R3"][g]) < 1e-9 for g in GROUPS), "AO comparator differs between inputs"
    AO = ao["P14"]
    lines = ["# Development table (AB06-AB14, 10 splits x 4 held-out subjects; right-leg mean circular error, %)", "",
             f"AO (hip, frozen gains, recalibrated per split): " + "  ".join(f"{g} {AO[g]:.2f}" for g in GROUPS), ""]
    cands = []
    for inp, tb in tabs.items():
        lines.append(f"## input {inp}")
        lines.append("| candidate | " + " | ".join(GROUPS) + " | passes SD & TR filter |")
        lines.append("|---|" + "---|" * (len(GROUPS) + 1))
        for cfg, v in sorted(tb.items(), key=lambda kv: kv[1]["ALL"]):
            if cfg == "AO":
                continue
            ok = v["SD"] < AO["SD"] and v["TR"] < AO["TR"]
            lines.append(f"| {cfg} | " + " | ".join(f"{v[g]:.2f}" for g in GROUPS) + f" | {'yes' if ok else 'no'} |")
            if cfg.startswith("RT|") and ok:
                cands.append((v["ALL"], inp, cfg))
        lines.append("")
    cands.sort()
    if not cands:
        lines.append("No RT candidate passes the filter: development stops (pre-registered rule).")
        sel = None
    else:
        best = cands[0][0]
        near = [c for c in cands if c[0] - best <= 0.05]
        near.sort(key=lambda c: simplicity(c[2]))
        sel = near[0]
        lines.append(f"RT candidates passing the filter: {len(cands)}. Lowest overall: {cands[0][2]} on {cands[0][1]} ({best:.3f}).")
        lines.append(f"Within 0.05 of the best: {[(c[1], c[2], round(c[0], 3)) for c in near]}")
        if len({c[1] for c in near}) > 1:
            lines.append("NOTE: candidates on both inputs are within the tie margin; the pre-registration has no input tie-break.")
        lines.append(f"SELECTED: {sel[2]} on {sel[1]} (dev overall {sel[0]:.3f}); matched LIN control: "
                     f"{'LIN|' + '|'.join(sel[2].split('|')[1:])}")
    txt = "\n".join(lines)
    print(txt)
    open(f"{OUT}/dev_table.md", "w").write(txt + "\n")
    if freeze and sel is not None:
        f = f"{OUT}/frozen.json"
        assert not os.path.exists(f), "frozen.json exists"
        import time
        lin = "LIN|" + "|".join(sel[2].split("|")[1:])
        rt0 = "RT0|" + "|".join(sel[2].split("|")[1:])
        json.dump({"input": sel[1], "X": sel[2], "LIN": lin, "X_w0_reported": rt0, "dev_overall": sel[0],
                   "dev_X": tabs[sel[1]][sel[2]], "dev_LIN": tabs[sel[1]][lin], "dev_AO": AO,
                   "written": time.strftime("%Y-%m-%d %H:%M:%S")}, open(f, "w"), indent=1)
        print("frozen ->", f)


if __name__ == "__main__":
    main("--freeze" in sys.argv)
