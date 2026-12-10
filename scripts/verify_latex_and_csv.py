"""Validate LaTeX structure, tabular column counts, bidirectional references, width/page budget, and CSV match."""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TEX_PATH = REPO / "main.tex"

STALE_LABELS = (
    "tab:online",
    "tab:per_budget",
    "tab:order",
    "tab:static_sweep",
    "tab:ablation",
    "tab:backbone_profile",
    "tab:main_results",
)


def strip_comments(tex: str) -> str:
    out = []
    for line in tex.splitlines():
        m = re.search(r"(?<!\\)%", line)
        out.append(line[: m.start()] if m else line)
    return "\n".join(out)


def check_braces(clean: str) -> list[str]:
    errs = []
    depth = 0
    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]
        if ch == "\\" and i + 1 < n and clean[i + 1] in "{}":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errs.append(f"Unmatched '}}' at char {i}")
                depth = 0
        i += 1
    if depth != 0:
        errs.append(f"Unclosed '{{': final brace depth={depth}")
    return errs


def check_environments(clean: str) -> list[str]:
    errs = []
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", clean):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack:
                errs.append(f"Unmatched \\end{{{env}}}")
            elif stack[-1] != env:
                errs.append(f"Mismatched environment: expected \\end{{{stack[-1]}}}, got \\end{{{env}}}")
                stack.pop()
            else:
                stack.pop()
    if stack:
        errs.append(f"Unclosed environments: {stack}")
    return errs


def check_refs(clean: str) -> list[str]:
    errs = []
    labels = set(re.findall(r"\\label\{([^}]+)\}", clean))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean))
    plain_refs = set(re.findall(r"\\ref\{([^}]+)\}", clean))

    missing = sorted(refs - labels)
    errs.extend(f"Missing \\label for \\ref{{{r}}}" for r in missing)

    for lbl in sorted(labels):
        if lbl.startswith(("tab:", "fig:")) and lbl not in plain_refs:
            errs.append(f"Unreferenced float label \\label{{{lbl}}} (conference requires every table/figure referenced)")

    for stale in STALE_LABELS:
        if stale in clean:
            errs.append(f"Stale label reference found: {stale}")

    return errs


def count_spec_cols(spec: str) -> int:
    s = re.sub(r"@\{[^}]*\}", "", spec)
    return sum(1 for ch in s if ch in "lcrpXRD")


def visible_row_chars(row: str) -> int:
    s = row
    s = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\multirow\{\d+\}\{[^}]*\}\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s)
    s = s.replace("$", "").replace("{", "").replace("}", "").replace("&", " | ")
    s = re.sub(r"\s+", " ", s).strip()
    return len(s)


def iter_tabulars(clean: str):
    pos = 0
    marker = r"\begin{tabular}"
    while True:
        start = clean.find(marker, pos)
        if start == -1:
            break
        i = start + len(marker)
        while i < len(clean) and clean[i].isspace():
            i += 1
        if i >= len(clean) or clean[i] != "{":
            pos = i
            continue
        depth = 0
        spec_start = i + 1
        while i < len(clean):
            if clean[i] == "{":
                depth += 1
            elif clean[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        spec = clean[spec_start:i]
        end_pos = clean.find(r"\end{tabular}", i + 1)
        if end_pos == -1:
            break
        body = clean[i + 1 : end_pos]
        yield spec, body
        pos = end_pos + len(r"\end{tabular}")


def check_tabulars(clean: str) -> tuple[list[str], list[str]]:
    errs = []
    diags = []
    total_data_rows = 0
    for idx, (spec, body) in enumerate(iter_tabulars(clean)):
        ncols = count_spec_cols(spec)
        rows = re.split(r"\\\\(?:\[[^\]]*\])?", body)
        table_rows = 0
        max_vis = 0
        for r_i, row in enumerate(rows):
            r = row.strip()
            for cmd in (r"\toprule", r"\midrule", r"\bottomrule"):
                r = r.replace(cmd, "").strip()
            r = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}", "", r).strip()
            if not r:
                continue
            table_rows += 1
            vis = visible_row_chars(r)
            if vis > max_vis:
                max_vis = vis
            if vis > 95:
                errs.append(f"Tabular #{idx+1} row {r_i+1}: visible width {vis} > 95 chars (risks LLNCS 12.2cm overflow): {r[:70]}")

            amp = 0
            depth = 0
            i = 0
            while i < len(r):
                c = r[i]
                if c == "\\" and i + 1 < len(r) and r[i + 1] in "{}&":
                    i += 2
                    continue
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                elif c == "&" and depth == 0:
                    amp += 1
                i += 1
            mc_extra = sum(int(k) - 1 for k in re.findall(r"\\multicolumn\{(\d+)\}", r))
            eff_cols = amp + 1 + mc_extra
            if eff_cols != ncols:
                errs.append(f"Tabular #{idx+1} row {r_i+1}: expected {ncols} cols, got {eff_cols} ({r[:60]}...)")
        total_data_rows += table_rows
        diags.append(f"T{idx+1}:{ncols}c/{table_rows}r/max{max_vis}ch")
    diags.append(f"total_rows={total_data_rows}")
    return errs, diags


def prose_word_count(clean: str) -> int:
    m = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", clean, flags=re.S)
    body = m.group(1) if m else clean
    no_tabs = re.sub(r"\\begin\{(?:table|figure|equation|align)\*?\}[\s\S]*?\\end\{(?:table|figure|equation|align)\*?\}", " ", body)
    no_cmds = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", no_tabs)
    return len(re.findall(r"[A-Za-z0-9]+", no_cmds))


def check_tables_match_csv(tex: str) -> list[str]:
    sys.path.insert(0, str(REPO / "scripts"))
    import make_revision_tables as mrt

    errs = []
    for name, fn in [
        ("Table 2 (Accuracy Summary)", mrt.make_table2_acc),
        ("Table 3 (Cost & Latency Summary)", mrt.make_table3_cost),
        ("Table 4 (Pacing Summary)", mrt.make_table4_pacing),
    ]:
        try:
            body = fn()
        except FileNotFoundError as e:
            errs.append(f"{name}: missing CSV ({e})")
            continue
        for line in body.splitlines():
            s = line.strip()
            if not s or s == r"\midrule":
                continue
            if s not in tex:
                errs.append(f"{name} line missing verbatim in main.tex: {s[:80]}")
    return errs


def main() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    clean = strip_comments(tex)
    errs = []
    errs.extend(check_braces(clean))
    errs.extend(check_environments(clean))
    errs.extend(check_refs(clean))
    tab_errs, tab_diags = check_tabulars(clean)
    errs.extend(tab_errs)

    wc = prose_word_count(clean)
    total_words = len(re.findall(r"[A-Za-z0-9]+", clean))
    num_tables = len(re.findall(r"\\begin\{table\}", clean))
    num_figs = len(re.findall(r"\\begin\{figure\}", clean))
    total_rows = int(tab_diags[-1].split("=")[1])
    est_pages = wc / 500.0 + total_rows * 0.032 + num_tables * 0.12 + num_figs * 0.45 + 1.1

    print(
        f"[verify] tables={num_tables} | figs={num_figs} | prose_words={wc} | "
        f"total_alnum_tokens={total_words} | lines={len(tex.splitlines())} | est_llncs_pages~{est_pages:.1f}"
    )
    print(f"[verify] table_diags: {' | '.join(tab_diags)}")

    if "--check-csv" in sys.argv:
        errs.extend(check_tables_match_csv(tex))
    if errs:
        for e in errs:
            print("ERROR:", e)
        sys.exit(1)
    print("[verify] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
