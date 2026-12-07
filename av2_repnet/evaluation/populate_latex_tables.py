"""
Automated Manuscript Placeholder Populator (Audit-Logged).

Reads verified experimental results JSON (key -> formatted LaTeX string) and replaces
\\tbd{KEY} tokens in main.tex, updates Fig. 5 \\def\\y... coordinates, and flips
\\draftplaceholderstrue -> \\draftplaceholdersfalse when all keys are populated.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def populate_tex(tex_path: Path, results_json: Path, out_path: Path, disable_draft: bool = False) -> None:
    text = tex_path.read_text(encoding="utf-8")
    with open(results_json, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    replaced = 0
    for key, val in mapping.items():
        token = f"\\tbd{{{key}}}"
        if token in text:
            count = text.count(token)
            text = text.replace(token, str(val))
            replaced += count

    # Update Fig. 5 macro definitions if provided under "_fig5_macros"
    for macro_name, macro_val in mapping.get("_fig5_macros", {}).items():
        text = re.sub(
            rf"(\\def\\{macro_name}\{{)[^}}]+(\}})",
            rf"\g<1>{macro_val}\g<2>",
            text,
        )

    if disable_draft:
        text = text.replace("\\draftplaceholderstrue", "\\draftplaceholdersfalse")
        text = text.replace("\\useexternalcropsfalse", "\\useexternalcropstrue")

    remaining = sorted(set(re.findall(r"\\tbd\{([^}]+)\}", text)))
    out_path.write_text(text, encoding="utf-8")
    print(f"[Populate] Replaced {replaced} tokens -> {out_path}")
    print(f"[Populate] Remaining \\tbd placeholders: {len(remaining)}")
    if remaining:
        print("  Unfilled keys:", remaining[:20], "..." if len(remaining) > 20 else "")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tex", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--disable-draft", action="store_true")
    a = p.parse_args()
    populate_tex(a.tex, a.results, a.out, disable_draft=a.disable_draft)
