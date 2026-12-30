#!/usr/bin/env python3
"""
docs/manuscript/build_pdf.py — Compile docs/manuscript/confluence_manuscript.md into a
publication-grade bioRxiv/Nature-style PDF (docs/manuscript/confluence_manuscript.pdf)
using Typst (`typst` on $PATH or `pixi exec typst`).
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANUSCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MD = MANUSCRIPT_DIR / "confluence_manuscript.md"
DEFAULT_PDF = MANUSCRIPT_DIR / "confluence_manuscript.pdf"

# Usable text width on US Letter (8.5in) with 0.85in left/right margins
TEXT_WIDTH_IN = 8.5 - 2.0 * 0.85


def _png_dimensions(path: Path) -> tuple[int, int]:
    """Read (width, height) from a PNG header using stdlib only."""
    with path.open("rb") as fh:
        header = fh.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        return (1600, 1000)
    w, h = struct.unpack(">II", header[16:24])
    return int(w), int(h)


def _escape_typst_text(s: str) -> str:
    """Escape characters that carry syntax meaning in Typst markup mode."""
    # Unescape common Markdown backslash-escaped punctuation before Typst escaping
    s = re.sub(r"\\([*_`\[\]()#+\-.!])", r"\1", s)
    s = s.replace("\\", "\\\\")
    for ch in ("#", "$", "*", "_", "@", "<", ">", "~", "`", "[", "]", ";"):
        s = s.replace(ch, "\\" + ch)
    return s


def _latex_to_typst_math(tex: str, *, display: bool = False) -> str:
    """Convert LaTeX math expressions used in the Confluence manuscript to native Typst math."""
    s = tex.strip()

    # Clean two-line alignment for the main NMF-Flow objective display equation
    if display and r"\mathcal{J}(P, W)" in s:
        return (
            'cal(J)(P, W) &= sum_(s=1)^N sum_(r=1)^R omega_r '
            'lr([ "NLL"_"NB" lr((y_(r,s); med max lr(((A_P W)_(r,s), med mu_("floor",s))), med alpha_s)) '
            '- "NLL"_"sat" lr((y_(r,s))) ]) \\\n'
            '  &quad + sum_(p in P) lr(( "pen"_"end" (p) + 0.35 thin "MDL"_"struct" (p) '
            '+ sqrt(n_"active" (p)) dot.c 0.15 ln M_"eff" ))'
        )

    # Remove thousands separator braces like 80{,}807 -> 80,807
    s = s.replace("{,}", ",")

    def _conv_text(m: re.Match[str]) -> str:
        inner = m.group(1).replace(r"\_", "_").replace(r"\%", "%")
        inner = inner.replace('"', '\\"')
        return f'"{inner}"'

    s = re.sub(r"\\text\{([^{}]*)\}", _conv_text, s)
    s = re.sub(r"\\mathcal\{([A-Za-z]+)\}", r"cal(\1)", s)
    s = re.sub(r"\\mathbb\{([A-Za-z]+)\}", r"bb(\1)", s)
    s = re.sub(r"\\hat\{\\([A-Za-z]+)\}", r"hat(\1)", s)
    s = re.sub(r"\\hat\{([A-Za-z])\}", r"hat(\1)", s)
    s = re.sub(r"\\bar\{([A-Za-z])\}", r"macron(\1)", s)

    replacements = [
        (r"\Big[", "["),
        (r"\Big]", "]"),
        (r"\Big(", "("),
        (r"\Big)", ")"),
        (r"\big(", "("),
        (r"\big)", ")"),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\;", " med "),
        (r"\,", " thin "),
        (r"\%", "%"),
        (r"\lambda", "lambda "),
        (r"\delta", "delta "),
        (r"\sigma", "sigma "),
        (r"\approx", "approx "),
        (r"\cap", "sect "),
        (r"\cup", "union "),
        (r"\exp", "exp"),
        (r"\tanh", "tanh"),
        (r"\cos", "cos"),
        (r"\|", "||"),
        (r"\Delta", "Delta "),
        (r"\nabla", "nabla "),
        (r"\alpha", "alpha "),
        (r"\beta", "beta "),
        (r"\gamma", "gamma "),
        (r"\epsilon", "epsilon "),
        (r"\mu", "mu "),
        (r"\omega", "omega "),
        (r"\rho", "rho "),
        (r"\tau", "tau "),
        (r"\le", "<="),
        (r"\ge", ">="),
        (r"\times", " times "),
        (r"\pm", " plus.minus "),
        (r"\to", " -> "),
        (r"\in", " in "),
        (r"\dots", " dots.h "),
        (r"\cdot", " dot.c "),
        (r"\sum", "sum "),
        (r"\max", "max"),
        (r"\min", "min"),
        (r"\leftarrow", "<- "),
        (r"\log", "log"),
        (r"\ln", "ln"),
    ]
    for old, new in sorted(replacements, key=lambda kv: len(kv[0]), reverse=True):
        s = s.replace(old, new)

    def _brace_group(src: str, prefix: str) -> str:
        out: list[str] = []
        i = 0
        n = len(src)
        while i < n:
            if src[i : i + 2] == prefix + "{":
                depth = 1
                j = i + 2
                while j < n and depth > 0:
                    if src[j] == "{":
                        depth += 1
                    elif src[j] == "}":
                        depth -= 1
                    j += 1
                inner = src[i + 2 : j - 1]
                out.append(f"{prefix}({inner})")
                i = j
            else:
                out.append(src[i])
                i += 1
        return "".join(out)

    s = _brace_group(s, "_")
    s = _brace_group(s, "^")

    # Preserve inline `/` as compact slashed division rather than tall stacked fractions
    if not display:
        s = s.replace("/", r"\/")

    while r"\frac{" in s:
        idx = s.index(r"\frac{")
        # Parse numerator {...}
        depth = 1
        j = idx + 6
        while j < len(s) and depth > 0:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
            j += 1
        num = s[idx + 6 : j - 1]
        # Parse denominator {...}
        while j < len(s) and s[j].isspace():
            j += 1
        if j >= len(s) or s[j] != "{":
            raise ValueError(f"Malformed \\frac denominator in {tex!r}")
        depth = 1
        k = j + 1
        while k < len(s) and depth > 0:
            if s[k] == "{":
                depth += 1
            elif s[k] == "}":
                depth -= 1
            k += 1
        den = s[j + 1 : k - 1]
        s = s[:idx] + f"({num}) / ({den})" + s[k:]

    while r"\sqrt{" in s:
        idx = s.index(r"\sqrt{")
        depth = 1
        j = idx + 6
        while j < len(s) and depth > 0:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
            j += 1
        s = s[:idx] + f"sqrt({s[idx + 6 : j - 1]})" + s[j:]

    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r'(\d)(")', r'\1 \2', s)
    # Only wrap single-pipe |...| as abs(...), preserving norm ||...||
    s = re.sub(r"(?<!\|)\|(?!\|)([^|]+)(?<!\|)\|(?!\|)", r"abs(\1)", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\(\s+", "(", s)

    # Prevent Typst from attaching `(...)` arguments inside subscripts/superscripts like `NLL_("NB")(Y)` -> `NLL_("NB") (Y)`
    s = re.sub(r'([_^]\([^)]*\))\(', r'\1 (', s)

    # Check for any unconverted LaTeX command macros (ignoring Typst escaped inline slash `\/`)
    if re.search(r"\\[A-Za-z]+", s):
        raise ValueError(f"Unconverted LaTeX macro left in math: {s!r} (from {tex!r})")
    return s


_INLINE_TOKEN_RE = re.compile(
    r"`([^`]+)`"
    r"|(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)"
    r"|\[([^\]]+)\]\(([^)]+)\)"
    r"|\*\*((?:[^*]|\*(?!\*))+?)\*\*"
    r"|(?<!\\)\*([^*\n]+?)(?<!\\)\*"
    r"|(https?://[^\s,);]+)"
)


def _inline_md_to_typst(text: str, *, strip_pdf_tag: bool = False) -> str:
    """Convert inline Markdown (bold, italic, code, math, links, URLs) to Typst markup."""
    if strip_pdf_tag:
        text = re.sub(r"\s*\(\[PDF\]\([^)]+\)\)", "", text)

    out: list[str] = []
    pos = 0
    for m in _INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            out.append(_escape_typst_text(text[pos : m.start()]))

        if m.group(1) is not None:  # `code`
            code = m.group(1).replace("\\", "\\\\").replace('"', '\\"')
            out.append(f'#codepill("{code}")')
        elif m.group(2) is not None:  # $math$
            tmath = _latex_to_typst_math(m.group(2), display=False)
            out.append(f"${tmath}$")
        elif m.group(3) is not None:  # [label](url)
            label = _inline_md_to_typst(m.group(3))
            url = m.group(4).replace('"', '\\"')
            if url.startswith(("http://", "https://")):
                out.append(f'#link("{url}")[{label}]')
            else:
                out.append(label)
        elif m.group(5) is not None:  # **bold**
            inner = _inline_md_to_typst(m.group(5))
            out.append(f"#strong[{inner}]")
        elif m.group(6) is not None:  # *italic*
            inner = _inline_md_to_typst(m.group(6))
            out.append(f"#emph[{inner}]")
        elif m.group(7) is not None:  # bare URL
            url = m.group(7)
            trailing = ""
            while url and url[-1] in ".,;:":
                trailing = url[-1] + trailing
                url = url[:-1]
            u_esc = url.replace('"', '\\"')
            out.append(f'#link("{u_esc}")[{_escape_typst_text(url)}]{_escape_typst_text(trailing)}')

        pos = m.end()

    if pos < len(text):
        out.append(_escape_typst_text(text[pos:]))
    return "".join(out)


def _resolve_repo_rel_image(img_rel: str) -> tuple[str, Path]:
    """Resolve Markdown image path (relative to docs/manuscript/) into (Typst root-rel, abs Path)."""
    abs_p = (MANUSCRIPT_DIR / img_rel).resolve()
    if not abs_p.is_file():
        raise FileNotFoundError(f"Manuscript figure not found: {img_rel} -> {abs_p}")
    rel = abs_p.relative_to(REPO_ROOT).as_posix()
    return "/" + rel, abs_p


def _parse_md_table(table_lines: list[str]) -> tuple[list[str], list[str], list[list[str]]]:
    def split_row(line: str) -> list[str]:
        s = line.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        return [c.strip() for c in s.split("|")]

    headers = split_row(table_lines[0])
    align_cells = split_row(table_lines[1])
    aligns: list[str] = []
    for a in align_cells:
        if a.startswith(":") and a.endswith(":"):
            aligns.append("center")
        elif a.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    rows = [split_row(ln) for ln in table_lines[2:]]
    return headers, aligns, rows


def _render_typst_table(
    headers: list[str],
    aligns: list[str],
    rows: list[list[str]],
    caption_md: str,
) -> str:
    ncols = len(headers)
    if "**Table 1" in caption_md or ncols == 13:
        font_sz = "6.1pt"
        col_widths = "(1.04fr, 1.72fr, 0.72fr, 0.84fr, 0.90fr, 0.90fr, 0.82fr, 0.90fr, 0.80fr, 0.80fr, 0.82fr, 0.82fr, 1.32fr)"
        inset = "(x: 2.3pt, y: 3.4pt)"
    elif "**Table 2" in caption_md or ncols == 8:
        font_sz = "6.9pt"
        col_widths = "(1.06fr, 0.86fr, 1.24fr, 1.14fr, 1.05fr, 0.66fr, 1.34fr, 1.08fr)"
        inset = "(x: 3.0pt, y: 3.6pt)"
    elif "**Table 3" in caption_md:
        font_sz = "6.3pt"
        col_widths = "(1.00fr, 1.66fr, 0.68fr, 1.00fr, 0.68fr, 0.62fr, 1.04fr, 1.40fr, 1.04fr, 0.96fr)"
        inset = "(x: 2.4pt, y: 3.4pt)"
    elif "**Table 4" in caption_md:
        font_sz = "6.4pt"
        col_widths = "(1.66fr, 0.78fr, 0.98fr, 1.02fr, 0.94fr, 0.86fr, 0.82fr, 1.36fr)"
        inset = "(x: 2.5pt, y: 3.4pt)"
    elif "**Table 5" in caption_md or ncols == 9:
        font_sz = "6.3pt"
        col_widths = "(1.46fr, 1.10fr, 0.68fr, 1.14fr, 1.00fr, 1.04fr, 1.24fr, 1.14fr, 0.88fr)"
        inset = "(x: 2.4pt, y: 3.4pt)"
    elif "**Table 7" in caption_md:
        font_sz = "5.95pt"
        col_widths = "(1.54fr, 0.64fr, 1.44fr, 0.94fr, 0.96fr, 1.56fr, 0.68fr, 0.88fr, 0.96fr, 0.92fr)"
        inset = "(x: 2.0pt, y: 3.3pt)"
    elif "**Table 6" in caption_md or ncols == 10:
        font_sz = "6.3pt"
        col_widths = "(1.32fr, 0.96fr, 1.16fr, 1.04fr, 0.88fr, 1.14fr, 0.88fr, 0.92fr, 0.94fr, 1.28fr)"
        inset = "(x: 2.4pt, y: 3.4pt)"
    else:
        font_sz = "6.9pt"
        col_widths = f"({', '.join(['1fr'] * ncols)})"
        inset = "(x: 3pt, y: 3.5pt)"

    align_expr = "(" + ", ".join(aligns) + ")"
    hdr_cells = ",\n      ".join(f"[{_inline_md_to_typst(h)}]" for h in headers)
    body_cells = ",\n      ".join(f"[{_inline_md_to_typst(cell)}]" for r in rows for cell in r)
    cap_typ = _inline_md_to_typst(caption_md)

    return f"""
#place(
  auto,
  float: true,
  clearance: 15pt,
)[
  #block(width: 100%)[
    #set align(left)
    #set text(font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"), size: {font_sz}, fill: rgb("#162330"))
    #set par(leading: 0.45em, spacing: 0.5em, first-line-indent: 0pt, justify: false)
    #table(
      columns: {col_widths},
      align: {align_expr},
      inset: {inset},
      stroke: none,
      fill: (x, y) => if y == 0 {{ rgb("#EAF2FA") }} else if calc.odd(y) {{ white }} else {{ rgb("#F7FAFD") }},
      table.hline(stroke: 1.1pt + rgb("#05294E")),
      table.header(
        {hdr_cells},
      ),
      table.hline(stroke: 0.75pt + rgb("#0D4F8B")),
        {body_cells},
      table.hline(stroke: 1.1pt + rgb("#05294E")),
    )
    #v(5pt)
    #block(width: 100%, inset: (x: 1pt))[
      #set align(left)
      #set text(font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"), size: 8.1pt, fill: rgb("#2B3B4B"))
      #set par(leading: 0.56em, spacing: 0.7em, first-line-indent: 0pt, justify: true)
      {cap_typ}
    ]
  ]
]
"""


def _render_typst_figure(img_rel: str, caption_md: str) -> str:
    root_path, abs_path = _resolve_repo_rel_image(img_rel)
    cap_typ = _inline_md_to_typst(caption_md, strip_pdf_tag=True)

    # Compute exact width from natural image aspect ratio so the frame tightly hugs every figure
    # with ZERO empty vertical padding while guaranteeing image + caption fit cleanly on one page.
    w_px, h_px = _png_dimensions(abs_path)
    aspect = w_px / max(1, h_px)

    if "fig_summary_cross_cohort" in img_rel:
        max_h_in = 6.25
        max_w_frac = 1.00
    elif any(k in img_rel for k in ("fig_lncrna_benchmark", "fig_denovo_novel_genes", "fig_long_read_isobath")):
        max_h_in = 5.95
        max_w_frac = 1.00
    elif any(k in img_rel for k in ("fig_trimodal_benchmark", "fig_track_c_mechanistic", "fig_depth_downsampling", "fig_library_benchmark", "fig_new_datasets")):
        max_h_in = 5.85
        max_w_frac = 1.00
    elif "fig2_auc_pr_curves" in img_rel:
        max_h_in = 4.25
        max_w_frac = 0.88
    elif "fig_illus" in img_rel:
        max_h_in = 5.30
        max_w_frac = 0.99
    else:
        max_h_in = 4.65
        max_w_frac = 0.97

    target_w_in = min(TEXT_WIDTH_IN * max_w_frac, max_h_in * aspect)
    width_pct = min(100.0, max(58.0, (target_w_in / TEXT_WIDTH_IN) * 100.0))

    return f"""
#place(
  auto,
  float: true,
  clearance: 15pt,
)[
  #block(width: 100%)[
    #align(center)[
      #box(
        inset: 3pt,
        radius: 3pt,
        stroke: 0.45pt + rgb("#DCE6F0"),
        fill: white,
      )[
        #image("{root_path}", width: {width_pct:.1f}%)
      ]
    ]
    #v(5pt)
    #block(width: 100%, inset: (x: 2pt))[
      #set align(left)
      #set text(font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"), size: 8.1pt, fill: rgb("#263646"))
      #set par(leading: 0.56em, spacing: 0.7em, first-line-indent: 0pt, justify: true)
      {cap_typ}
    ]
  ]
]
"""


def markdown_to_typst(md_text: str) -> str:
    lines = md_text.splitlines()
    title = ""
    author = ""
    correspondence = ""

    idx = 0
    while idx < len(lines):
        ln = lines[idx].strip()
        if ln.startswith("# "):
            title = ln[2:].strip()
        elif ln.startswith("**") and ln.endswith("**") and not author:
            author = ln.strip("*").replace(r"\*", "*").strip()
            if ln.endswith(r"\***"):
                author = author.rstrip("*") + "*"
        elif ln.startswith(r"\* Correspondence:") or ln.startswith("* Correspondence:"):
            correspondence = ln.lstrip("\\").lstrip("*").strip()
        elif ln == "---":
            idx += 1
            break
        idx += 1

    preamble = f"""#set document(
  title: "{title.replace('"', '\\"')}",
  author: "Carlos Guzman",
)

#set page(
  paper: "us-letter",
  margin: (top: 0.86in, bottom: 0.82in, left: 0.85in, right: 0.85in),
  header: context {{
    if counter(page).get().first() > 1 [
      #set text(size: 7.8pt, fill: rgb("#5A6E82"), font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"))
      #set par(first-line-indent: 0pt, justify: false)
      #grid(
        columns: (1fr, auto),
        align: (left, right),
        [#emph[Confluence: Unified, Parameter-Free Multi-Modal Transcriptome Assembly]],
        [Guzman · Preprint],
      )
      #v(-4pt)
      #line(length: 100%, stroke: 0.5pt + rgb("#D2DFEC"))
    ]
  }},
  footer: context {{
    set align(center)
    set text(size: 8.0pt, fill: rgb("#637689"), font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"))
    [Page #counter(page).display("1 of 1", both: true)]
  }},
)

#set text(
  font: ("Libertinus Serif", "Liberation Serif", "DejaVu Serif"),
  size: 10pt,
  fill: rgb("#18222C"),
  lang: "en",
)

#show math.equation: set text(font: ("New Computer Modern Math", "Libertinus Serif"))

#set par(
  justify: true,
  leading: 0.68em,
  spacing: 1.50em,
  first-line-indent: (amount: 1.5em, all: true),
)

#set list(indent: 1.1em, body-indent: 0.55em, spacing: 0.90em)
#set enum(indent: 1.1em, body-indent: 0.55em, spacing: 0.90em)
#show list: set par(first-line-indent: 0pt)
#show enum: set par(first-line-indent: 0pt)

#show link: set text(fill: rgb("#0D4F8B"))

#let codepill(body) = box(
  fill: rgb("#F2F5F8"),
  inset: (x: 1.8pt, y: 0.45pt),
  outset: (y: 0.8pt),
  radius: 1.8pt,
)[#text(font: ("Liberation Mono", "DejaVu Sans Mono"), size: 0.84em, fill: rgb("#103A60"), raw(body))]

#show heading.where(level: 1): it => {{
  block(sticky: true, above: 18pt, below: 11pt, width: 100%)[
    #set par(first-line-indent: 0pt, justify: false)
    #set text(font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"), size: 12.6pt, weight: "bold", fill: rgb("#05294E"))
    #it.body
    #v(-3.5pt)
    #line(length: 100%, stroke: 0.75pt + rgb("#C7D9EB"))
  ]
}}

#show heading.where(level: 2): it => {{
  block(sticky: true, above: 16pt, below: 11pt, width: 100%)[
    #set par(first-line-indent: 0pt, justify: false)
    #set text(font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"), size: 10.5pt, weight: "bold", fill: rgb("#0D4F8B"))
    #it.body
  ]
}}

// ---- Preprint Title Banner ----
#grid(
  columns: (42%, 34%, 24%),
  gutter: 0pt,
  rect(width: 100%, height: 2.8pt, fill: rgb("#05294E"), stroke: none),
  rect(width: 100%, height: 2.8pt, fill: rgb("#2078C8"), stroke: none),
  rect(width: 100%, height: 2.8pt, fill: rgb("#169873"), stroke: none),
)
#v(10pt)
#par(first-line-indent: 0pt, justify: false, spacing: 0.4em)[
  #text(font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"), size: 7.9pt, weight: "bold", tracking: 0.09em, fill: rgb("#169873"))[PREPRINT · COMPUTATIONAL TRANSCRIPTOMICS · CONFLUENCE v2.1]
]
#v(3pt)
#par(first-line-indent: 0pt, justify: false, leading: 0.50em, spacing: 0.6em)[
  #text(font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"), size: 15.2pt, weight: "bold", fill: rgb("#05294E"))[{_escape_typst_text(title)}]
]
#v(5pt)
#par(first-line-indent: 0pt, justify: false, leading: 0.62em, spacing: 0.4em)[
  #text(font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"), size: 10.2pt, weight: "bold", fill: rgb("#162330"))[{_escape_typst_text(author)}] #h(8pt) #text(font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"), size: 8.6pt, fill: rgb("#4A5D70"))[· {_inline_md_to_typst(correspondence)}] #linebreak()
  #text(font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"), size: 8.5pt, fill: rgb("#4A5D70"))[Source code & benchmarks: #link("https://github.com/allthingsgenome/confluence")[https://github.com/allthingsgenome/confluence]]
]
#v(10pt)
"""

    body_parts: list[str] = [preamble]
    in_summary = False
    summary_paras: list[str] = []
    in_references = False
    after_display_math = False

    def flush_summary() -> None:
        nonlocal in_summary, summary_paras
        if not in_summary:
            return
        joined = "\n\n".join(summary_paras)
        body_parts.append(
            f"""#block(
  width: 100%,
  fill: rgb("#F4F8FC"),
  stroke: (left: 2.8pt + rgb("#0D4F8B"), rest: 0.45pt + rgb("#D7E5F2")),
  radius: (right: 3pt),
  inset: (x: 13pt, y: 11pt),
)[
  #par(first-line-indent: 0pt, justify: false, spacing: 0.5em)[
    #text(font: ("Nimbus Sans", "Liberation Sans", "DejaVu Sans"), size: 10.2pt, weight: "bold", fill: rgb("#05294E"))[Summary]
  ]
  #v(2pt)
  #set text(font: ("Libertinus Serif", "Liberation Serif", "DejaVu Serif"), size: 9.4pt, fill: rgb("#1D2B38"))
  #set par(leading: 0.64em, spacing: 1.35em, first-line-indent: (amount: 1.5em, all: true), justify: true)
  {joined}
]
#v(6pt)
"""
        )
        in_summary = False
        summary_paras = []

    n = len(lines)
    while idx < n:
        ln = lines[idx]
        s = ln.strip()

        if not s:
            idx += 1
            continue

        if s == "---":
            if in_summary:
                flush_summary()
            idx += 1
            continue

        if s.startswith("## "):
            if in_summary:
                flush_summary()
            heading = s[3:].strip()
            if heading == "Summary":
                in_summary = True
                idx += 1
                continue
            in_references = heading == "References"
            body_parts.append(f"\n= {_inline_md_to_typst(heading)}\n")
            if in_references:
                body_parts.append(
                    "#set text(font: (\"Libertinus Serif\", \"Liberation Serif\", \"DejaVu Serif\"), size: 8.6pt)\n"
                    "#set par(leading: 0.55em, spacing: 0.84em, first-line-indent: 0pt, hanging-indent: 1.8em, justify: true)\n"
                )
            idx += 1
            continue

        if s.startswith("### "):
            if in_summary:
                flush_summary()
            heading = s[4:].strip()
            body_parts.append(f"\n== {_inline_md_to_typst(heading)}\n")
            idx += 1
            continue

        if s.startswith("$$"):
            math_lines = [s]
            if not (s.endswith("$$") and len(s) > 2):
                idx += 1
                while idx < n:
                    math_lines.append(lines[idx].strip())
                    if lines[idx].strip().endswith("$$"):
                        break
                    idx += 1
            raw_tex = "\n".join(math_lines).strip()
            raw_tex = raw_tex.removeprefix("$$").removesuffix("$$").strip()
            tmath = _latex_to_typst_math(raw_tex, display=True)
            body_parts.append(
                f"""
#v(4pt)
#block(
  width: 100%,
  fill: rgb("#F8FBFD"),
  stroke: 0.45pt + rgb("#DDE8F2"),
  radius: 2.5pt,
  inset: (x: 10pt, y: 9pt),
)[
  #set par(first-line-indent: 0pt, justify: false)
  #set text(size: 9.0pt)
  $ {tmath} $
]
#v(4pt)
"""
            )
            after_display_math = True
            idx += 1
            continue

        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if img_m:
            img_rel = img_m.group(2)
            idx += 1
            while idx < n and not lines[idx].strip():
                idx += 1
            cap_md = ""
            if idx < n and lines[idx].strip().startswith("**Figure "):
                cap_md = lines[idx].strip()
                idx += 1
            body_parts.append(_render_typst_figure(img_rel, cap_md))
            continue

        if s.startswith("|") and idx + 1 < n and lines[idx + 1].strip().startswith("|") and "---" in lines[idx + 1]:
            tbl_lines: list[str] = []
            while idx < n and lines[idx].strip().startswith("|"):
                tbl_lines.append(lines[idx].strip())
                idx += 1
            while idx < n and not lines[idx].strip():
                idx += 1
            cap_md = ""
            if idx < n and lines[idx].strip().startswith("**Table "):
                cap_md = lines[idx].strip()
                idx += 1
            headers, aligns, rows = _parse_md_table(tbl_lines)
            body_parts.append(_render_typst_table(headers, aligns, rows, cap_md))
            continue

        ord_m = re.match(r"^(\d+)\.\s+(.+)$", s)
        if ord_m:
            if in_references:
                num = ord_m.group(1)
                ref_body = _inline_md_to_typst(ord_m.group(2))
                body_parts.append(f"#strong[{num}.] {ref_body}\n")
                idx += 1
                continue
            items: list[str] = []
            while idx < n:
                m2 = re.match(r"^(\d+)\.\s+(.+)$", lines[idx].strip())
                if not m2:
                    break
                items.append(f"+ {_inline_md_to_typst(m2.group(2))}")
                idx += 1
            body_parts.append("\n" + "\n".join(items) + "\n")
            continue

        if s.startswith("- "):
            items = []
            while idx < n and lines[idx].strip().startswith("- "):
                items.append(f"- {_inline_md_to_typst(lines[idx].strip()[2:])}")
                idx += 1
            body_parts.append("\n" + "\n".join(items) + "\n")
            continue

        para_lines = [s]
        idx += 1
        while idx < n:
            nxt = lines[idx].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("$$")
                or nxt.startswith("![")
                or nxt.startswith("|")
                or nxt.startswith("- ")
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            idx += 1
        para_typ = _inline_md_to_typst(" ".join(para_lines))
        if in_summary:
            summary_paras.append(para_typ)
        elif after_display_math and para_lines[0] and para_lines[0][0].islower():
            body_parts.append(f"#par(first-line-indent: 0pt)[{para_typ}]\n\n")
        else:
            body_parts.append(para_typ + "\n\n")
        after_display_math = False

    if in_summary:
        flush_summary()

    return "\n".join(body_parts)


def compile_pdf(md_path: Path = DEFAULT_MD, out_pdf: Path = DEFAULT_PDF) -> None:
    md_text = md_path.read_text(encoding="utf-8")
    typ_src = markdown_to_typst(md_text)

    leaks = re.findall(
        r"\\(?:text|mathcal|mathbb|hat|bar|Delta|nabla|alpha|beta|gamma|delta|epsilon|lambda|mu|omega|rho|sigma|tau|le|ge|times|pm|to|leftarrow|in|dots|cdot|sum|max|min|ln|log|exp|tanh|cos|sqrt|frac|approx|cap|cup)\b",
        typ_src,
    )
    if leaks:
        raise RuntimeError(f"Unconverted LaTeX macro(s) detected in Typst source: {sorted(set(leaks))}")

    typst_bin = shutil.which("typst")
    cmd_prefix = [typst_bin] if typst_bin else ["pixi", "exec", "typst"]

    with tempfile.TemporaryDirectory(prefix=".typst_build_", dir=MANUSCRIPT_DIR) as tmpdir:
        typ_path = Path(tmpdir) / "confluence_manuscript.typ"
        typ_path.write_text(typ_src, encoding="utf-8")
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        cmd = [*cmd_prefix, "compile", "--root", str(REPO_ROOT), str(typ_path), str(out_pdf)]
        subprocess.run(cmd, check=True)
    print(f"[build_pdf] Wrote {out_pdf} ({out_pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    compile_pdf()
