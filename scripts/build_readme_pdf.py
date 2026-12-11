"""Compile README.md into a clean GitHub-style PDF (results/README.pdf) via pdflatex.

Reads README.md directly as the single source of truth so prose, tables, math,
code blocks, and figures stay 100% synchronized.
"""
import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[top=15.5mm,bottom=15.5mm,left=16.5mm,right=16.5mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[sfdefault]{inter}
\usepackage[scaled=0.87]{DejaVuSansMono}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{colortbl}
\usepackage{graphicx}
\usepackage{needspace}
\usepackage{xcolor}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage{parskip}
\usepackage{fancyhdr}
\usepackage{float}
\usepackage{tcolorbox}
\tcbuselibrary{breakable}
\usepackage{hyperref}

\definecolor{ink}{HTML}{1F2328}
\definecolor{muted}{HTML}{59636E}
\definecolor{rulegray}{HTML}{D1D9E0}
\definecolor{bgsoft}{HTML}{F6F8FA}
\definecolor{bgcode}{HTML}{F1F4F8}
\definecolor{linkblue}{HTML}{0969DA}
\definecolor{accent}{HTML}{257DE0}

\color{ink}
\hypersetup{
  colorlinks=true,
  linkcolor=linkblue,
  urlcolor=linkblue,
  citecolor=linkblue,
  pdftitle={stable-flexible-revision — README},
}

\setlength{\parskip}{4.5pt}
\setlength{\parindent}{0pt}
\renewcommand{\baselinestretch}{1.14}
\setlist[itemize]{leftmargin=1.4em, itemsep=2pt, topsep=2pt, parsep=1pt}
\setlist[enumerate]{leftmargin=1.6em, itemsep=2pt, topsep=2pt, parsep=1pt}

\titleformat{\section}
  {\Large\bfseries\color{ink}}{}{0pt}{}
  [\vspace{2pt}{\color{rulegray}\titlerule[0.7pt]}]
\titlespacing*{\section}{0pt}{12pt}{5pt}

\titleformat{\subsection}
  {\large\bfseries\color{ink}}{}{0pt}{}
\titlespacing*{\subsection}{0pt}{9pt}{3.5pt}

\titleformat{\subsubsection}
  {\normalsize\bfseries\color{ink}}{}{0pt}{}
\titlespacing*{\subsubsection}{0pt}{6pt}{2.5pt}

\setlength{\headheight}{19pt}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\footnotesize\color{muted}\texttt{stable-flexible-revision} $\cdot$ README}
\fancyhead[R]{\footnotesize\color{muted}feat/math-online-retraction}
\fancyfoot[C]{\footnotesize\color{muted}\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{rulegray}\leaders\hrule height \headrulewidth\hfill}}
\renewcommand{\footrulewidth}{0pt}

\newtcolorbox{codebox}{
  breakable,
  colback=bgcode,
  colframe=rulegray,
  boxrule=0.5pt,
  arc=3pt,
  left=7pt,right=7pt,top=5pt,bottom=5pt,
  before skip=4pt,after skip=5pt,
  fontupper=\ttfamily\scriptsize\color{ink}
}

\newtcolorbox{detailbox}[1]{
  breakable,
  colback=bgsoft,
  colframe=rulegray,
  coltitle=ink,
  colbacktitle=bgcode,
  fonttitle=\small\bfseries,
  title={#1},
  boxrule=0.5pt,
  arc=3pt,
  left=7pt,right=7pt,top=5pt,bottom=5pt,
  before skip=6pt,after skip=7pt
}

\newcommand{\icode}[1]{{\setlength{\fboxsep}{1.4pt}\colorbox{bgcode}{\ttfamily\footnotesize #1}}}

\begin{document}
\thispagestyle{empty}
"""


UNICODE_MAP = [
    ("−", r"$-$"),
    ("—", "---"),
    ("–", "--"),
    ("·", r"$\cdot$"),
    ("×", r"$\times$"),
    ("≤", r"$\le$"),
    ("≥", r"$\ge$"),
    ("≈", r"$\approx$"),
    ("→", r"$\rightarrow$"),
    ("Δ", r"$\Delta$"),
    ("κ", r"$\kappa$"),
    ("τ", r"$\tau$"),
    ("λ", r"$\lambda$"),
    ("α", r"$\alpha$"),
    ("ρ", r"$\rho$"),
    ("∈", r"$\in$"),
    ("±", r"$\pm$"),
    ("√", r"$\sqrt{}$"),
    ("…", r"\ldots{}"),
    ("“", "``"),
    ("”", "''"),
    ("‘", "`"),
    ("’", "'"),
]


def esc_plain(text: str) -> str:
    """Escape plain text for LaTeX outside math/code."""
    # Escape braces & specials BEFORE introducing LaTeX commands with braces
    text = text.replace("\\", "\x01BS\x01")
    for ch, rep in (
        ("{", r"\{"),
        ("}", r"\}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        text = text.replace(ch, rep)
    text = text.replace("\x01BS\x01", r"\textbackslash{}")
    for u, rep in UNICODE_MAP:
        text = text.replace(u, rep)
    return text


def esc_code(text: str) -> str:
    r"""Escape inline code for \icode{...}."""
    text = text.replace("\\", "\x01BS\x01")
    for ch, rep in (
        ("{", r"\{"),
        ("}", r"\}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        text = text.replace(ch, rep)
    text = text.replace("\x01BS\x01", r"\textbackslash{}")
    for u, rep in (
        ("−", "-"),
        ("—", "--"),
        ("–", "-"),
        ("·", r"$\cdot$"),
        ("×", r"$\times$"),
        ("≤", "<="),
        ("≥", ">="),
        ("≈", r"$\approx$"),
        ("→", "->"),
        ("Δ", r"$\Delta$"),
        ("κ", r"$\kappa$"),
        ("τ", r"$\tau$"),
        ("λ", r"$\lambda$"),
        ("α", r"$\alpha$"),
        ("∈", r"$\in$"),
        ("±", r"$\pm$"),
        ("√", "sqrt"),
    ):
        text = text.replace(u, rep)
    return text


def render_inline(s: str) -> str:
    """Convert markdown inline syntax (code, links, bold, italic) to LaTeX."""
    tokens = []

    def stash(val: str) -> str:
        idx = len(tokens)
        tokens.append(val)
        return f"\x00T{idx}\x00"

    # Inline code first
    s = re.sub(r"`([^`]+)`", lambda m: stash(r"\icode{" + esc_code(m.group(1)) + "}"), s)
    # Markdown links [label](url)
    def link_sub(m):
        lbl, url = m.group(1), m.group(2)
        lbl_tex = render_inline(lbl)
        if url.startswith("http"):
            return stash(r"\href{" + url.replace("%", r"\%").replace("#", r"\#") + "}{" + lbl_tex + "}")
        return stash(lbl_tex)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link_sub, s)
    # Bold + italic ***...***
    s = re.sub(r"\*\*\*(.+?)\*\*\*", lambda m: stash(r"\textbf{\textit{" + render_inline(m.group(1)) + "}}"), s)
    # Bold **...** (non-greedy so nested *italic* works cleanly!)
    s = re.sub(r"\*\*(.+?)\*\*", lambda m: stash(r"\textbf{" + render_inline(m.group(1)) + "}"), s)
    # Italic *...*
    s = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", lambda m: stash(r"\textit{" + render_inline(m.group(1)) + "}"), s)
    # HTML entities
    s = s.replace("&amp;", "&")
    # Escape remaining plain text
    s = esc_plain(s)
    # Restore tokens in reverse order (handles nested tokens cleanly)
    for i in range(len(tokens) - 1, -1, -1):
        s = s.replace(f"\x00T{i}\x00", tokens[i])
    return s


def render_table(lines: list[str], compact: bool = False) -> str:
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    if len(rows) < 2:
        return ""
    header = rows[0]
    align_spec = rows[1]
    body = rows[2:]
    ncols = len(header)

    is_two_part_compare = (ncols == 3 and header[0] == "")
    if is_two_part_compare:
        col_spec = r">{\raggedright\arraybackslash}p{0.25\textwidth} >{\raggedright\arraybackslash}X >{\raggedright\arraybackslash}X"
        use_resize = False
    elif ncols >= 7:
        # Wide numeric tables: natural column widths scaled crisply to \linewidth (zero column collision!)
        col_spec = "".join(
            "r" if (idx > 0 and a.endswith(":") and not a.startswith(":")) else "l"
            for idx, a in enumerate(align_spec)
        )
        use_resize = True
    else:
        col_spec = " ".join(
            r">{\raggedleft\arraybackslash}X" if a.endswith(":") and not a.startswith(":")
            else r">{\raggedright\arraybackslash}X"
            for a in align_spec
        )
        use_resize = False

    fsize = r"\scriptsize" if (compact or ncols >= 7) else r"\footnotesize"
    tabcol = "4pt" if ncols >= 7 else "5pt"
    out = [
        r"\vspace{2pt}",
        r"{\setlength{\tabcolsep}{" + tabcol + r"}\renewcommand{\arraystretch}{1.24}" + fsize,
    ]
    if use_resize:
        out.append(r"\resizebox{\linewidth}{!}{\begin{tabular}{" + col_spec + "}")
    else:
        out.append(r"\begin{tabularx}{\linewidth}{" + col_spec + "}")
    out += [
        r"\toprule",
        " & ".join(r"\textbf{" + render_inline(c) + "}" for c in header) + r" \\",
        r"\midrule",
    ]
    for r_idx, row in enumerate(body):
        row = (row + [""] * ncols)[:ncols]
        prefix = r"\rowcolor{bgsoft} " if (r_idx % 2 == 1) else ""
        out.append(prefix + " & ".join(render_inline(c) for c in row) + r" \\")
    if use_resize:
        out += [r"\bottomrule", r"\end{tabular}}}", r"\vspace{6pt}"]
    else:
        out += [r"\bottomrule", r"\end{tabularx}}", r"\vspace{6pt}"]
    return "\n".join(out)


def render_code_block(lines: list[str]) -> str:
    out = [r"\begin{codebox}", r"\begin{verbatim}"]
    for ln in lines:
        # Clean box-drawing chars for pure ASCII pdflatex verbatim
        ln = (ln.replace("├──", "|--")
                .replace("└──", "`--")
                .replace("│", "|")
                .replace("─", "-")
                .replace("−", "-")
                .replace("≤", "<=")
                .replace("Δ", "delta")
                .replace("τ", "tau")
                .replace("λ", "lam"))
        out.append(ln)
    out += [r"\end{verbatim}", r"\end{codebox}"]
    return "\n".join(out)


def convert_markdown(md_text: str, root: Path) -> str:
    lines = md_text.splitlines()
    out = []
    i = 0
    in_details = False
    in_ul = False
    in_ol = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append(r"\end{itemize}")
            in_ul = False
        if in_ol:
            out.append(r"\end{enumerate}")
            in_ol = False

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()

        # Skip horizontal rules and HTML nav bar
        if s == "---":
            close_lists()
            i += 1
            continue
        if s.startswith("<p align="):
            close_lists()
            while i < len(lines) and "</p>" not in lines[i]:
                i += 1
            i += 1
            continue

        # <details> / <summary>
        if s == "<details>":
            close_lists()
            title = "Details"
            if i + 1 < len(lines) and "<summary>" in lines[i + 1]:
                m = re.search(r"<summary>(.*?)</summary>", lines[i + 1])
                if m:
                    t = re.sub(r"</?strong>", "", m.group(1)).replace("&amp;", "&")
                    title = render_inline(t)
                i += 2
            else:
                i += 1
            out.append(r"\begin{detailbox}{" + title + "}")
            in_details = True
            continue
        if s == "</details>":
            close_lists()
            out.append(r"\end{detailbox}")
            in_details = False
            i += 1
            continue

        # Code fence
        if s.startswith("```"):
            close_lists()
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            out.append(render_code_block(code_lines))
            continue

        # Display math $$...$$ (preserve active list if indented inside an item)
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            if not ln.startswith("  "):
                close_lists()
            expr = s[2:-2].strip()
            out.append(r"\[" + expr + r"\]")
            i += 1
            continue

        # Headings
        if s.startswith("# "):
            close_lists()
            title = render_inline(s[2:].strip())
            # Peek subtitle right below (# title \n\n **subtitle**)
            out.append(r"{\fontsize{21}{24}\selectfont\bfseries\color{ink}" + title + r"}\par\vspace{3pt}")
            out.append(r"{\color{rulegray}\rule{\linewidth}{0.8pt}}\par\vspace{5pt}")
            i += 1
            continue
        if s.startswith("## "):
            close_lists()
            out.append(r"\section*{" + render_inline(s[3:].strip()) + "}")
            i += 1
            continue
        if s.startswith("### "):
            close_lists()
            out.append(r"\subsection*{" + render_inline(s[4:].strip()) + "}")
            i += 1
            continue
        if s.startswith("#### "):
            close_lists()
            out.append(r"\subsubsection*{" + render_inline(s[5:].strip()) + "}")
            i += 1
            continue

        # Image ![alt](path) + optional italic caption on next non-empty line
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            close_lists()
            img_path = (root / m_img.group(2)).resolve()
            cap = None
            j = i + 1
            while j < len(lines) and lines[j].strip() == "":
                j += 1
            if j < len(lines) and lines[j].strip().startswith("*") and lines[j].strip().endswith("*") and not lines[j].strip().startswith("**"):
                cap = lines[j].strip()[1:-1]
                i = j + 1
            else:
                i += 1
            width = r"1.0\linewidth" if not in_details else r"0.98\linewidth"
            out.append(r"\begin{center}\begin{minipage}{\linewidth}\centering")
            out.append(r"\includegraphics[width=" + width + r",height=0.68\textheight,keepaspectratio]{" + str(img_path) + "}")
            if cap:
                out.append(r"\par\vspace{3pt}\parbox{0.98\linewidth}{\footnotesize\color{muted}\textit{" + render_inline(cap) + "}}")
            out.append(r"\end{minipage}\end{center}")
            continue

        # Markdown table
        if s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            close_lists()
            tlines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tlines.append(lines[i])
                i += 1
            out.append(render_table(tlines, compact=in_details))
            continue

        # Unordered list
        if s.startswith("- "):
            if in_ol:
                out.append(r"\end{enumerate}")
                in_ol = False
            if not in_ul:
                out.append(r"\begin{itemize}")
                in_ul = True
            out.append(r"\item " + render_inline(s[2:].strip()))
            i += 1
            continue

        # Ordered list
        m_ol = re.match(r"^(\d+)\.\s+(.*)$", s)
        if m_ol:
            if in_ul:
                out.append(r"\end{itemize}")
                in_ul = False
            if not in_ol:
                out.append(r"\begin{enumerate}")
                in_ol = True
            out.append(r"\item " + render_inline(m_ol.group(2).strip()))
            i += 1
            continue

        # Blank line
        if s == "":
            close_lists()
            i += 1
            continue

        # Normal paragraph (merge consecutive plain lines)
        close_lists()
        para = [s]
        i += 1
        while i < len(lines):
            ns = lines[i].strip()
            if (ns == "" or ns.startswith(("#", "- ", "|", "```", "$$", "![", "<details>", "</details>", "---", "<p "))
                    or re.match(r"^\d+\.\s+", ns)):
                break
            para.append(ns)
            i += 1
        joined = " ".join(para)
        if joined.startswith("*") and joined.endswith("*") and not joined.startswith("**"):
            out.append(r"{\footnotesize\color{muted}\textit{" + render_inline(joined[1:-1]) + r"}}\par")
        else:
            if joined.endswith(":") and len(joined) < 90:
                out.append(r"\needspace{5\baselineskip}")
            out.append(render_inline(joined) + "\n")

    close_lists()
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--out", default="results/README.pdf")
    args = ap.parse_args()

    readme_path = Path(args.readme).resolve()
    root = readme_path.parent
    out_pdf = Path(args.out).resolve()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    body = convert_markdown(readme_path.read_text(), root)
    full_tex = PREAMBLE + body + "\n\\end{document}\n"

    with tempfile.TemporaryDirectory() as td:
        tex_file = Path(td) / "readme.tex"
        tex_file.write_text(full_tex, encoding="utf-8")
        for run in (1, 2):
            p = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-output-directory", td, str(tex_file)],
                capture_output=True, text=True
            )
            if p.returncode != 0:
                print("=== pdflatex ERROR ===")
                print(p.stdout[-2500:])
                raise SystemExit(p.returncode)
        shutil.copy2(Path(td) / "readme.pdf", out_pdf)
    print(f"Built {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
