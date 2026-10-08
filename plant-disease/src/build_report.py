"""`make report`: render the Hungarian report, demo checklist and Q&A from templates.

reports/templates/*.md contain `{{key}}` placeholders only for numbers; the values come from
src/report_values.collect(), i.e. straight from the metric files. Rendering fails if a placeholder
has no value, and every figure referenced must exist - so the report cannot silently go stale.

Outputs: reports/<name>.md, .docx (pandoc) and .pdf (pandoc -> HTML -> headless Chromium).
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .report_values import collect
from .utils import ROOT, load_config, save_json

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1b1b1b; max-width: 100%; }
h1 { color: #1B5E20; font-size: 21pt; border-bottom: 3px solid #2E7D32; padding-bottom: 4px; }
h2 { color: #1B5E20; font-size: 15pt; margin-top: 22px; border-bottom: 1px solid #A5D6A7; padding-bottom: 2px; page-break-after: avoid; }
h3 { color: #2E7D32; font-size: 12pt; page-break-after: avoid; }
img { max-width: 100%; max-height: 225mm; display: block; margin: 6px auto; }
figure { margin: 10px 0; page-break-inside: avoid; }
figcaption { font-size: 9pt; color: #455A64; text-align: center; font-style: italic; }
table { border-collapse: collapse; margin: 8px auto; font-size: 8.8pt; page-break-inside: avoid; }
th { background: #2E7D32; color: white; padding: 4px 7px; }
td { border-bottom: 1px solid #CFD8DC; padding: 3px 7px; }
tr:nth-child(even) td { background: #F1F8E9; }
code { background: #ECEFF1; padding: 1px 4px; border-radius: 3px; font-size: 9pt; }
pre { background: #ECEFF1; padding: 8px; border-radius: 4px; font-size: 8.5pt; overflow-wrap: anywhere; white-space: pre-wrap; }
blockquote { border-left: 4px solid #F9A825; margin: 8px 0; padding: 2px 12px; background: #FFF8E1; }
"""


def _en(value: str) -> str:
    """Hungarian number formatting -> English ('12 345,6' -> '12,345.6')."""
    return re.sub(r"(?<=\d) (?=\d{3}\b)", ",", value.replace(",", "\x00")).replace("\x00", ".") if re.fullmatch(r"[\d ,.\-–e+]+", value) else value


PLACEHOLDER = re.compile(r"\{\{\s*([\w.\-]+)(\|en)?\s*\}\}")


def render(text: str, values: dict[str, str], name: str) -> str:
    missing = sorted({k for k, _ in PLACEHOLDER.findall(text) if k not in values})
    if missing:
        raise KeyError(f"{name}: no value for placeholders {missing}")
    return PLACEHOLDER.sub(lambda m: _en(values[m.group(1)]) if m.group(2) else values[m.group(1)], text)


def check_figures(md: str, base: Path, name: str) -> list[str]:
    figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md)
    missing = [f for f in figs if not (base / f).exists()]
    if missing:
        raise FileNotFoundError(f"{name}: referenced figures do not exist: {missing}")
    return figs


ASSETS = ".report_assets"


def light_copy(md_path: Path) -> Path:
    """Copy of the markdown whose figures point to down-scaled JPEGs (the 300-dpi PNGs would make
    the .docx/.pdf 40-70 MB). The originals in reports/figures stay untouched."""
    from PIL import Image

    base = md_path.parent
    text = md_path.read_text(encoding="utf-8")
    (base / ASSETS).mkdir(exist_ok=True)
    for fig in set(re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)):
        dst = base / ASSETS / (Path(fig).stem + ".jpg")
        if not dst.exists() or dst.stat().st_mtime < (base / fig).stat().st_mtime:
            im = Image.open(base / fig).convert("RGB")
            if im.width > 1900:
                im = im.resize((1900, round(im.height * 1900 / im.width)), Image.Resampling.LANCZOS)
            im.save(dst, quality=88, optimize=True)
        text = text.replace(f"]({fig})", f"]({ASSETS}/{dst.name})")
    tmp = base / f"_{md_path.stem}_light.md"
    tmp.write_text(text, encoding="utf-8")
    return tmp


def to_docx(md_path: Path) -> Path | None:
    if not shutil.which("pandoc"):
        print("[report] pandoc not found - skipping .docx")
        return None
    out = md_path.with_suffix(".docx")
    src = light_copy(md_path)
    subprocess.run(["pandoc", src.name, "-o", out.name, "--from", "markdown+pipe_tables+implicit_figures"],
                   cwd=md_path.parent, check=True)
    src.unlink()
    return out


def to_pdf(md_path: Path, title: str) -> Path | None:
    if not shutil.which("pandoc"):
        print("[report] pandoc not found - skipping .pdf")
        return None
    html = md_path.with_suffix(".html")
    css = md_path.parent / "_report.css"
    css.write_text(CSS, encoding="utf-8")
    src = light_copy(md_path)
    subprocess.run(["pandoc", src.name, "-o", html.name, "--standalone", "--from", "markdown+pipe_tables+implicit_figures",
                    "--metadata", f"pagetitle={title}", "--metadata", "lang=hu", "--css", css.name],
                   cwd=md_path.parent, check=True)
    out = md_path.with_suffix(".pdf")
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            page.goto(html.as_uri(), wait_until="networkidle")
            page.pdf(path=str(out), format="A4", print_background=True,
                     display_header_footer=True, header_template="<span></span>",
                     footer_template="<div style='font-size:8px;width:100%;text-align:center;color:#777'>"
                                     "<span class='pageNumber'></span> / <span class='totalPages'></span></div>")
            browser.close()
    except Exception as exc:  # noqa: BLE001
        print(f"[report] PDF generation failed ({type(exc).__name__}: {exc}); the .md and .docx are still valid")
        return None
    finally:
        for tmp in (html, css, src):
            tmp.unlink(missing_ok=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.profile)
    templates = ROOT / "reports" / "templates"
    reports = Path(cfg["paths"]["figures"]).parent          # reports/ (or reports/smoke/ for the smoke profile)
    readme = ROOT / "README.md" if reports == ROOT / "reports" else reports / "README.md"
    values = collect(cfg)
    save_json(values, Path(cfg["paths"]["tables"]) / "report_values.json")
    titles = {"report": "Növényi levélbetegségek felismerése fényképről", "demo_checklist": "Demó ellenőrzőlista",
              "qa": "Várható kérdések és válaszok"}
    for tpl in sorted(templates.glob("*.md")):
        md = render(tpl.read_text(encoding="utf-8"), values, tpl.name)
        n_values = len(PLACEHOLDER.findall(tpl.read_text(encoding="utf-8")))
        if tpl.name == "README.template.md":  # English README at the repository root, markdown only
            readme.write_text(md, encoding="utf-8")
            print(f"[report] {readme.relative_to(ROOT)}: {n_values} injected values")
            continue
        figs = check_figures(md, reports, tpl.name)
        out = reports / tpl.name
        out.write_text(md, encoding="utf-8")
        made = [out.name]
        d = to_docx(out)
        made += [d.name] if d else []
        if not args.no_pdf:
            pdf = to_pdf(out, titles.get(tpl.stem, tpl.stem))
            made += [pdf.name] if pdf else []
        print(f"[report] {tpl.name}: {len(figs)} figures, {n_values} injected values -> {made}")
    shutil.rmtree(reports / ASSETS, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
