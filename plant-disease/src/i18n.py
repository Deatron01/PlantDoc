"""Figure localisation: the plotting code is written once (English) and every text artist is
translated when the figure is saved (`utils.savefig`), controlled by `figure_language` in the config.

EXACT maps whole strings, PATTERNS handles strings with numbers in them. Anything without a
translation stays English, and is listed in <tables>/i18n_untranslated.txt so gaps are visible.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_MISSES: set[str] = set()
_CLASS_HU: dict[str, str] | None = None


def class_name_hu(label: str, full: bool = False) -> str | None:
    """'Tomato___Early_blight' -> 'Paradicsom: alternáriás levélfoltosság' (from app/disease_info.json).
    Long names are abbreviated for figures ('levélfoltosság' -> 'levélfolt.') unless full=True."""
    global _CLASS_HU
    if _CLASS_HU is None:
        path = ROOT / "app" / "disease_info.json"
        info = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        _CLASS_HU = {k: v["hu"]["name"].replace(" – ", ": ") for k, v in info.items()}
    name = _CLASS_HU.get(label)
    if name and not full and len(name) > 34:
        name = name.replace("levélfoltosság", "levélfolt.")
    return name


def translate(text: str, exact: dict[str, str], patterns: list[tuple[re.Pattern, str]]) -> str | None:
    if text in exact:
        return exact[text]
    for pat, repl in patterns:
        if pat.fullmatch(text):
            return pat.sub(repl, text)
    return None


def _neutral(line: str, plants_hu: tuple[str, ...]) -> bool:
    """Needs no translation: numbers/symbols only, mathtext, or already Hungarian."""
    from .i18n_hu import EXACT

    return (not re.search(r"[A-Za-z]{3,}", line) or line.startswith("$") or line.lstrip("→ ").startswith(plants_hu)
            or bool(re.search(r"[áéíóöőúüűÁÉÍÓÖŐÚÜŰ]", line)) or line in _HU_OUTPUTS or line in set(EXACT.values()))


_HU_OUTPUTS = {"lisztharmat"}


def _translate_text(text: str, exact, patterns, plants_hu) -> str:
    new = translate(text, exact, patterns)
    if new is not None:
        return new
    lines = []
    for line in text.split("\n"):  # multi-line (or partly translatable) labels: line by line
        tr = translate(line, exact, patterns)
        if tr is None and not _neutral(line, plants_hu):
            _MISSES.add(line)
        lines.append(line if tr is None else tr)
    return "\n".join(lines)


def localize_figure(fig, lang: str) -> None:
    """Translate titles, axis labels, tick labels, legends and annotations of a matplotlib figure in place."""
    if lang != "hu":
        return
    import matplotlib.text

    from .i18n_hu import EXACT, PATTERNS, PLANTS

    plants_hu = tuple(PLANTS.values())
    # Tick labels are regenerated from the formatter at draw time, so translate them at the source.
    fig.canvas.draw()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            old = [t.get_text() for t in axis.get_ticklabels()]
            if not any(re.search(r"[A-Za-z]{3,}", t) and not t.startswith("$") for t in old):
                continue  # purely numeric axis
            new = [_translate_text(t, EXACT, PATTERNS, plants_hu) if t else t for t in old]
            if new != old:
                axis.set_ticks(axis.get_ticklocs(), new)
    ticklabels = {id(t) for ax in fig.axes for axis in (ax.xaxis, ax.yaxis) for t in axis.get_ticklabels(which="both")}
    for artist in fig.findobj(matplotlib.text.Text):
        text = artist.get_text()
        if not text or id(artist) in ticklabels:
            continue
        new = _translate_text(text, EXACT, PATTERNS, plants_hu)
        if new != text:
            artist.set_text(new)


def write_misses(tables_dir: str | Path) -> None:
    if _MISSES:
        path = Path(tables_dir) / "i18n_untranslated.txt"
        old = set(path.read_text(encoding="utf-8").split("\n---\n")) if path.exists() else set()
        path.write_text("\n---\n".join(sorted(old | _MISSES)), encoding="utf-8")
