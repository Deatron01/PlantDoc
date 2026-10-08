"""Small helpers for the notebooks: project-root setup and compact figure display."""
from __future__ import annotations

import os
import warnings
from pathlib import Path

from .utils import ROOT, load_config, set_plot_style, set_seed


def setup(profile: str | None = None) -> dict:
    """chdir to the project root, silence TF chatter, seed everything, return the config."""
    os.chdir(ROOT)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    warnings.filterwarnings("ignore")
    cfg = load_config(profile or os.environ.get("PROFILE"))
    set_seed(cfg["seed"])
    set_plot_style()
    import matplotlib

    matplotlib.use("module://matplotlib_inline.backend_inline")
    return cfg


def show(cfg: dict, name: str, max_width: int = 1300):
    """Display a saved report figure, downscaled so the notebook file stays small."""
    import io

    from IPython.display import Image as IPImage
    from IPython.display import Markdown, display
    from PIL import Image

    path = Path(cfg["paths"]["figures"]) / name
    if not path.exists():
        display(Markdown(f"*Figure `{name}` not generated yet - run the pipeline stage that creates it.*"))
        return
    im = Image.open(path).convert("RGB")
    if im.width > max_width:
        im = im.resize((max_width, round(im.height * max_width / im.width)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85, optimize=True)  # ~10x smaller than PNG inside the .ipynb
    display(IPImage(data=buf.getvalue(), format="jpeg"))
