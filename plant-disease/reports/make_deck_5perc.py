"""5 perces, konnyen kovetheto PlantDoc-prezentacio (6 dia, eloadoi jegyzetekkel).

Minden dia cime maga az elmondando uzenet. A szamok a reports/tables es models/ fajlokbol jonnek.
Futtatas (a plant-disease mappabol): .venv\\Scripts\\python.exe reports\\make_deck_5perc.py
Kimenet: reports/PlantDoc_5perc.pptx
"""
import json
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"
IMG = ROOT / "reports" / "figures_deck"
IMG.mkdir(exist_ok=True)
EX = ROOT / "app" / "examples"
ZIP = ROOT / "data" / "raw" / "kaggle_zip" / "new-plant-diseases-dataset.zip"
sys.path.insert(0, str(ROOT))
from src.i18n import class_name_hu  # noqa: E402


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def hu(c):
    return class_name_hu(c).rstrip(".")


def pct(x, d=1):
    return f"{x * 100:.{d}f}".replace(".", ",") + "%"


def num(n):
    return f"{n:,}".replace(",", " ")  # keskeny szokoz ezres tagolas


# ---------------- szamok ----------------
dq = load(TAB / "data_quality_summary.json")
card = load(ROOT / "models" / "model_card.json")
mc = pd.read_csv(TAB / "model_comparison_safe_table.csv")
mc = mc[mc["aug"] == "standard"].set_index("model")
stress = pd.read_csv(TAB / "stress_test.csv")
stress = stress[stress["run"] == card["source_run"]].set_index("condition")["accuracy"]
tc = pd.read_csv(TAB / "top_confusions.csv")
ct = pd.read_csv(TAB / "confidence_threshold.csv").set_index("threshold")
N_ALL = dq["n_train"] + dq["n_valid"]
LEAK = dq["valid_images_with_source_in_train_pct"] / 100
BEST = mc.loc["mobilenetv2"]
N_TEST = int(load(TAB / "report_values.json")["split.safe_test"].replace(" ", "").replace(" ", ""))
THR = card["low_confidence_threshold"]
CAUGHT = ct.loc[THR, "errors_caught_pct"] / 100

# ---------------- kepek ----------------
leaf = Image.open(EX / "tomato_early_blight.jpg").convert("RGB")
leaf = ImageOps.fit(leaf, (400, 400))
leaf.save(IMG / "leaf.png")
ImageOps.mirror(leaf).save(IMG / "leaf_flip.png")
leaf.rotate(180).save(IMG / "leaf_rot.png")
ImageEnhance.Brightness(leaf).enhance(0.35).save(IMG / "leaf_dark.png")
leaf.filter(ImageFilter.GaussianBlur(6)).save(IMG / "leaf_blur.png")
for f in ("apple_apple_scab", "grape_black_rot", "corn_maize_common_rust", "pepper_bell_healthy"):
    ImageOps.fit(Image.open(EX / f"{f}.jpg").convert("RGB"), (400, 400)).save(IMG / f"{f}.png")
app = Image.open(FIG / "16a_app_high_confidence.png")
app.crop((740, 0, app.width, app.height)).save(IMG / "app.png")

# a ket leggyakrabban kevert osztaly egy-egy kepe a Kaggle zipbol (ha megvan)
pair = (tc.iloc[0]["true"], tc.iloc[0]["predicted"])
pair_imgs = []
if ZIP.exists():
    with zipfile.ZipFile(ZIP) as z:
        names = z.namelist()
        for c in pair:
            hit = next((n for n in names if f"/train/{c}/" in n and n.lower().endswith((".jpg", ".png"))), None)
            if hit:
                im = ImageOps.fit(Image.open(BytesIO(z.read(hit))).convert("RGB"), (400, 400))
                im.save(IMG / f"pair_{len(pair_imgs)}.png")
                pair_imgs.append(IMG / f"pair_{len(pair_imgs)}.png")

# ---------------- stilus ----------------
INK = RGBColor(0x14, 0x24, 0x1C)       # sotet hatter / fo szoveg
SLATE = RGBColor(0x55, 0x63, 0x5B)     # masodlagos szoveg
LEAF = RGBColor(0x2E, 0x9E, 0x5B)      # kiemeles: jo
LEAF_PALE = RGBColor(0xDC, 0xF1, 0xE3)
AMBER = RGBColor(0xD9, 0x8A, 0x1C)     # figyelmeztetes
CORAL = RGBColor(0xD9, 0x4F, 0x3D)     # hiba
CORAL_PALE = RGBColor(0xFA, 0xE1, 0xDC)
PALE = RGBColor(0xEF, 0xF3, 0xF0)
DARK_CARD = RGBColor(0x1F, 0x33, 0x29)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT = RGBColor(0xBF, 0xCC, 0xC4)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def bg(s, color):
    f = s.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(s, x, y, w, h, runs, size=18, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=6):
    """runs: str, vagy sorok listaja; egy sor lehet str vagy [(szoveg, {opciok}), ...]."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    lines = runs if isinstance(runs, list) else [runs]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        parts = line if isinstance(line, list) else [(line, {})]
        for t, o in parts:
            r = p.add_run()
            r.text = t
            r.font.name = o.get("font", font)
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = o.get("color", color)
    return tb


def box(s, x, y, w, h, fill, radius=True):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                            Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    if radius:
        sh.adjustments[0] = 0.08
    return sh


def arrow(s, x, y, w=0.3, h=0.36, color=SLATE):
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = color
    a.line.fill.background()


def pic(s, path, x, y, w, h=None):
    return s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h if h else w))


def title(s, t, sub=None):
    text(s, 0.6, 0.45, 12.1, 0.9, t, size=32, bold=True, font=HEAD)
    if sub:
        text(s, 0.6, 1.3, 12.1, 0.5, sub, size=18, color=SLATE)


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


def new(dark=False):
    s = prs.slides.add_slide(BLANK)
    bg(s, INK if dark else WHITE)
    return s


# ---------------- 1. cim (0:00-0:30) ----------------
s = new(dark=True)
text(s, 0.7, 1.9, 5.9, 2.4, "PlantDoc: egy levélfotóból felismeri a növény betegségét", size=38, bold=True,
     font=HEAD, color=WHITE, space=0)
text(s, 0.7, 4.45, 5.9, 0.9, "Telefonra méretezett neurális háló, webes alkalmazással", size=20, color=LEAF_PALE)
text(s, 0.7, 6.1, 5.9, 0.8, ["Gépi tanulás labor · féléves projekt", "Nagy István Bence · Óbudai Egyetem"],
     size=14, color=SOFT, space=2)
im = Image.open(IMG / "app.png")
w = 5.9
pic(s, IMG / "app.png", 6.85, (7.5 - w * im.height / im.width) / 2, w, w * im.height / im.width)
notes(s, "~30 mp\n\n"
         "Sziasztok, a projektem neve PlantDoc.\n"
         "Lefotózol egy növény levelét, és a program megmondja, milyen növény, egészséges-e, és ha beteg, mi a baja.\n"
         "Jobbra az alkalmazás látszik: egy paradicsomlevelet alternáriás levélfoltosságnak ismert fel.\n"
         "A cél az volt, hogy a modell elég kicsi legyen egy telefonhoz is.")

# ---------------- 2. adat (0:30-1:15) ----------------
s = new()
title(s, f"{dq['n_classes']} állapotot ismer fel {dq['n_plants']} növényfajon",
      f"{num(N_ALL)} laborfotó a Kaggle PlantVillage-adathalmazából: egy levél, egyszerű háttér")
samples = [("apple_apple_scab", "Apple___Apple_scab"), ("grape_black_rot", "Grape___Black_rot"),
           ("corn_maize_common_rust", "Corn_(maize)___Common_rust_"), ("pepper_bell_healthy", "Pepper,_bell___healthy")]
for i, (f, c) in enumerate(samples):
    x = 0.6 + i * 3.08
    box(s, x, 2.15, 2.9, 3.55, PALE)
    pic(s, IMG / f"{f}.png", x + 0.2, 2.35, 2.5)
    plant, _, state = hu(c).partition(": ")
    text(s, x + 0.2, 4.95, 2.5, 0.75, [[(plant, {"bold": True, "size": 17})], [(state or "egészséges", {"color": SLATE})]],
         size=15, space=0)
stats = [(num(N_ALL), "kép"), (str(dq["n_classes"]), "osztály"),
         (str(dq["n_plants"]), "növényfaj")]
for i, (big, small) in enumerate(stats):
    x = 0.6 + i * 4.1
    text(s, x, 5.95, 3.9, 1.0, [[(big + "  ", {"bold": True, "size": 26, "font": HEAD, "color": LEAF}),
                                  (small, {"color": SLATE, "size": 16})]], anchor=MSO_ANCHOR.MIDDLE)
notes(s, "~45 mp\n\n"
         f"Az adat a Kaggle-ről van, a PlantVillage gyűjteményből: {num(N_ALL)} kép, {dq['n_plants']} növényfaj, "
         f"{dq['n_classes']} osztály. Egy osztály egy növény és egy állapot, például alma varasodás vagy egészséges paradicsom.\n"
         "Fontos tudni: ezek laborfotók, egy levél egyszerű háttér előtt. Egy kertben készült fotó ennél jóval nehezebb, "
         "erre a végén visszatérek.")

# ---------------- 3. adatszivargas (1:15-2:10) ----------------
s = new()
title(s, f"Csapda: a tesztképek {pct(LEAK, 0)}-át a modell már látta tanuláskor",
      "A Kaggle ugyanazt a fotót tükrözve vagy elforgatva a tanító- és a tesztképek közé is betette")
box(s, 0.6, 2.15, 7.4, 3.95, PALE)
pic(s, IMG / "leaf.png", 0.95, 2.6, 2.3)
text(s, 0.95, 5.05, 2.3, 0.9, [[("Tanítókép", {"bold": True})], [("ezt látja a modell tanuláskor", {"color": SLATE, "size": 14})]],
     size=17, space=2)
arrow(s, 3.45, 3.55)
pic(s, IMG / "leaf_flip.png", 4.0, 2.6, 1.75)
pic(s, IMG / "leaf_rot.png", 5.95, 2.6, 1.75)
text(s, 4.0, 4.55, 3.7, 1.4, [[("Kaggle-tesztkép", {"bold": True, "color": CORAL})],
                              [("ugyanaz a levél, csak tükrözve vagy elforgatva. Ezen a modell könnyen „csal”.",
                                {"color": SLATE, "size": 14})]], size=17, space=2)
box(s, 8.3, 2.15, 4.45, 3.95, INK)
text(s, 8.65, 2.45, 3.8, 0.4, "Megoldás", size=18, bold=True, color=LEAF_PALE)
text(s, 8.65, 3.0, 3.8, 2.3, [
    "Saját felosztás forrásfotónként: egy levél összes változata ugyanabba a halmazba kerül.",
    [("70% tanítás · 15% validáció · 15% teszt", {"bold": True, "color": WHITE})],
], size=15, color=WHITE, space=8)
text(s, 8.65, 4.75, 3.8, 1.1, [[("Így a teszt azt méri, mennyire ismer fel ", {"color": SOFT}),
                                ("új", {"color": WHITE, "bold": True}),
                                (" leveleket.", {"color": SOFT})]], size=15)
notes(s, "~55 mp\n\n"
         f"Ez a projekt legfontosabb tanulsága. A Kaggle a képeket tükrözve és forgatva sokszorosította, "
         f"és a validációs képek {pct(LEAK)}-ának egy testvérképe ott van a tanítóképek között is.\n"
         "Ha ezen mérek, a modell részben csak felismeri a már látott levelet, és túl szép számot kapok.\n"
         "Ezért újra felosztottam az adatot forrásfotónként: egy levél minden változata ugyanabba a halmazba kerül. "
         "A pontosság ezen a felosztáson alig változott, de így biztos, hogy a mért szám őszinte.")

# ---------------- 4. modellek (2:10-3:10) ----------------
s = new()
title(s, f"A MobileNetV2 nyert: a tesztképek {pct(BEST['accuracy'])}-a helyes",
      f"Négy modell, ugyanazon a {num(N_TEST)} tesztképen, laptop-processzoron tanítva")
rows = [
    ("baseline", "SVM kézi jellemzőkkel", "Előre megadott szín- és alakjellemzőkből dönt, nem neurális háló"),
    ("cnn", "Saját kis neurális háló", "Nulláról tanítva, csak ezen az adaton"),
    ("mobilenetv3s", "MobileNetV3-Small", "Sok millió képen előtanított háló, ehhez a feladathoz finomhangolva"),
    ("mobilenetv2", "MobileNetV2", "Sok millió képen előtanított háló, ehhez a feladathoz finomhangolva"),
]
cols = [(7.55, "Pontosság"), (9.35, "Méret"), (11.0, "Idő / kép")]
for x, h in cols:
    text(s, x, 2.1, 1.7, 0.35, h, size=14, bold=True, color=SLATE)
for i, (key, name, desc) in enumerate(rows):
    y = 2.55 + i * 1.07
    r = mc.loc[key]
    best = key == "mobilenetv2"
    box(s, 0.6, y, 12.15, 0.95, LEAF_PALE if best else PALE)
    text(s, 0.9, y + 0.12, 6.4, 0.75, [[(name, {"bold": True, "size": 18})], [(desc, {"color": SLATE, "size": 14})]],
         space=0)
    vals = [pct(r["accuracy"]), f"{r['size_mb']:.1f} MB".replace(".", ","), f"{r['latency_ms']:.1f} ms".replace(".", ",")]
    for (x, _), v, j in zip(cols, vals, range(3)):
        text(s, x, y, 1.7, 0.95, v, size=24 if j == 0 else 18, bold=j == 0 or best, font=HEAD if j == 0 else BODY,
             color=LEAF if (best and j == 0) else INK, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 6.85, 12.1, 0.4, "Idő / kép: egy kép felismerése egy processzormagon, laptopon mérve",
     size=12, color=SLATE)
notes(s, "~60 mp\n\n"
         "Négy modellt hasonlítottam össze, mind ugyanazon a tesztképsoron.\n"
         f"A klasszikus megoldás, egy SVM kézzel megadott jellemzőkkel, {pct(mc.loc['baseline','accuracy'])}-ot ér el.\n"
         f"A saját, nulláról tanított kis hálóm {pct(mc.loc['cnn','accuracy'])}, és ez a legkisebb, alig fél megabájt.\n"
         "A legjobbak az előtanított hálók: ezek már millió képen megtanulták, hogyan néznek ki a formák és textúrák, "
         "én csak ráhangoltam őket a levelekre.\n"
         f"A győztes a MobileNetV2 {pct(BEST['accuracy'])}-kal. {BEST['size_mb']:.0f} megabájt, és egy kép felismerése "
         f"kb. {BEST['latency_ms']:.0f} ezredmásodperc, tehát egy telefonon is elfut. Ezt választottam az alkalmazásba.")

# ---------------- 5. gyenge pontok (3:10-4:10) ----------------
s = new()
title(s, "Gyenge pontok: a hasonló foltok és az elmosódott fotók",
      "Hol hibázik a kiválasztott MobileNetV2?")
box(s, 0.6, 2.15, 5.9, 4.6, PALE)
text(s, 0.9, 2.4, 5.3, 0.4, "A két leggyakrabban kevert betegség", size=18, bold=True)
if len(pair_imgs) == 2:
    for k, p in enumerate(pair_imgs):
        pic(s, p, 0.9 + k * 2.95, 3.0, 2.35)
        text(s, 0.9 + k * 2.95, 5.5, 2.35, 0.9, hu(pair[k]).split(": ")[-1], size=16, color=INK)
    text(s, 3.25, 3.85, 0.6, 0.6, "≈", size=36, bold=True, color=CORAL, align=PP_ALIGN.CENTER)
else:
    lines = [[(f"{hu(r['true'])}  →  {hu(r['predicted'])}", {})] for _, r in tc.head(3).iterrows()]
    text(s, 0.9, 3.0, 5.3, 3.5, lines, size=15, space=10)
box(s, 6.8, 2.15, 5.95, 4.6, PALE)
text(s, 7.1, 2.4, 5.4, 0.4, "Mesterségesen elrontott képeken", size=18, bold=True)
tiles = [("leaf.png", "Eredeti", stress["clean"], LEAF), ("leaf_dark.png", "Sötét", stress["dark"], LEAF),
         ("leaf_blur.png", "Elmosódott", stress["blur"], CORAL)]
for k, (f, lab, acc, col) in enumerate(tiles):
    x = 7.1 + k * 1.82
    pic(s, IMG / f, x, 2.95, 1.65)
    text(s, x, 4.7, 1.65, 0.35, lab, size=15, color=SLATE)
    text(s, x, 5.05, 1.65, 0.6, pct(acc, 0), size=28, bold=True, font=HEAD, color=col)
text(s, 7.1, 5.85, 5.4, 0.8, "pontosság az adott torzításnál. Az elmosódott fotón csak minden második jó.",
     size=14, color=SLATE)
notes(s, "~60 mp\n\n"
         f"Hol hibázik? Bal oldalt a leggyakoribb tévesztés: {hu(pair[0]).lower()} és {hu(pair[1]).split(': ')[-1]}. "
         "Ezek ránézésre is nagyon hasonló barna foltok ugyanazon a növényen.\n"
         "Jobb oldalt: valódi kerti fotóim nincsenek, ezért mesterségesen rontottam el tesztképeket. "
         f"Sötétben még {pct(stress['dark'], 0)}-ot tud, de elmosódott képen csak {pct(stress['blur'], 0)}-ot.\n"
         f"Az app {str(THR).replace('.', ',')} alatti biztonságnál figyelmeztet, ez a hibák kb. {pct(CAUGHT, 0)}-át jelzi előre.")

# ---------------- 6. osszegzes (4:10-4:55) ----------------
s = new(dark=True)
text(s, 0.7, 0.55, 12.0, 0.9, "Összegzés", size=34, bold=True, font=HEAD, color=WHITE)
points = [
    (pct(BEST["accuracy"]), "tesztpontosság, őszinte, fotónként elkülönített felosztáson"),
    (f"{BEST['size_mb']:.0f} MB", f"a modell mérete, egy kép kb. {BEST['latency_ms']:.0f} ms alatt"),
    ("Web + Android", "az alkalmazás működik, az androidos változat lefordul"),
]
for i, (big, small) in enumerate(points):
    x = 0.7 + i * 4.1
    text(s, x, 1.85, 3.9, 1.0, big, size=36, bold=True, font=HEAD, color=LEAF)
    text(s, x, 2.95, 3.6, 1.0, small, size=17, color=WHITE)
box(s, 0.7, 4.45, 11.9, 1.85, DARK_CARD)
text(s, 1.05, 4.7, 5.4, 1.5, [
    [("Korlátok", {"bold": True, "color": LEAF_PALE, "size": 18})],
    "Laborfotókon tanult, valódi kerti fotón nem mértem",
    "Valódi telefonon még nem próbáltam ki",
], size=15, color=WHITE, space=5)
text(s, 6.85, 4.7, 5.5, 1.5, [
    [("Következő lépés", {"bold": True, "color": LEAF_PALE, "size": 18})],
    "Saját kerti fotók gyűjtése és mérése",
    "Tanítás elmosott, zajos képekkel is",
], size=15, color=WHITE, space=5)
notes(s, "~40 mp\n\n"
         f"Összefoglalva: a MobileNetV2 egy őszinte, fotónként szétválasztott teszten {pct(BEST['accuracy'])}-os pontosságot ér el, "
         f"{BEST['size_mb']:.0f} megabájtos, és elég gyors egy telefonhoz.\n"
         "A webes alkalmazás működik, az androidos változat lefordul.\n"
         "A legnagyobb korlát, hogy laborfotókon tanult: kerti fotón és valódi telefonon még nem mértem. "
         "Ez a következő lépés, plusz tanítás elmosott képekkel.\n"
         "Köszönöm a figyelmet, kérdések?")

out = ROOT / "reports" / "PlantDoc_5perc.pptx"
prs.save(out)
print("saved", out, "slides:", len(prs.slides), "| pair images:", len(pair_imgs), "| N_TEST:", N_TEST)
