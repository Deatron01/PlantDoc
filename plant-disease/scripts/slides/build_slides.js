// Builds the Hungarian presentation (reports/slides.pptx) with pptxgenjs.
// Every number comes from report_values.json (written by `python -m src.build_slides`), every
// picture from reports/figures (down-scaled copies in the assets folder), so the deck can be
// regenerated after any re-run of the pipeline:   make slides
//
// usage: node build_slides.js <values.json> <assets_dir> <out.pptx>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const [valuesPath, assetsDir, outPath] = process.argv.slice(2);
if (!valuesPath || !assetsDir || !outPath) {
  console.error("usage: node build_slides.js <values.json> <assets_dir> <out.pptx>");
  process.exit(2);
}
const V = JSON.parse(fs.readFileSync(valuesPath, "utf8"));
const SIZES = JSON.parse(fs.readFileSync(path.join(assetsDir, "sizes.json"), "utf8"));
const v = (k) => {
  if (!(k in V)) throw new Error(`report value missing: ${k}`);
  return V[k];
};
const num = (k) => parseFloat(v(k).replace(/\s/g, "").replace(",", "."));

// ---------------------------------------------------------------- theme
const THEME = {
  name: "PlantDoc",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1B1B", lt1: "FFFFFF", dk2: "1B5E20", lt2: "F1F8E9",
    accent1: "2E7D32", accent2: "F9A825", accent3: "1565C0", accent4: "C62828", accent5: "546E7A", accent6: "A5D6A7",
    hlink: "1565C0", folHlink: "6A1B9A",
  },
};
const C = { dark: "1B5E20", green: "2E7D32", moss: "A5D6A7", tint: "F1F8E9", amber: "F9A825", blue: "1565C0", red: "C62828",
            grey: "546E7A", text: "1B1B1B", white: "FFFFFF", amberTint: "FFF3D6", redTint: "FBE9E7" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Növényi levélbetegségek felismerése fényképről";
pres.subject = "Bevezetés a gépi tanulásba labor - féléves projekt";
pres.author = "PlantDoc projekt";
const W = 13.33, H = 7.5, M = 0.6;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.dark },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.0, w: 6.6, h: 2.2, fontSize: 40, bold: true, color: C.white, align: "left", valign: "top" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.35, w: 6.6, h: 1.6, fontSize: 18, color: C.moss, align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.white },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.95, fontSize: 28, bold: true, color: C.dark, align: "left", valign: "middle" }, text: "" } },
    { text: { text: "PlantDoc · Bevezetés a gépi tanulásba labor · Óbudai Egyetem", options: { x: M, y: H - 0.42, w: 8, h: 0.3, fontSize: 10, color: C.grey, margin: 0 } } },
  ],
  slideNumber: { x: W - 1.1, y: H - 0.42, w: 0.5, h: 0.3, fontSize: 10, color: C.grey, align: "right" },
});

// ---------------------------------------------------------------- helpers
const BODY_TOP = 1.5, BODY_BOTTOM = H - 0.65;

function img(slide, name, box) {
  // "contain" fit of a figure inside box {x, y, w, h}, centred
  if (!(name in SIZES)) throw new Error(`figure missing from assets: ${name}`);
  const [pw, ph] = SIZES[name];
  const scale = Math.min(box.w / pw, box.h / ph);
  const w = pw * scale, h = ph * scale;
  slide.addImage({ path: path.join(assetsDir, name), x: box.x + (box.w - w) / 2, y: box.y + (box.h - h) / 2, w, h, altText: name });
}

function stat(slide, x, y, w, value, label, color = C.green, fill = C.tint) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.45, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08 });
  slide.addText(value, { x, y: y + 0.1, w, h: 0.8, fontSize: 36, bold: true, color, align: "center", valign: "middle", margin: 0, isTextBox: true });
  slide.addText(label, { x: x + 0.1, y: y + 0.88, w: w - 0.2, h: 0.5, fontSize: 13, color: C.text, align: "center", valign: "top", margin: 0, isTextBox: true });
}

function bullets(slide, items, box, fontSize = 17) {
  slide.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { ...box, fontSize, color: C.text, valign: "top", paraSpaceAfter: 9, isTextBox: true });
}

function card(slide, x, y, w, h, title, lines, color, fill, fontSize = 14.5) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.06 });
  slide.addText(title, { x: x + 0.25, y: y + 0.15, w: w - 0.5, h: 0.5, fontSize: 20, bold: true, color, margin: 0, isTextBox: true });
  slide.addText(lines.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < lines.length - 1 } })),
    { x: x + 0.2, y: y + 0.72, w: w - 0.4, h: h - 0.85, fontSize, color: C.text, valign: "top", paraSpaceAfter: 7, isTextBox: true });
}

function content(section, title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
}

const ownDone = v("own.present") === "igen";
const robust = v("sel.robust_deployed") === "igen";

// ================================================================ 1 title
pres.addSection({ title: "Bevezetés" });
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Bevezetés" });
  s.addText("Levélbetegség-felismerés fényképről", { placeholder: "title" });
  s.addText(`Telefonra szánt képosztályozó ${v("dq.n_classes")} osztályra\nBevezetés a gépi tanulásba labor · Óbudai Egyetem`, { placeholder: "body" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.35, y: 2.05, w: 5.5, h: 3.25, fill: { color: C.white }, line: { color: C.white }, rectRadius: 0.06 });
  img(s, "03b_healthy_vs_diseased.png", { x: 7.45, y: 2.15, w: 5.3, h: 3.05 });
  s.addNotes(`Jó napot kívánok! A féléves projektem egy levélbetegség-felismerő: egy levélről készült fotóból megmondja a növény faját és azt, hogy egészséges-e, vagy melyik betegség látszik rajta. Összesen ${v("dq.n_classes")} osztályt és ${v("dq.n_plants")} növényfajt ismer. A cél az volt, hogy a modell telefonon vagy beágyazott eszközön is elfusson, ezért a pontosság mellett a méret és a sebesség is számított. Végigmegyek a tárgy fejezetein: adatgyűjtés, adatfeldolgozás, modellek, teljesítményanalízis, becsomagolás, eszközteszt és alkalmazás, a végén pedig élőben megmutatom az alkalmazást. (kb. 40 mp)`);
}

// ================================================================ 2 goal + pipeline
{
  const s = content("Bevezetés", "Cél: diagnózis egyetlen fotóból, eszközön futó modellel",
    `A feladat képosztályozás: bemenet egy levélfotó, kimenet a három legvalószínűbb diagnózis megbízhatósággal. Az ábra a teljes folyamatot mutatja. Balról jobbra: a nyilvános Kaggle-adathalmaz és a saját fotók, utána az adatminőség ellenőrzése és a felosztás, az előfeldolgozás, majd három modellcsalád és a kiértékelés. Alul a becsomagolás TFLite és ONNX formátumba, a telepítés Streamlit alkalmazásként, Dockerben és Raspberry Pi szkriptként, végül a valós fotókon végzett teszt. Minden lépés egy make paranccsal újrafuttatható, és a jelentés minden száma a ténylegesen lefutott kód kimenetéből származik. (kb. 45 mp)`);
  img(s, "01_pipeline_diagram.png", { x: M, y: BODY_TOP, w: W - 2 * M, h: BODY_BOTTOM - BODY_TOP });
}

// ================================================================ 3 data
pres.addSection({ title: "Adatok" });
{
  const s = content("Adatok", `Az adat: ${v("dq.n_total")} laborfotó, ${v("dq.n_classes")} osztály, ${v("dq.n_plants")} növényfaj`,
    `A Kaggle New Plant Diseases adathalmazt használtam, amely a PlantVillage gyűjteményre épül. Letöltés után magam ellenőriztem a számokat: ${v("dq.n_train")} tanító és ${v("dq.n_valid")} validációs kép, ${v("dq.n_classes")} osztály, ${v("dq.n_plants")} faj, minden kép 256-szor 256-os. Sérült fájl ${v("dq.n_corrupted")} darab volt. Az osztályok kiegyensúlyozottak, de ezt offline augmentációval érték el: a fájlok ${v("dq.augmented_pct")} százaléka egy másik kép tükrözött vagy elforgatott másolata. A mintaképeken látszik, hogy ezek laborfotók: egyetlen levél, egyszínű háttér. Mindkét megfigyelésnek később nagy jelentősége lesz. (kb. 45 mp)`);
  stat(s, M, BODY_TOP + 0.1, 2.9, v("dq.n_total"), "kép (train + valid)");
  stat(s, M, BODY_TOP + 1.75, 2.9, `${v("dq.n_classes")} / ${v("dq.n_plants")}`, "osztály / növényfaj");
  stat(s, M, BODY_TOP + 3.4, 2.9, `${v("dq.augmented_pct")}%`, "offline augmentált másolat", C.amber, C.amberTint);
  img(s, "03a_sample_grid.png", { x: 3.9, y: BODY_TOP, w: W - 3.9 - M, h: BODY_BOTTOM - BODY_TOP });
}

// ================================================================ 4 leakage finding
{
  const s = content("Adatok", `A valid képek ${v("dq.leak_pct")}%-a a tanítóképek másolata`,
    `Ez a projekt legfontosabb adatminőségi megállapítása. A fájlnevek megőrzik a forráskép azonosítóját és az augmentáció típusát, például „180deg” vagy „flipTB”. Ebből kiderült, hogy a Kaggle validációs képek ${v("dq.leak_pct")} százalékának van tükrözött vagy elforgatott testvére a tanítóhalmazban. Perceptuális hash-sel, a fájlnevektől függetlenül is megerősítettem, és így olyan duplikátumokat is találtam, ahol ugyanaz a kép felcserélt színcsatornákkal, más néven szerepel. A külön teszt mappa ${v("dq.n_kaggle_test")} képéből ${v("dq.kaggle_test_near_dups_of_trainvalid")} szintén közel azonos egy tanítóképpel. Vagyis ha valaki a szokásos módon használja az adathalmazt, részben a tanítóképeken méri a modellt. (kb. 50 mp)`);
  stat(s, M, BODY_TOP + 0.1, 3.1, `${v("dq.leak_pct")}%`, "valid kép, amelynek testvére a train-ben van", C.red, C.redTint);
  stat(s, M, BODY_TOP + 1.75, 3.1, `${v("dq.kaggle_test_near_dups_of_trainvalid")} / ${v("dq.n_kaggle_test")}`, "„test” kép közel-duplikátum", C.red, C.redTint);
  stat(s, M, BODY_TOP + 3.4, 3.1, v("dq.n_corrupted"), "sérült fájl");
  img(s, "05b_near_duplicate_pairs.png", { x: 4.0, y: BODY_TOP, w: W - 4.0 - M, h: BODY_BOTTOM - BODY_TOP });
}

// ================================================================ 5 processing
{
  const s = content("Adatok", "Megoldás: csoportos felosztás és célzott augmentáció",
    `Két dolgot tettem. Először szivárgásmentes felosztást készítettem: az azonos forrásképből származó és a közel azonos képek egy csoportba kerülnek, és egy csoport csak az egyik oldalra kerülhet: tanító, validációs vagy teszt. Így ${v("dq.n_groups_strict")} csoport lett, a teszthalmaz ${v("split.safe_test")} kép. Másodszor kétféle augmentációt írtam. A standard tükröz, forgat és enyhén változtatja a fényerőt. A robusztus, terepi jellegű változat a képek felén kicseréli a hátteret egy színalapú levélmaszk segítségével, erősebben változtatja a színeket és elmos. Az ábrán balról jobbra az eredeti, az átméretezett és a normalizált kép, a maszk, majd az augmentált példák láthatók. A normalizálás a modell része, így az exportált modell ugyanazt a bemenetet várja. (kb. 55 mp)`);
  img(s, "06_preprocessing_augmentation.png", { x: M, y: BODY_TOP, w: W - 2 * M, h: 4.25 });
  bullets(s, [`Csoportos felosztás: ${v("split.safe_train")} tanító / ${v("split.safe_val")} validációs / ${v("split.safe_test")} tesztkép, közös forráskép nélkül`,
    "Normalizálás a modellen belül; robusztus augmentáció háttércserével a labor–terep különbség ellen"],
    { x: M, y: 5.85, w: W - 2 * M, h: 0.95 }, 15);
}

// ================================================================ 6 models
pres.addSection({ title: "Modellek és eredmények" });
{
  const s = content("Modellek és eredmények", "Három modellcsalád, saját aktivációval és veszteségfüggvénnyel",
    `Három megközelítést hasonlítottam össze. Az első egy klasszikus baseline: HOG textúra- és HSV színhisztogram-jellemzők, sklearn Pipeline-ban, RBF-kernelű SVM-mel. Érdekesség, hogy a színhisztogram egyedül ${v("abl.color")} százalékos validációs pontosságot ad, ami jelzi, hogy az adathalmazban a szín és a háttér sokat elárul. A második egy saját, nulláról tanított kis konvolúciós háló, amelyben az aktivációt, a Mish-t, és a veszteségfüggvényt, a focal loss-t kézzel írtam meg, és egységtesztekkel ellenőriztem. A harmadik a transfer learning: ImageNet-en előtanított MobileNetV2 és MobileNetV3-Small, két szakaszban finomhangolva. GPU nélkül, laptopon tanítottam, ezért osztályonként ${v("cfg.train_per_class")} képpel és ${v("cfg.img_size")} képpontos bemenettel dolgoztam. A kártyákon a szivárgásmentes teszten mért pontosság látható. (kb. 60 mp)`);
  const cw = (W - 2 * M - 0.8) / 3, cy = BODY_TOP - 0.05, ch = 2.55;
  const cards = [
    ["a) Klasszikus baseline", [`HOG + színhisztogram → SVM (sklearn Pipeline)`, `Csak szín: ${v("abl.color")}% validációs pontosság`], "m.baseline_safe.acc", C.grey, "ECEFF1"],
    ["b) Saját CNN nulláról", [`${v("m.cnn_safe.params")} paraméter, szeparálható konvolúciók`, "Kézzel írt Mish + focal loss, egységtesztekkel"], "m.cnn_safe.acc", C.amber, C.amberTint],
    ["c) Transfer learning", ["MobileNetV2 és MobileNetV3-Small (ImageNet)", "Fej tanítása, majd finomhangolás"], "m.mobilenetv2_safe.acc", C.green, C.tint],
  ];
  cards.forEach(([title, lines, key, color, fill], i) => {
    const x = M + i * (cw + 0.4);
    card(s, x, cy, cw, ch, title, lines, color === C.amber ? "9A6700" : color, fill);
    s.addText(`${v(key)}%`, { x, y: cy + ch - 0.85, w: cw, h: 0.75, fontSize: 34, bold: true, color: color === C.amber ? "9A6700" : color, align: "center", valign: "middle", margin: 0, isTextBox: true });
  });
  img(s, "08b_training_curves_standard.png", { x: M, y: cy + ch + 0.15, w: W - 2 * M, h: BODY_BOTTOM - (cy + ch + 0.15) });
}

// ================================================================ 7 comparison (native chart + table)
{
  const s = content("Modellek és eredmények", `A transfer learning nyer: ${v("m.mobilenetv2_safe.acc")}% pontosság ${v("m.mobilenetv2_safe.size")} MB-on`,
    `Ez a dia a fő összehasonlítás, mindenhol a szivárgásmentes teszthalmazon, ${v("best.n_test")} képen. A baseline ${v("m.baseline_safe.acc")} százalékot ér el, a saját CNN ${v("m.cnn_safe.acc")} százalékot, a MobileNetV3-Small ${v("m.mobilenetv3s_safe.acc")}, a MobileNetV2 pedig ${v("m.mobilenetv2_safe.acc")} százalékot. A makró-F1 gyakorlatilag ugyanezt mutatja, mert az osztályok kiegyensúlyozottak. A jobb oldali táblázat a telepítés szempontjait adja: a saját CNN a legkisebb, a MobileNetV3-Small a leggyorsabb, a MobileNetV2 a legpontosabb. Érdekes, hogy a kis saját CNN a tiszta teszten ilyen közel került – a laborfotók könnyű feladatot jelentenek, a különbség a terhelt körülmények között jön elő. A modellt nem pusztán pontosság alapján választottam: előre rögzítettem, hogy a legjobb makró-F1-től legfeljebb ${v("sel.f1_tol")} százalékponttal elmaradó modellek közül a leggyorsabb nyer. Ez alapján a kiválasztott modell: ${v("best.model")}. (kb. 55 mp)`);
  const models = ["baseline", "cnn", "mobilenetv3s", "mobilenetv2"];
  const labels = ["HOG+szín SVM", "Saját CNN", "MobileNetV3-Small", "MobileNetV2"];
  s.addChart(pres.charts.BAR, [
    { name: "Pontosság (%)", labels, values: models.map((m) => num(`m.${m}_safe.acc`)) },
    { name: "Makró-F1 (%)", labels, values: models.map((m) => num(`m.${m}_safe.f1`)) },
  ], {
    x: M, y: BODY_TOP, w: 7.1, h: BODY_BOTTOM - BODY_TOP, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: [C.green, C.amber], showLegend: true, legendPos: "b", legendFontSize: 13, legendFontFace: "+mn-lt", legendColor: C.text,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt", dataLabelColor: C.text, dataLabelFormatCode: "0.0",
    catAxisLabelFontSize: 13, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: C.text, valAxisLabelFontSize: 12, valAxisLabelFontFace: "+mn-lt",
    valAxisLabelColor: C.grey, valAxisMinVal: Math.max(0, Math.floor((Math.min(...models.map((m) => num(`m.${m}_safe.f1`))) - 10) / 10) * 10), valAxisMaxVal: 100, valGridLine: { color: "E0E0E0", size: 0.75 }, catGridLine: { style: "none" },
    showTitle: true, title: "Szivárgásmentes teszt", titleFontSize: 14, titleFontFace: "+mn-lt", titleColor: C.dark,
  });
  const head = (t) => ({ text: t, options: { bold: true, color: C.white, fill: { color: C.green }, align: "center", fontSize: 13 } });
  const cell = (t, bold = false) => ({ text: t, options: { align: "center", fontSize: 13, bold, color: C.text } });
  const rows = [[head("Modell"), head("Méret (MB)"), head("ms / kép"), head("Paraméter")]];
  models.forEach((m, i) => {
    const best = v("best.run").startsWith(m + "_");
    rows.push([{ text: labels[i], options: { fontSize: 13, bold: best, color: C.text } }, cell(v(`m.${m}_safe.size`), best), cell(v(`m.${m}_safe.lat`), best), cell(v(`m.${m}_safe.params`), best)]);
  });
  s.addTable(rows, { x: 8.0, y: BODY_TOP + 0.35, w: W - 8.0 - M, colW: [1.75, 0.95, 0.9, 1.13], rowH: 0.5, border: { type: "solid", color: "CFD8DC", pt: 0.75 }, fill: { color: C.white } });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.0, y: BODY_TOP + 3.2, w: W - 8.0 - M, h: 1.95, fill: { color: C.tint }, line: { color: C.tint }, rectRadius: 0.06 });
  s.addText([{ text: "Választási szabály", options: { bold: true, color: C.dark, breakLine: true } },
    { text: `A legjobb makró-F1-től ≤ ${v("sel.f1_tol")} százalékpontra lévő modellek közül a leggyorsabb. Kiválasztva: ${v("best.model")}.`, options: { color: C.text } }],
    { x: 8.2, y: BODY_TOP + 3.3, w: W - 8.4 - M, h: 1.75, fontSize: 14.5, valign: "top", margin: 0, isTextBox: true });
  s.addText("Késleltetés: 1 CPU-szál, TFLite (baseline: sklearn)", { x: 8.0, y: BODY_TOP + 2.9, w: W - 8.0 - M, h: 0.28, fontSize: 10.5, color: C.grey, margin: 0, isTextBox: true });
}

// ================================================================ 8 best model: confusion
{
  const s = content("Modellek és eredmények", `${v("best.model")}: a hibák kevés osztálypárra szűkülnek`,
    `A kiválasztott modell részletes eredménye: ${v("best.acc")} százalék pontosság, ${v("best.f1")} százalék makró-F1, a top-3 pontosság ${v("best.top3")} százalék – ezért mutat az alkalmazás három tippet. A tévesztési mátrix átlója erős. A leggyakoribb tévesztések: ${v("best.top_confusions")}. Ezek jellemzően ugyanannak a fajnak hasonló tünetű betegségei. A ${v("dq.n_classes")} osztályból ${v("best.n_classes_f1_above_95")} F1-értéke 95 százalék fölött van. A modell ${v("best.size")} megabájt TFLite formátumban, és egy képet ${v("best.lat")} ezredmásodperc alatt dolgoz fel egy processzorszálon. (kb. 45 mp)`);
  img(s, "10a_confusion_matrix.png", { x: M, y: BODY_TOP - 0.05, w: 6.3, h: BODY_BOTTOM - BODY_TOP + 0.05 });
  const sx = 7.2, sw = (W - sx - M - 0.3) / 2;
  stat(s, sx, BODY_TOP + 0.05, sw, `${v("best.acc")}%`, "pontosság");
  stat(s, sx + sw + 0.3, BODY_TOP + 0.05, sw, `${v("best.f1")}%`, "makró-F1");
  stat(s, sx, BODY_TOP + 1.7, sw, `${v("best.top3")}%`, "top-3 pontosság");
  stat(s, sx + sw + 0.3, BODY_TOP + 1.7, sw, `${v("best.size")} MB`, `${v("best.lat")} ms / kép (1 szál)`, C.blue, "E3F2FD");
  const conf = v("best.top_confusions").split("; ");
  const by = BODY_TOP + 3.35, bh = BODY_BOTTOM - by;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: sx, y: by, w: W - sx - M, h: bh, fill: { color: C.redTint }, line: { color: C.redTint }, rectRadius: 0.06 });
  s.addText([{ text: "Leggyakoribb tévesztések (valódi → jósolt)", options: { bold: true, color: C.red, breakLine: true } },
    ...conf.map((t, i) => ({ text: t, options: { bullet: true, color: C.text, breakLine: i < conf.length - 1 } }))],
    { x: sx + 0.2, y: by + 0.12, w: W - sx - M - 0.4, h: bh - 0.24, fontSize: 13, valign: "top", paraSpaceAfter: 4, margin: 0, isTextBox: true });
}

// ================================================================ 9 Grad-CAM
{
  const s = content("Modellek és eredmények", "Grad-CAM: a modell a levelet nézi, nem a hátteret",
    `A Grad-CAM megmutatja, mely képrészek alapján döntött a modell. A felső két sor helyes jóslatokat mutat, az alsó kettő a legmagabiztosabb hibákat. Mindkét esetben a meleg színek a levélre esnek, nem a háttérre vagy a kép szélére. Számszerűen is megmértem egy ${v("cam.n")} képes, kiegyensúlyozott mintán: a figyelem átlagosan ${v("cam.focus")} százaléka esik a levélre, miközben a levél a kép ${v("cam.mask_area")} százalékát fedi. A hibák tehát nem abból fakadnak, hogy a modell rossz helyre néz, hanem hasonló tünetek összetévesztéséből. Két korlátot érdemes kimondani: a térkép nagyon durva, mert az utolsó jellemzőtérkép csak négyszer négyes, és a levélmaszk heurisztikus. Ez a laborfotókra igaz; azt, hogy más háttér előtt mi történik, a terheléses teszt mutatja. (kb. 50 mp)`);
  img(s, "12_gradcam.png", { x: M, y: BODY_TOP - 0.1, w: 8.6, h: BODY_BOTTOM - BODY_TOP + 0.1 });
  stat(s, 9.6, BODY_TOP + 0.3, W - 9.6 - M, `${v("cam.focus")}%`, "a figyelem ekkora része esik a levélre");
  stat(s, 9.6, BODY_TOP + 2.0, W - 9.6 - M, `${v("cam.mask_area")}%`, "a levél területe a képen", C.grey, "ECEFF1");
  s.addText("Felül: helyes jóslatok. Alul: a legmagabiztosabb hibák.", { x: 9.6, y: BODY_TOP + 3.7, w: W - 9.6 - M, h: 0.9, fontSize: 14, color: C.grey, valign: "top", margin: 0, isTextBox: true });
}

// ================================================================ 10 leakage effect
pres.addSection({ title: "Kritikus vizsgálatok" });
{
  const s = content("Kritikus vizsgálatok", "Szivárgott tesztképeken kisebb a hiba: a valid nem független",
    `Megmértem, mennyit számít a szivárgás. Ugyanazokat a modelleket, ugyanakkora tanítóhalmazzal az eredeti Kaggle-felosztáson is betanítottam. A bal oldali ábra a teljes teszthibát mutatja a két protokoll szerint: itt alig van különbség, például a saját CNN-nél ${v("leak.cnn.err_orig")} és ${v("leak.cnn.err_safe")} százalék. Ennek oka, hogy a kis tanítóhalmaz miatt a tesztképeknek csak ${v("split.original_leak_subset_pct")} százaléka szivárgott ténylegesen. A jobb oldali ábra a lényeg: ugyanazon a modellen belül külön mértem azokat a tesztképeket, amelyeknek van másolata a tanítóhalmazban, és azokat, amelyeknek nincs, azonos osztályösszetétel mellett. A saját CNN hibája ${v("leak.cnn.err_leaked")} százalék a másolatos és ${v("leak.cnn.err_clean")} százalék a másolat nélküli képeken; a baseline-nál ${v("leak.baseline.err_leaked")} és ${v("leak.baseline.err_clean")} százalék. A teljes adaton a valid képek ${v("split.original_leak_full_pct")} százaléka lenne érintett, ott a torzítás nagyobb. A tanulság: a Kaggle valid nem független teszt. (kb. 60 mp)`);
  img(s, "13_leakage_safe_vs_original.png", { x: M, y: BODY_TOP, w: W - 2 * M, h: 4.55 });
  bullets(s, [`A tesztképeknek itt csak ${v("split.original_leak_subset_pct")}%-a szivárgott (kis tanítóhalmaz); a teljes train-nel ${v("split.original_leak_full_pct")}% lenne – a torzítás ott nagyobb`],
    { x: M, y: 6.1, w: W - 2 * M, h: 0.6 }, 15);
}

// ================================================================ 11 domain gap
{
  const s = content("Kritikus vizsgálatok", "A valódi próba a terepi fotó: ott romlik a pontosság",
    ownDone
      ? `A PlantVillage képei laborfotók, ezért a valós fotókon domain gap várható. Saját fotókon is megmértem: ${v("own.n")} kép, ${v("own.n_classes")} osztály, a top-1 pontosság ${v("own.acc")} százalék a teszten mért ${v("best.acc")} százalékkal szemben, a top-3 ${v("own.top3")} százalék. A bal oldali ábra egy kontrollált terheléses teszt: a tesztképeket sötétítettem, világosítottam, elmostam, és a levelet zsúfolt háttérre helyeztem. A standard modell átlagos pontossága így ${v("stress.mean_standard")} százalék, a robusztus augmentációval tanítotté ${v("stress.mean_robust")} százalék. A célzott augmentáció tehát segít, de a különbséget nem tünteti el. (kb. 50 mp)`
      : `A PlantVillage képei laborfotók, ezért a valós fotókon domain gap várható. Őszintén: saját fotós mérésem még nincs, a kiértékelő kód készen áll, a jobb oldali panel a fotók hozzáadása után töltődik ki. Addig egy kontrollált terheléses teszttel közelítettem a jelenséget: a tesztképeket sötétítettem, világosítottam, meleg fényűre színeztem, elmostam, kicsinyítve a szélre toltam, és a levelet zsúfolt háttérre helyeztem. A standard augmentációval tanított modell átlagos pontossága így ${v("stress.mean_standard")} százalék, a legrosszabb esetben ${v("stress.min_standard")} százalék. A robusztus augmentációval tanított változaté ${v("stress.mean_robust")} százalék, a legrosszabb esetben ${v("stress.min_robust")} százalék; ennek ára, hogy a tiszta teszten ${v("m.mobilenetv2_safe_robust.acc")} százalékot ér el a ${v("m.mobilenetv2_safe.acc")} helyett, ezért az előre rögzített szabály szerint a standard modellt telepítettem. Ez közelítés, nem valós fotó: a valódi különbséget csak a saját képek mutatják meg, és azok alapján érdemes újra dönteni. (kb. 60 mp)`);
  img(s, "14_domain_gap.png", { x: M, y: BODY_TOP - 0.1, w: W - 2 * M, h: 3.75 });
  const sw = (W - 2 * M - 0.6) / 3, sy = 5.5;
  stat(s, M, sy - 0.15, sw, `${v("stress.mean_standard")}%`, "standard augmentáció: átlag a terhelt esetekben", "9A6700", C.amberTint);
  stat(s, M + sw + 0.3, sy - 0.15, sw, `${v("stress.mean_robust")}%`, "robusztus augmentáció: átlag a terhelt esetekben");
  stat(s, M + 2 * (sw + 0.3), sy - 0.15, sw, ownDone ? `${v("own.acc")}%` : "n. a.", ownDone ? `saját fotók (n = ${v("own.n")})` : "saját fotók: még nincs mérés", C.red, C.redTint);
}

// ================================================================ 12 export
pres.addSection({ title: "Telepítés" });
{
  const s = content("Telepítés", "Az exportált modell ugyanazt adja, mint az eredeti",
    `A kiválasztott modellt TFLite és ONNX formátumba exportáltam, és nem csak elmentettem, hanem ellenőriztem is: ${v("exp.n")} tesztképen összehasonlítottam a kimenetét a Keras-modellével. A float32 TFLite top-1 egyezése ${v("exp.tfl_float32.agree")} százalék, a legnagyobb valószínűség-eltérés ${v("exp.tfl_float32.maxdiff")}; az ONNX-é ${v("exp.onnx.agree")} százalék. A float16 változat fele akkora, ${v("exp.tfl_fp16.size")} megabájt, ${v("exp.tfl_fp16.agree")} százalékos egyezéssel. A teljesen kvantált int8 változat egyezése ${v("exp.tfl_int8.agree")} százalék, ezért az alapértelmezés a float32. A modell egy processzorszálon ${v("exp.tfl_float32.lat")} ezredmásodperc alatt fut le. Exportálás előtt hőmérséklet-skálázással kalibráltam a megbízhatósági értékeket: a kalibrációs hiba ${v("cal.ece_before")} százalékról ${v("cal.ece_after")} százalékra változott. Raspberry Pi-re kész szkript van, de valódi hardveren nem tudtam kipróbálni. (kb. 60 mp)`);
  img(s, "15_export_verification.png", { x: M, y: BODY_TOP - 0.1, w: W - 2 * M, h: 3.75 });
  const sw = (W - 2 * M - 0.9) / 4, sy = 5.35;
  stat(s, M, sy, sw, `${v("exp.tfl_float32.agree")}%`, "top-1 egyezés (TFLite float32)");
  stat(s, M + (sw + 0.3), sy, sw, `${v("exp.tfl_float32.size")} MB`, `float16: ${v("exp.tfl_fp16.size")} MB`, C.blue, "E3F2FD");
  stat(s, M + 2 * (sw + 0.3), sy, sw, `${v("exp.tfl_float32.lat")} ms`, "kép / 1 CPU-szál", C.blue, "E3F2FD");
  stat(s, M + 3 * (sw + 0.3), sy, sw, `${v("cal.ece_after")}%`, `kalibrációs hiba (előtte ${v("cal.ece_before")}%)`, "9A6700", C.amberTint);
}

// ================================================================ 13 app
{
  const s = content("Telepítés", "Alkalmazás: fotóból top-3 diagnózis és figyelmeztetés",
    `Az alkalmazás Streamlitben készült, magyar és angol felülettel. Fel lehet tölteni egy fotót, lehet a kamerával fényképezni, vagy példaképet választani. A bal oldali képernyőképen egy magabiztos, helyes jóslat látszik: a három legvalószínűbb diagnózis százalékkal, alatta a betegség rövid leírása és a teendők. A jobb oldalon egy bizonytalan eset: ha a legjobb tipp valószínűsége ${v("cfg.threshold")} alatt van, sárga figyelmeztetés jelenik meg. A teszten ez a képek ${v("conf.flagged_pct")} százalékát érinti; ezeken a pontosság ${v("conf.acc_flagged")} százalék, a többin ${v("conf.acc_not_flagged")} százalék, tehát a figyelmeztetés valódi információt hordoz. Az alkalmazás az exportált TFLite-modellt futtatja, TensorFlow nélkül, és Docker-konténerben is indítható. A képernyőképek a futó alkalmazásról készültek. (kb. 50 mp)`);
  const bw = (W - 2 * M - 0.4) / 2;
  img(s, "16a_app_high_confidence.png", { x: M, y: BODY_TOP, w: bw, h: BODY_BOTTOM - BODY_TOP - 0.45 });
  img(s, "16b_app_low_confidence.png", { x: M + bw + 0.4, y: BODY_TOP, w: bw, h: BODY_BOTTOM - BODY_TOP - 0.45 });
  s.addText("Magabiztos, helyes jóslat", { x: M, y: BODY_BOTTOM - 0.4, w: bw, h: 0.35, fontSize: 14, bold: true, color: C.green, align: "center", margin: 0, isTextBox: true });
  s.addText("Bizonytalan eset figyelmeztetéssel", { x: M + bw + 0.4, y: BODY_BOTTOM - 0.4, w: bw, h: 0.35, fontSize: 14, bold: true, color: "9A6700", align: "center", margin: 0, isTextBox: true });
}

// ================================================================ 14 limits & lessons
pres.addSection({ title: "Összegzés" });
{
  const s = content("Összegzés", "Korlátok és tanulságok: előbb az adat, aztán a modell",
    `Összefoglalva. A korlátok: GPU hiányában csökkentett léptékben tanítottam, osztályonként ${v("cfg.train_per_class")} képpel. A szivárgásmentes felosztás sem tökéletes, mert ugyanarról a levélről több különböző fotó is készülhetett. A modell laborfotókon tanult, a valós pontosság mérése a saját fotókon múlik. Nem tudtam kipróbálni valódi Raspberry Pi-n és telefonon. A tanulságok: az adat alapos ellenőrzése nélkül ${v("dq.leak_pct")} százalékban szivárgó validáción mértem volna. A gyanúsan magas pontosságnak érdemes utánajárni. A transfer learning kevés adaton is jól működik. A modellválasztás a céleszköztől függ. És az exportált modellt mindig mérni kell, nem elég elmenteni. (kb. 50 mp)`);
  const cw = (W - 2 * M - 0.4) / 2, ch = BODY_BOTTOM - BODY_TOP - 0.1;
  card(s, M, BODY_TOP, cw, ch, "Korlátok", [
    `Csökkentett lépték: ${v("cfg.train_per_class")} kép/osztály, ${v("cfg.img_size")} px, GPU nélkül`,
    "A csoportos felosztás sem tökéletes: ugyanarról a levélről több fotó is lehet",
    ownDone ? `Saját fotókon ${v("own.acc")}% (n = ${v("own.n")}) – a domain gap valós` : "Laborfotók: a valós pontosság saját fotók nélkül ismeretlen",
    "Zárt osztálykészlet: nem levélre is diagnózist ad",
    "Nincs ellenőrizve: Raspberry Pi hardver, mobilalkalmazás",
  ], C.red, C.redTint, 17);
  card(s, M + cw + 0.4, BODY_TOP, cw, ch, "Tanulságok", [
    `Adatellenőrzés: ${v("dq.leak_pct")}% szivárgás és színcsatorna-cserés duplikátumok`,
    `A magas pontosság gyanús: a színhisztogram egyedül ${v("abl.color")}%`,
    `MobileNetV2 ${v("m.mobilenetv2_safe.acc")}% – de a ${v("m.cnn_safe.size")} MB-os saját CNN is ${v("m.cnn_safe.acc")}%: a laborfotó könnyű feladat`,
    "Modellválasztás előre rögzített szabállyal: pontosság + késleltetés",
    "Az exportot mérni kell: egyezés, méret, késleltetés",
  ], C.dark, C.tint, 17);
}

// ================================================================ 15 live demo
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Összegzés" });
  s.addText("Élő demó", { placeholder: "title" });
  s.addText("http://localhost:8501", { placeholder: "body" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.4, y: 1.2, w: 5.3, h: 5.1, fill: { color: C.white }, line: { color: C.white }, rectRadius: 0.08 });
  const steps = ["Indítás: make app (vagy docker compose up -d)", "Példakép: beteg levél → top-3 diagnózis és teendők", "Saját fotó feltöltése természetes háttérrel",
    "„Nem levél” kép → bizonytalansági figyelmeztetés", "Tartalék: képernyőképek, edge/raspberry_pi_infer.py"];
  steps.forEach((t, i) => {
    const y = 1.5 + i * 0.93;
    s.addShape(pres.shapes.OVAL, { x: 7.7, y, w: 0.55, h: 0.55, fill: { color: C.green }, line: { color: C.green } });
    s.addText(String(i + 1), { x: 7.7, y, w: 0.55, h: 0.55, fontSize: 18, bold: true, color: C.white, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(t, { x: 8.45, y: y - 0.1, w: 4.05, h: 0.75, fontSize: 15.5, color: C.text, valign: "middle", margin: 0, isTextBox: true });
  });
  s.addNotes(`Most élőben megmutatom az alkalmazást. Az alkalmazás helyben fut, hálózat nem kell hozzá. Először egy példaképet választok: egy beteg levelet, amelyre top-3 diagnózist, leírást és teendőket kapunk. Utána feltöltök egy saját fotót természetes háttérrel – ez a nehezebb eset, itt látszik a domain gap. Végül egy nem levelet ábrázoló képet mutatok: a modell erre is mond valamit, de megjelenik a bizonytalansági figyelmeztetés. Ha bármi nem indulna el, a korábbi dián lévő képernyőképek és a parancssoros szkript a tartalék. Köszönöm a figyelmet, várom a kérdéseket! (kb. 40 mp + demó)`);
}

(async () => {
  await pres.writeFile({ fileName: outPath });
  // Optional: write the palette into the theme part (PowerPoint's colour picker then offers the deck colours).
  if (process.env.PPTX_APPLY_THEME_JS && fs.existsSync(process.env.PPTX_APPLY_THEME_JS)) {
    const { applyTheme } = require(process.env.PPTX_APPLY_THEME_JS);
    await applyTheme(outPath, THEME);
  }
  console.log(`[slides] wrote ${outPath} (${pres.slides.length} slides)`);
})();
