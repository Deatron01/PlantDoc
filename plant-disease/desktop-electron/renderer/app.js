// PlantDoc felület: kép betöltése -> 128x128 RGB (középső négyzet, átméretezés) -> modell (fő folyamat) -> eredmény.
const TEXT = {
  hu: {
    title: "🌿 Levélbetegség-felismerő",
    subtitle: "Tölts be egy fotót egy növény leveléről, vagy készíts képet a kamerával. A modell 14 növényfaj 38 állapotát (egészséges / beteg) ismeri.",
    upload: "📁 Feltöltés", camera: "📷 Kamera", examples: "🖼️ Példaképek",
    drop: "Húzz ide egy levélfotót (JPG, PNG, WEBP, BMP), vagy válassz fájlt.", pick: "Fájl kiválasztása",
    cam_start: "Kamera bekapcsolása", cam_shot: "Fotó készítése",
    input: "Bemeneti kép", model_input: "Amit a modell lát", result: "Eredmény", top3: "Top-3 becslés",
    healthy: "Egészségesnek tűnik", diseased: "Betegség gyanúja", about: "A betegségről", care: "Teendők",
    low_conf: "⚠️ <b>Bizonytalan becslés.</b> A modell nem elég magabiztos ({conf}, különbség a második tipphez: {margin}). Készíts új képet: egyetlen levél, közelről, egyenletes fényben, lehetőleg semleges háttér előtt – és kezeld fenntartással az eredményt.",
    disclaimer: "Oktatási célú demó. A modell laborkörülmények között készült fotókon (PlantVillage) tanult, terepi fotókon pontatlanabb lehet. Nem helyettesíti a növényvédelmi szakember véleményét.",
    settings: "Beállítások", language: "Nyelv", threshold: "Bizonytalansági küszöb (top-1 valószínűség)",
    model: "Modell", latency: "Következtetési idő", wait: "Válassz vagy készíts egy képet a kezdéshez.",
    runtime: "futtató", input_size: "bemenet", n_classes: "osztály", offline: "internet nélkül, a gépen fut",
    not_leaf: "Tipp: a modell mindig a 38 osztály egyikét adja vissza – nem levelet ábrázoló képre is. Ilyenkor a figyelmeztetés segít.",
    cam_error: "A kamera nem érhető el ezen a gépen.", load_error: "Ezt a képet nem sikerült megnyitni.",
  },
  en: {
    title: "🌿 Leaf disease classifier",
    subtitle: "Load a photo of a plant leaf or take one with the camera. The model knows 38 conditions (healthy / diseased) of 14 plant species.",
    upload: "📁 Upload", camera: "📷 Camera", examples: "🖼️ Examples",
    drop: "Drop a leaf photo here (JPG, PNG, WEBP, BMP), or choose a file.", pick: "Choose file",
    cam_start: "Turn camera on", cam_shot: "Take photo",
    input: "Input image", model_input: "What the model sees", result: "Result", top3: "Top-3 predictions",
    healthy: "Looks healthy", diseased: "Disease suspected", about: "About the disease", care: "What to do",
    low_conf: "⚠️ <b>Low confidence.</b> The model is not sure ({conf}, margin to the second guess: {margin}). Retake the photo: one leaf, close up, even light, plain background if possible – and treat the result with caution.",
    disclaimer: "Educational demo. The model was trained on lab-style photos (PlantVillage) and is less accurate on field photos. It does not replace advice from a plant-protection professional.",
    settings: "Settings", language: "Language", threshold: "Low-confidence threshold (top-1 probability)",
    model: "Model", latency: "Inference time", wait: "Choose or take a picture to start.",
    runtime: "runtime", input_size: "input", n_classes: "classes", offline: "runs offline on this computer",
    not_leaf: "Note: the model always answers with one of the 38 classes – even for images that are not leaves. The warning helps in that case.",
    cam_error: "No camera is available on this computer.", load_error: "This image could not be opened.",
  },
};

const $ = (id) => document.getElementById(id);
const state = { lang: "hu", meta: null, last: null, stream: null };
const t = (k) => TEXT[state.lang][k];
const pct = (x, d = 1) =>
  (x * 100).toLocaleString(state.lang === "hu" ? "hu-HU" : "en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) + "%";
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---- előfeldolgozás: EXIF-forgatás, középső négyzet, átméretezés img_size-ra, RGB 0..255 ----
// Az átméretezés a Pillow BILINEAR algoritmusa (Resample.c), hogy ugyanazt kapjuk, mint a Python-app:
// szétválasztott vízszintes + függőleges lépés, kicsinyítéskor kiszélesített háromszögszűrő, 22 bites fixpontos súlyok,
// minden lépés után 8 bitre kerekítve.
const PREC = 22;
function coeffs(inSize, outSize) {
  const scale = inSize / outSize;
  const fscale = Math.max(scale, 1);
  const support = 1 * fscale;
  const list = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const w = [];
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const d = Math.abs((x + xmin - center + 0.5) / fscale);
      const v = d < 1 ? 1 - d : 0;
      w.push(v);
      ww += v;
    }
    list.push({ xmin, k: w.map((v) => Math.trunc((ww ? v / ww : 0) * (1 << PREC) + 0.5)) });
  }
  return list;
}
const clip8 = (ss) => Math.min(255, Math.max(0, Math.floor(ss / (1 << PREC))));
function resampleBilinear(src, side, size) {
  // src: RGBA side x side -> RGB size x size (Float32, 0..255)
  const cf = coeffs(side, size);
  const half = 1 << (PREC - 1);
  const tmp = new Uint8ClampedArray(side * size * 3); // vízszintes lépés: side sor, size oszlop
  for (let y = 0; y < side; y++) {
    const row = y * side * 4;
    for (let xx = 0; xx < size; xx++) {
      const { xmin, k } = cf[xx];
      let r = half, g = half, b = half;
      for (let x = 0; x < k.length; x++) {
        const i = row + (x + xmin) * 4;
        r += src[i] * k[x];
        g += src[i + 1] * k[x];
        b += src[i + 2] * k[x];
      }
      const o = (y * size + xx) * 3;
      tmp[o] = clip8(r);
      tmp[o + 1] = clip8(g);
      tmp[o + 2] = clip8(b);
    }
  }
  const out = new Float32Array(size * size * 3); // függőleges lépés
  for (let yy = 0; yy < size; yy++) {
    const { xmin, k } = cf[yy];
    for (let xx = 0; xx < size; xx++) {
      let r = half, g = half, b = half;
      for (let y = 0; y < k.length; y++) {
        const i = ((y + xmin) * size + xx) * 3;
        r += tmp[i] * k[y];
        g += tmp[i + 1] * k[y];
        b += tmp[i + 2] * k[y];
      }
      const o = (yy * size + xx) * 3;
      out[o] = clip8(r);
      out[o + 1] = clip8(g);
      out[o + 2] = clip8(b);
    }
  }
  return out;
}

async function toPixels(blob) {
  const size = state.meta.card.img_size || 128;
  const bmp = await createImageBitmap(blob, { imageOrientation: "from-image", colorSpaceConversion: "none" });
  const side = Math.min(bmp.width, bmp.height);
  const sx = Math.floor((bmp.width - side) / 2);
  const sy = Math.floor((bmp.height - side) / 2);
  const work = new OffscreenCanvas(side, side);
  const wctx = work.getContext("2d", { willReadFrequently: true });
  wctx.drawImage(bmp, sx, sy, side, side, 0, 0, side, side); // csak vágás, nincs skálázás
  bmp.close();
  const pixels = resampleBilinear(wctx.getImageData(0, 0, side, side).data, side, size);
  // "Amit a modell lát" előnézet
  const c = $("seen");
  c.width = c.height = size;
  const img = new ImageData(size, size);
  for (let i = 0, j = 0; j < pixels.length; i += 4, j += 3) {
    img.data[i] = pixels[j];
    img.data[i + 1] = pixels[j + 1];
    img.data[i + 2] = pixels[j + 2];
    img.data[i + 3] = 255;
  }
  c.getContext("2d").putImageData(img, 0, 0);
  return pixels;
}

async function classify(blob) {
  const pixels = await toPixels(blob);
  const { probs, ms } = await window.plantdoc.predict(pixels);
  const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  return { top: order.map(([p, i]) => [state.meta.labels[i], p]), ms };
}

// ---- megjelenítés ----
function render() {
  if (!state.last) return;
  const { url, top, ms } = state.last;
  const info = state.meta.info;
  const [best, conf] = top[0];
  const margin = conf - top[1][1];
  const entry = info[best][state.lang];
  const healthy = best.endsWith("___healthy");
  $("inputImg").src = url;
  const size = state.meta.card.img_size || 128;
  $("seenCap").textContent = `${t("model_input")}: ${size}×${size} px · ${t("latency")}: ${ms.toFixed(0)} ms`;
  const v = $("verdict");
  v.className = "verdict " + (healthy ? "ok" : "bad");
  v.innerHTML = `<b>${esc(entry.name)} · ${pct(conf)}</b>${t(healthy ? "healthy" : "diseased")}`;
  const thr = parseFloat($("thr").value);
  const marginThr = state.meta.card.low_margin_threshold ?? 0.15;
  const w = $("warn");
  if (conf < thr || margin < marginThr) {
    w.innerHTML = t("low_conf").replace("{conf}", pct(conf, 0)).replace("{margin}", pct(margin, 0));
    w.classList.remove("hidden");
  } else w.classList.add("hidden");
  $("top3").innerHTML = top
    .map(([lab, p], k) => `<div class="bar${k === 0 ? " first" : ""}"><div class="lbl"><span>${esc(info[lab][state.lang].name)}</span><span>${pct(p)}</span></div>
      <div class="track"><div class="fill" style="width:${Math.max(0.5, p * 100)}%"></div></div></div>`)
    .join("");
  $("about").textContent = entry.info;
  $("care").textContent = entry.care;
  $("result").classList.remove("hidden");
  $("waiting").classList.add("hidden");
}

async function show(blob) {
  try {
    const r = await classify(blob);
    if (state.last?.url) URL.revokeObjectURL(state.last.url);
    state.last = { url: URL.createObjectURL(blob), ...r };
    render();
  } catch (e) {
    console.error(e);
    alert(t("load_error"));
  }
}

async function showPath(p) {
  const buf = await window.plantdoc.readFile(p);
  await show(new Blob([buf]));
}

function applyLang() {
  document.documentElement.lang = state.lang;
  document.querySelectorAll("[data-t]").forEach((el) => (el.textContent = t(el.dataset.t)));
  document.querySelectorAll("#lang button").forEach((b) => b.classList.toggle("on", b.dataset.lang === state.lang));
  const m = state.meta;
  const arch = { mobilenetv2: "MobileNetV2", mobilenetv3s: "MobileNetV3-Small", cnn: "Custom CNN" }[m.card.architecture] || "?";
  const size = m.card.img_size || 128;
  $("facts").innerHTML =
    `<li><b>${arch}</b> (${m.modelFile}, ${m.modelMB.toFixed(1)} MB)</li>` +
    `<li>${t("runtime")}: onnxruntime</li><li>${t("input_size")}: ${size}×${size} RGB</li>` +
    `<li>${m.labels.length} ${t("n_classes")}</li><li>${t("offline")}</li>`;
  render();
}

// ---- kamera ----
async function camStart() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
    $("video").srcObject = state.stream;
    $("camShot").classList.remove("hidden");
  } catch {
    alert(t("cam_error"));
  }
}
function camStop() {
  state.stream?.getTracks().forEach((tr) => tr.stop());
  state.stream = null;
  $("camShot").classList.add("hidden");
}
function camShot() {
  const v = $("video");
  const c = document.createElement("canvas");
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob((b) => b && show(b), "image/jpeg", 0.95);
}

// ---- önteszt (npm run selftest -- <mappa> <kimenet.json>) ----
async function selftest(files) {
  const results = [];
  for (const f of files) {
    const buf = await window.plantdoc.readFile(f);
    const r = await classify(new Blob([buf]));
    results.push({ file: f.split(/[\\/]/).pop(), top: r.top, ms: r.ms });
  }
  await window.plantdoc.selftestDone(results);
}

async function main() {
  state.meta = await window.plantdoc.init();
  const st = await window.plantdoc.selftestFiles();
  if (st) return selftest(st);

  const thr = $("thr");
  thr.value = state.meta.card.low_confidence_threshold ?? 0.6;
  $("thrVal").textContent = Number(thr.value).toFixed(2);
  thr.addEventListener("input", () => {
    $("thrVal").textContent = Number(thr.value).toFixed(2);
    render();
  });
  document.querySelectorAll("#lang button").forEach((b) =>
    b.addEventListener("click", () => {
      state.lang = b.dataset.lang;
      applyLang();
    })
  );
  document.querySelectorAll("#tabs button").forEach((b) =>
    b.addEventListener("click", () => {
      document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
      ["upload", "camera", "examples"].forEach((n) => $("panel-" + n).classList.toggle("hidden", n !== b.dataset.tab));
      if (b.dataset.tab !== "camera") camStop();
    })
  );

  $("pick").addEventListener("click", async () => {
    const p = await window.plantdoc.openDialog();
    if (p) showPath(p);
  });
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => (e.preventDefault(), drop.classList.add("over"))));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    const f = e.dataTransfer.files[0];
    if (f) show(f);
  });
  // az egész ablakra húzott képet is elfogadjuk
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => {
    e.preventDefault();
    const f = e.dataTransfer?.files?.[0];
    if (f && !drop.contains(e.target)) show(f);
  });

  $("camStart").addEventListener("click", camStart);
  $("camShot").addEventListener("click", camShot);

  const grid = $("examples");
  for (const p of state.meta.examples) {
    const name = p.split(/[\\/]/).pop();
    const btn = document.createElement("button");
    const img = document.createElement("img");
    img.src = URL.createObjectURL(new Blob([await window.plantdoc.readFile(p)]));
    const cap = document.createElement("span");
    cap.textContent = name.replace(/\.[^.]+$/, "").replace(/_/g, " ");
    btn.append(img, cap);
    btn.addEventListener("click", () => showPath(p));
    grid.append(btn);
  }
  applyLang();
}

main();
