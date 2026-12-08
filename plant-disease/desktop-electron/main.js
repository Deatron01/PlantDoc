// PlantDoc asztali alkalmazás - fő folyamat.
// A modell (ONNX) itt fut onnxruntime-node-dal; a felület a renderer/ mappában van.
// Indítás: npm start   ·   Önteszt: npm run selftest -- <képmappa> <kimenet.json>
const { app, BrowserWindow, ipcMain, dialog, Menu } = require("electron");
const fs = require("fs");
const path = require("path");
const ort = require("onnxruntime-node");

// Fejlesztéskor a plant-disease mappából olvas, csomagolva a resources mappából.
const RES = app.isPackaged ? process.resourcesPath : path.join(__dirname, "..");
const readJson = (p) => JSON.parse(fs.readFileSync(path.join(RES, p), "utf8"));
const IMG_EXT = new Set([".jpg", ".jpeg", ".png", ".webp", ".bmp"]);

let session;
let inputName;
let imgSize = 128;

async function loadModel() {
  session = await ort.InferenceSession.create(path.join(RES, "models", "plant_disease.onnx"), {
    intraOpNumThreads: 2,
    executionProviders: ["cpu"],
  });
  inputName = session.inputNames[0];
}

function listImages(dir) {
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir)
    .filter((f) => IMG_EXT.has(path.extname(f).toLowerCase()))
    .sort((a, b) => a.localeCompare(b, "hu"))
    .map((f) => path.join(dir, f));
}

ipcMain.handle("init", () => {
  const card = readJson("models/model_card.json");
  imgSize = card.img_size || 128;
  return {
    labels: readJson("models/labels.json").class_names,
    info: readJson("app/disease_info.json"),
    card,
    modelFile: "plant_disease.onnx",
    modelMB: fs.statSync(path.join(RES, "models", "plant_disease.onnx")).size / 1e6,
    examples: listImages(path.join(RES, "app", "examples")),
  };
});

ipcMain.handle("predict", async (_e, pixels) => {
  const data = pixels instanceof Float32Array ? pixels : new Float32Array(pixels);
  const t0 = process.hrtime.bigint();
  const out = await session.run({ [inputName]: new ort.Tensor("float32", data, [1, imgSize, imgSize, 3]) });
  const ms = Number(process.hrtime.bigint() - t0) / 1e6;
  return { probs: Array.from(out[session.outputNames[0]].data), ms };
});

ipcMain.handle("read-file", (_e, p) => fs.readFileSync(p));

ipcMain.handle("open-dialog", async (e) => {
  const r = await dialog.showOpenDialog(BrowserWindow.fromWebContents(e.sender), {
    title: "Levélfotó kiválasztása",
    properties: ["openFile"],
    filters: [{ name: "Képek", extensions: ["jpg", "jpeg", "png", "webp", "bmp"] }],
  });
  return r.canceled ? null : r.filePaths[0];
});

// Önteszt: a renderer végigmegy egy mappa képein, az eredményt JSON-ba írjuk és kilépünk.
const stIdx = process.argv.indexOf("--selftest");
const selftest = stIdx >= 0 ? { dir: process.argv[stIdx + 1], out: process.argv[stIdx + 2] } : null;
ipcMain.handle("selftest-files", () => (selftest ? listImages(selftest.dir) : null));
ipcMain.handle("selftest-done", (_e, results) => {
  fs.writeFileSync(selftest.out, JSON.stringify(results, null, 1), "utf8");
  app.quit();
});

function createWindow() {
  const win = new BrowserWindow({
    width: 1280,
    height: 860,
    minWidth: 980,
    minHeight: 680,
    title: "PlantDoc",
    backgroundColor: "#f4f7f5",
    show: !selftest,
    webPreferences: { preload: path.join(__dirname, "preload.js"), contextIsolation: true, nodeIntegration: false },
  });
  win.loadFile(path.join(__dirname, "renderer", "index.html"));
}

Menu.setApplicationMenu(null);
app.whenReady().then(async () => {
  await loadModel();
  createWindow();
});
app.on("window-all-closed", () => app.quit());
