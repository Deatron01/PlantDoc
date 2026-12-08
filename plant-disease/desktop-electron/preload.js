const { contextBridge, ipcRenderer, webUtils } = require("electron");

contextBridge.exposeInMainWorld("plantdoc", {
  init: () => ipcRenderer.invoke("init"),
  predict: (pixels) => ipcRenderer.invoke("predict", pixels),
  readFile: (p) => ipcRenderer.invoke("read-file", p),
  openDialog: () => ipcRenderer.invoke("open-dialog"),
  pathForFile: (f) => webUtils.getPathForFile(f),
  selftestFiles: () => ipcRenderer.invoke("selftest-files"),
  selftestDone: (r) => ipcRenderer.invoke("selftest-done", r),
});
