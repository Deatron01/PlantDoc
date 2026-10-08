"""Collect every number quoted in the report / slides / README from the saved metric files.

`collect(cfg)` returns a flat dict {key: formatted string}; the report template only contains
`{{key}}` placeholders, so no figure in the text can drift away from the result files.
Numbers are formatted the Hungarian way (decimal comma) unless the key ends with `_en`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .utils import MODEL_LABELS, load_json, pretty_class

HU_CLASS_PLANT = {"Apple": "alma", "Blueberry": "áfonya", "Cherry (including sour)": "cseresznye/meggy", "Corn (maize)": "kukorica",
                  "Grape": "szőlő", "Orange": "narancs", "Peach": "őszibarack", "Pepper bell": "paprika", "Potato": "burgonya",
                  "Raspberry": "málna", "Soybean": "szója", "Squash": "tök", "Strawberry": "szamóca", "Tomato": "paradicsom"}
MODEL_HU = {"baseline": "HOG+szín SVM", "cnn": "Saját CNN", "mobilenetv2": "MobileNetV2", "mobilenetv3s": "MobileNetV3-Small"}
STRESS_HU = {"clean": "eredeti teszt", "dark": "sötétebb", "bright": "világosabb", "warm_light": "meleg fény", "blur": "életlen",
             "small_offcentre": "kicsi, nem középen", "background_clutter": "zsúfolt háttér", "combined": "kombinált"}


def hu(x: float, nd: int = 1) -> str:
    """12.345 -> '12,3' (Hungarian decimal comma)."""
    return f"{x:.{nd}f}".replace(".", ",")


def pct(x: float, nd: int = 1) -> str:
    return hu(100 * x, nd)


def thousands(n: float) -> str:
    return f"{int(round(n)):,}".replace(",", " ")


def _dot(x: str) -> str:
    return x.replace(",", ".")


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" if i == 0 else "---:" for i in range(len(df.columns))) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def collect(cfg: dict) -> dict[str, str]:
    T, R = Path(cfg["paths"]["tables"]), Path(cfg["paths"]["runs"])
    p, sfx = cfg["p"], cfg["p"]["suffix"]
    v: dict[str, str] = {}

    # ---- settings -----------------------------------------------------------------------
    default = cfg["profile"] == "cpu_small"
    v["note.profile"] = "" if default else (
        f"> **Figyelem – `{cfg['profile']}` profil.** A számok, táblázatok és ábrák ebből a futásból származnak, de a szöveges értelmezés "
        "a `cpu_small` (GPU nélküli laptop) futáshoz készült. Ahol a szöveg csökkentett léptékről, CPU-ról vagy konkrét következtetésről "
        "beszél, azt ehhez a futáshoz felül kell vizsgálni.\n")
    v["note.profile_en"] = "" if default else (
        f"> **Note - profile `{cfg['profile']}`.** Numbers, tables and figures come from this run; the prose was written for the "
        "`cpu_small` laptop run and must be reviewed where it talks about reduced scale or draws conclusions.\n")
    v.update({"cfg.profile": cfg["profile"], "cfg.img_size": str(p["img_size"]), "cfg.baseline_img_size": str(p["baseline_img_size"]),
              "cfg.train_per_class": str(p["train_per_class"]), "cfg.val_per_class": str(p["val_per_class"]),
              "cfg.cnn_epochs": str(p["cnn"]["epochs"]), "cfg.head_epochs": str(p["transfer"]["head_epochs"]),
              "cfg.finetune_epochs": str(p["transfer"]["finetune_epochs"]), "cfg.seed": str(cfg["seed"]),
              "cfg.batch_size": str(p["batch_size"]), "cfg.latency_runs": str(p["latency_runs"]), "cfg.threshold": hu(cfg["app"]["low_confidence_threshold"], 2),
              "cfg.margin": hu(cfg["app"]["low_margin_threshold"], 2),
              "cfg.full_img_size": str(cfg["profiles"]["full"]["img_size"])})

    # ---- data quality -------------------------------------------------------------------
    dq = load_json(T / "data_quality_summary.json")
    for k in ("n_train", "n_valid", "n_kaggle_test", "n_classes", "n_plants", "n_corrupted", "n_source_images", "n_groups_strict",
              "source_ids_in_both_splits", "valid_images_with_source_in_train", "exact_duplicate_files", "exact_duplicate_sets",
              "near_dup_pairs_cross_split", "near_dup_pairs_cross_split_other_source", "near_dup_pairs_cross_split_same_source",
              "kaggle_test_near_dups_of_trainvalid", "phash_threshold", "phash_merge_threshold", "largest_group"):
        v[f"dq.{k}"] = thousands(dq[k])
    v["dq.n_total"] = thousands(dq["n_train"] + dq["n_valid"])
    v["dq.leak_pct"] = hu(dq["valid_images_with_source_in_train_pct"])
    v["dq.leak_group_pct"] = hu(dq["valid_images_with_group_in_train_pct"])
    for k, n in dq["flag_counts"].items():
        v[f"dq.flag_{k}"] = thousands(n)
    aug = dq["aug_counts"]
    v["dq.n_original_files"] = thousands(aug.get("original", 0))
    v["dq.n_augmented_files"] = thousands(sum(n for k, n in aug.items() if k != "original"))
    v["dq.augmented_pct"] = hu(100 * sum(n for k, n in aug.items() if k != "original") / max(1, sum(aug.values())))
    cid = T / "cross_id_duplicates_summary.json"
    if cid.exists():
        c = load_json(cid)
        v["dq.crossid_n"] = str(c["n_sampled"])
        v["dq.crossid_permuted"] = str(c["kind_counts"].get("colour channels permuted", 0))
        v["dq.crossid_same"] = str(c["kind_counts"].get("same colours", 0))
        v["dq.crossid_classes"] = ", ".join(pretty_class(k, full=True) for k in c["channel_permuted_by_class"])
    d0 = dq.get("kaggle_test_min_phash_dist_to_trainvalid", [])
    v["dq.kaggle_test_dist0"] = str(sum(1 for x in d0 if x == 0))
    fc = T / "feature_correlation.csv"
    if fc.exists():
        corr = pd.read_csv(fc, index_col=0)["diseased"]
        v.update({f"corr.{k}": hu(corr[k], 2).replace("-", "−") for k in ("greenness", "brightness", "sharpness")})
    dist = pd.read_csv(T / "class_distribution.csv", index_col=0)
    v["dq.class_min"], v["dq.class_max"] = thousands(dist.total.min()), thousands(dist.total.max())
    v["dq.class_ratio"] = hu(dist.total.max() / dist.total.min(), 2)

    # ---- splits -------------------------------------------------------------------------
    for proto in ("original", "safe"):
        for part in ("train", "val", "test"):
            f = Path(cfg["paths"]["interim"]) / "splits" / f"{proto}_{part}.csv"
            df = pd.read_csv(f, usecols=lambda c: c in ("y", "leak_in_train_subset", "leak_in_full_train"))
            v[f"split.{proto}_{part}"] = thousands(len(df))
            if part == "test":
                v[f"split.{proto}_leak_subset_pct"] = hu(100 * df["leak_in_train_subset"].mean())
                v[f"split.{proto}_leak_full_pct"] = hu(100 * df["leak_in_full_train"].mean())

    # ---- model comparison ---------------------------------------------------------------
    comp = pd.read_csv(T / "model_comparison.csv")
    for _, r in comp.iterrows():
        key = f"m.{r.model}_{r.split}" + ("" if r.aug == "standard" else f"_{r.aug}")
        v.update({f"{key}.acc": pct(r.accuracy), f"{key}.f1": pct(r.macro_f1), f"{key}.top3": pct(r.top3_accuracy),
                  f"{key}.top5": pct(r.top5_accuracy), f"{key}.err": pct(1 - r.accuracy), f"{key}.ece": pct(r.ece),
                  f"{key}.n_test": thousands(r.n_test)})
        if pd.notna(r.get("size_mb")):
            v.update({f"{key}.size": hu(r.size_mb, 2), f"{key}.lat": hu(r.latency_ms, 1 if r.latency_ms >= 1 else 2),
                      f"{key}.params": thousands(r.params)})
        if pd.notna(r.get("latency_4t_ms")):
            v[f"{key}.lat4"] = hu(r.latency_4t_ms, 1 if r.latency_4t_ms >= 1 else 2)
        if pd.notna(r.get("train_time_min")):
            v[f"{key}.train_min"] = hu(r.train_time_min, 0 if r.train_time_min >= 10 else 1)
    safe = comp[comp.split == "safe"].copy()
    order = {"baseline": 0, "cnn": 1, "mobilenetv3s": 2, "mobilenetv2": 3}
    safe = safe.sort_values(by=["model", "aug"], key=lambda s: s.map(order) if s.name == "model" else s, ascending=[True, False])
    v["table.model_comparison"] = md_table(pd.DataFrame({
        "Modell": [MODEL_HU[r.model] + ("" if r.aug == "standard" else " + robusztus augm.") for r in safe.itertuples()],
        "Pontosság (%)": [pct(a) for a in safe.accuracy], "Makró-F1 (%)": [pct(a) for a in safe.macro_f1],
        "Top-3 (%)": [pct(a) for a in safe.top3_accuracy], "Top-5 (%)": [pct(a) for a in safe.top5_accuracy],
        "Paraméter": [thousands(a) if pd.notna(a) else "–" for a in safe.params],
        "Méret (MB)": [hu(a, 2) if pd.notna(a) else "–" for a in safe.size_mb],
        "Késleltetés (ms)": [hu(a, 1 if a >= 1 else 2) if pd.notna(a) else "–" for a in safe.latency_ms],
        "Tanítás (perc)": [hu(a, 0) if pd.notna(a) else "–" for a in safe.train_time_min]}))

    # ---- selection + best model ---------------------------------------------------------
    sel = load_json(T / "model_selection.json")
    best = sel["deployed_run"]
    b = comp[comp.run == best].iloc[0]
    v.update({"best.run": best, "best.selected_run": sel["selected_run"], "best.model": MODEL_HU[b.model], "best.model_en": MODEL_LABELS[b.model],
              "best.aug": "robusztus (terepi jellegű)" if b.aug == "robust" else "standard", "best.acc": pct(b.accuracy),
              "best.f1": pct(b.macro_f1), "best.top3": pct(b.top3_accuracy), "best.top5": pct(b.top5_accuracy), "best.ece": pct(b.ece),
              "best.err": pct(1 - b.accuracy), "best.size": hu(b.size_mb, 2), "best.lat": hu(b.latency_ms, 1),
              "best.lat4": hu(b.latency_4t_ms, 1), "best.params": thousands(b.params), "best.n_test": thousands(b.n_test),
              "best.fps": hu(1000 / b.latency_ms, 0), "sel.f1_tol": hu(100 * sel["f1_tolerance"], 0),
              "sel.best_f1": pct(sel["best_macro_f1"]), "sel.eligible": ", ".join(MODEL_HU[r.split("_")[0]] for r in sel["eligible_runs"]),
              "sel.robust_deployed": "igen" if sel.get("robust_deployed") else "nem"})
    if sel.get("robust_variant_considered"):
        v.update({"sel.robust_f1": pct(sel["robust_macro_f1"]), "sel.standard_f1": pct(sel["standard_macro_f1"]),
                  "sel.stress_std": pct(sel["mean_stress_acc_standard"]) if sel["mean_stress_acc_standard"] is not None else "–",
                  "sel.stress_rob": pct(sel["mean_stress_acc_robust"]) if sel["mean_stress_acc_robust"] is not None else "–"})
    pc = pd.read_csv(R / best / "per_class_test.csv").sort_values("f1")
    v["best.worst_classes"] = "; ".join(f"{pretty_class(r.label, full=True)} (F1 {pct(r.f1)}%)" for r in pc.head(5).itertuples())
    v["best.worst_f1"] = pct(pc.f1.min())
    v["best.n_classes_f1_above_95"] = str(int((pc.f1 >= 0.95).sum()))
    v["best.n_classes_f1_100"] = str(int((pc.f1 >= 0.9995).sum()))
    tc = T / "top_confusions.csv"
    if tc.exists():
        t = pd.read_csv(tc)
        v["best.top_confusions"] = "; ".join(f"{pretty_class(r.true, full=True)} → {pretty_class(r.predicted, full=True)} ({hu(r.pct_of_true_class)}%, n={r.count})"
                                             for r in t.head(3).itertuples())
        v["table.top_confusions"] = md_table(pd.DataFrame({"Valódi osztály": [pretty_class(c, full=True) for c in t.true],
                                                           "Jósolt osztály": [pretty_class(c, full=True) for c in t.predicted], "Darab": t["count"],
                                                           "A valódi osztály %-a": [hu(x) for x in t.pct_of_true_class]}))
    ct = T / "confidence_threshold.csv"
    if ct.exists():
        c = pd.read_csv(ct)
        row = c.iloc[(c.threshold - cfg["app"]["low_confidence_threshold"]).abs().argmin()]
        v.update({"conf.flagged_pct": hu(row.share_flagged_pct), "conf.acc_flagged": pct(row.accuracy_flagged),
                  "conf.acc_not_flagged": pct(row.accuracy_not_flagged), "conf.errors_caught": hu(row.errors_caught_pct)})
        hi = c.iloc[(c.threshold - 0.90).abs().argmin()]
        v.update({"conf.hi_thr": hu(hi.threshold, 2), "conf.hi_flagged_pct": hu(hi.share_flagged_pct), "conf.hi_errors_caught": hu(hi.errors_caught_pct),
                  "conf.hi_acc_flagged": pct(hi.accuracy_flagged)})
    gc = T / "gradcam_focus.json"
    if gc.exists():
        g = load_json(gc)
        v.update({"cam.focus": pct(g["mean_leaf_focus"], 0), "cam.mask_area": pct(g["mean_leaf_mask_area"], 0), "cam.n": str(g["n"])})

    # ---- baseline ablation, autoencoder ---------------------------------------------------
    ab = R / f"baseline_safe{sfx}" / "feature_ablation.csv"
    if ab.exists():
        a = pd.read_csv(ab).set_index("features")
        v.update({"abl.hog": pct(a.loc["hog", "val_accuracy"]), "abl.color": pct(a.loc["color", "val_accuracy"]),
                  "abl.both": pct(a.loc["both", "val_accuracy"]), "abl.both_unbalanced": pct(a.loc["both_unbalanced", "val_accuracy"]),
                  "abl.hog_dim": str(int(a.loc["hog", "n_features"])),
                  "abl.color_dim": str(int(a.loc["color", "n_features"]))})
    ae = R / f"autoencoder_safe{sfx}" / "run_info.json"
    v["ae.done"] = "igen" if ae.exists() else "nem"
    if ae.exists():
        a = load_json(ae)
        v.update({"ae.mse": hu(a["test_recon_mse"], 4), "ae.epochs": str(a["epochs_run"]), "ae.min": hu(a["train_time_s"] / 60, 1)})

    # ---- leakage ------------------------------------------------------------------------
    lc = T / "leakage_comparison.csv"
    if lc.exists():
        l = pd.read_csv(lc)
        for r in l.itertuples():
            k = f"leak.{r.model}"
            v.update({f"{k}.acc_orig": pct(r.acc_original), f"{k}.acc_safe": pct(r.acc_safe), f"{k}.err_orig": hu(r.error_original_pct),
                      f"{k}.err_safe": hu(r.error_safe_pct), f"{k}.diff_pp": hu(100 * (r.acc_original - r.acc_safe), 1),
                      f"{k}.err_leaked": hu(r.err_leaked_pct), f"{k}.err_clean": hu(r.err_clean_matched_pct),
                      f"{k}.err_ratio": hu(r.err_clean_matched_pct / max(r.err_leaked_pct, 1e-9), 1)})
        v["leak.n_leaked"], v["leak.n_classes"] = thousands(l.n_leaked.iloc[0]), str(int(l.n_classes_compared.iloc[0]))
        v["table.leakage"] = md_table(pd.DataFrame({
            "Modell": [MODEL_HU[m] for m in l.model], "Hiba, eredeti felosztás (%)": [hu(a) for a in l.error_original_pct],
            "Hiba, szivárgásmentes (%)": [hu(a) for a in l.error_safe_pct],
            "Hiba: testvérképes tesztképek (%)": [hu(a) for a in l.err_leaked_pct],
            "Hiba: testvér nélküliek, azonos osztályösszetétel (%)": [hu(a) for a in l.err_clean_matched_pct]}))

    # ---- stress test --------------------------------------------------------------------
    st_path = T / "stress_test.csv"
    if st_path.exists() and st_path.stat().st_size > 10:
        st = pd.read_csv(st_path)
        for r in st.itertuples():
            v[f"stress.{r.model}_{r.aug}.{r.condition}"] = pct(r.accuracy)
        for (model, aug), g in st[st.condition != "clean"].groupby(["model", "aug"]):
            v[f"stress.mean.{model}_{aug}"] = pct(g.accuracy.mean())
            v[f"stress.min.{model}_{aug}"] = pct(g.accuracy.min())
        arch = b.model
        sub = st[st.model == arch].pivot_table(index="condition", columns="aug", values="accuracy")
        sub = sub.reindex([c for c in STRESS_HU if c in sub.index])
        tab = pd.DataFrame({"Körülmény": [STRESS_HU[c] for c in sub.index]})
        for aug, name in (("standard", "Standard augmentáció (%)"), ("robust", "Robusztus augmentáció (%)")):
            if aug in sub:
                tab[name] = [pct(x) for x in sub[aug]]
                v[f"stress.mean_{aug}"] = pct(sub[aug].drop("clean").mean())
                v[f"stress.min_{aug}"] = pct(sub[aug].min())
        v["table.stress"] = md_table(tab)

    # ---- export -------------------------------------------------------------------------
    ev = T / "export_verification.csv"
    if ev.exists():
        e = pd.read_csv(ev)
        v["exp.n"] = thousands(e.n_verify.iloc[0])
        for r in e.itertuples():
            k = "exp." + r.format.lower().replace(" (reference)", "").replace("tflite ", "tfl_").replace(" ", "_")
            v.update({f"{k}.size": hu(r.size_mb, 2), f"{k}.lat": hu(r.latency_ms_1thread, 1), f"{k}.agree": hu(r.top1_agreement_pct, 2),
                      f"{k}.maxdiff": f"{r.max_abs_diff:.1e}".replace(".", ","), f"{k}.acc": pct(r.accuracy)})
        v["table.export"] = md_table(pd.DataFrame({
            "Formátum": e.format.str.replace(" (reference)", " (referencia)", regex=False), "Méret (MB)": [hu(x, 2) for x in e.size_mb],
            "Késleltetés, 1 szál (ms)": [hu(x, 1) for x in e.latency_ms_1thread], "Pontosság (%)": [pct(x) for x in e.accuracy],
            "Top-1 egyezés (%)": [hu(x, 2) for x in e.top1_agreement_pct], "Top-3 egyezés (%)": [hu(x, 2) for x in e.top3_agreement_pct],
            "Max. valószínűség-eltérés": [f"{x:.1e}".replace(".", ",") for x in e.max_abs_diff], "Futtató": e.runtime}))
    card = Path(cfg["paths"]["models"]) / f"model_card{sfx}.json"
    if card.exists():
        par = load_json(card).get("preprocessing_parity") or {}
        if par:
            v.update({"par.n": str(par["n"]), "par.agree": hu(par["top1_agreement_pct"], 1), "par.acc_app": pct(par["accuracy_app_pipeline"]),
                      "par.acc_tf": pct(par["accuracy_tf_pipeline"])})

    cal = T / "calibration.json"
    if cal.exists():
        c = load_json(cal)
        v.update({"cal.T": hu(c["temperature"], 2), "cal.ece_before": pct(c["test_ece_before"]), "cal.ece_after": pct(c["test_ece_after"]),
                  "cal.conf_before": pct(c["test_mean_confidence_before"]), "cal.conf_after": pct(c["test_mean_confidence_after"])})

    rr = T / "rerun_variation.json"
    rr_run = R / f"mobilenetv3s_safe_robust{sfx}" / "metrics_test.json"
    if rr.exists() and rr_run.exists():
        first, second = load_json(rr)["first_run_test_accuracy"], load_json(rr_run)["accuracy"]
        v.update({"rerun.first": pct(first), "rerun.second": pct(second), "rerun.diff": hu(abs(100 * (second - first)), 1)})
    else:
        v.update({"rerun.first": "–", "rerun.second": "–", "rerun.diff": "–"})

    # ---- own photos, docker, screenshots --------------------------------------------------
    own = T / "own_photos_metrics_tflite.json"
    v["own.present"] = "igen" if own.exists() else "nem"
    if own.exists():
        o = load_json(own)
        v.update({"own.n": str(o["n"]), "own.acc": pct(o["accuracy"]), "own.top3": pct(o["top3_accuracy"]), "own.f1": pct(o["macro_f1"]),
                  "own.n_classes": str(len(o["classes_present"])), "own.gap_pp": hu(100 * (b.accuracy - o["accuracy"]))})
    dk = T / "docker_check.json"
    if dk.exists():
        d = load_json(dk)
        v.update({"docker.available": "igen" if d["docker_available"] else "nem", "docker.build_ok": "igen" if d["build_ok"] else "nem",
                  "docker.serves_ok": "igen" if d["serves_ok"] else "nem", "docker.detail": d["detail"]})
    # ---- English variants for the README --------------------------------------------------
    def f(x, nd=1):
        return f"{x:.{nd}f}"

    v["best.aug_en"] = "robust (field-style)" if b.aug == "robust" else "standard"
    v["table.model_comparison_en"] = md_table(pd.DataFrame({
        "Model": [MODEL_LABELS[r.model] + ("" if r.aug == "standard" else " + robust aug.") for r in safe.itertuples()],
        "Accuracy (%)": [f(100 * a) for a in safe.accuracy], "Macro-F1 (%)": [f(100 * a) for a in safe.macro_f1],
        "Top-3 (%)": [f(100 * a) for a in safe.top3_accuracy], "Top-5 (%)": [f(100 * a) for a in safe.top5_accuracy],
        "Params": [f"{int(a):,}" if pd.notna(a) else "-" for a in safe.params],
        "Size (MB)": [f(a, 2) if pd.notna(a) else "-" for a in safe.size_mb],
        "Latency (ms, 1 thread)": [f(a, 1 if a >= 1 else 2) if pd.notna(a) else "-" for a in safe.latency_ms],
        "Train (min)": [f(a, 0) if pd.notna(a) else "-" for a in safe.train_time_min]}))
    v["table.leakage_en"] = v["table.stress_en"] = v["table.export_en"] = "*(not available yet)*"
    if lc.exists():
        l = pd.read_csv(lc)
        v["table.leakage_en"] = md_table(pd.DataFrame({
            "Model": [MODEL_LABELS[m] for m in l.model], "Error, original Kaggle split (%)": [f(a, 2) for a in l.error_original_pct],
            "Error, leakage-safe split (%)": [f(a, 2) for a in l.error_safe_pct],
            "Error on test images WITH a sibling in train (%)": [f(a, 2) for a in l.err_leaked_pct],
            "Error WITHOUT a sibling, same class mix (%)": [f(a, 2) for a in l.err_clean_matched_pct]}))
    if st_path.exists() and st_path.stat().st_size > 10:
        sub = pd.read_csv(st_path)
        sub = sub[sub.model == b.model].pivot_table(index="condition", columns="aug", values="accuracy")
        sub = sub.reindex([c for c in STRESS_HU if c in sub.index])
        tab = pd.DataFrame({"Condition": [c.replace("_", " ") for c in sub.index]})
        for aug, name in (("standard", "Standard augmentation (%)"), ("robust", "Robust augmentation (%)")):
            if aug in sub:
                tab[name] = [f(100 * x) for x in sub[aug]]
        v["table.stress_en"] = md_table(tab)
    if ev.exists():
        e = pd.read_csv(ev)
        v["table.export_en"] = md_table(pd.DataFrame({
            "Format": e.format, "Size (MB)": [f(x, 2) for x in e.size_mb], "Latency, 1 thread (ms)": [f(x, 1) for x in e.latency_ms_1thread],
            "Accuracy (%)": [f(100 * x) for x in e.accuracy], "Top-1 agreement with Keras (%)": [f(x, 2) for x in e.top1_agreement_pct],
            "Max abs. prob. diff": [f"{x:.1e}" for x in e.max_abs_diff], "Runtime": e.runtime}))
    v["own.status_en"] = (f"{v['own.n']} own photos of {v['own.n_classes']} classes: top-1 accuracy {_dot(v['own.acc'])} %, top-3 {_dot(v['own.top3'])} % "
                          f"(vs {_dot(v['best.acc'])} % on the dataset test set)" if own.exists()
                          else "**not done yet** - `data/own_photos/` is empty, so the real-world accuracy is unknown")
    v["own.status_hu"] = (f"{v['own.n']} saját fotó, {v['own.n_classes']} osztály: top-1 pontosság {v['own.acc']}%, top-3 {v['own.top3']}%"
                          if own.exists() else "még nem készült el – a `data/own_photos/` mappa üres, a valós pontosság ezért ismeretlen")
    alt = T / "own_photos_metrics_alt.json"
    if own.exists() and alt.exists():
        a = load_json(alt)
        kind_hu = "robusztus" if "robust" in a.get("run", "") else "standard"
        kind_en = "robust" if "robust" in a.get("run", "") else "standard"
        v["own.alt_acc"] = pct(a["accuracy"])
        v["own.status_hu"] += f" (a {kind_hu} augmentációval tanított változat ugyanezeken: {pct(a['accuracy'])}%)"
        v["own.status_en"] += f"; the {kind_en}-augmentation variant on the same photos: {_dot(pct(a['accuracy']))} %"
    if dk.exists():
        d = load_json(dk)
        v["docker.status_en"] = ("verified: " if d["serves_ok"] else "NOT verified: ") + d["detail"] + f" (checked {d['checked_at']})."
        v["docker.status_hu"] = (("Ellenőrizve: a konténer felépült és kiszolgál. " if d["serves_ok"] else "NEM sikerült ellenőrizni. ")
                                 + f"Részlet: {d['detail']} ({d['checked_at']}).")
        ui = d.get("ui_test")
        if ui:
            ok = ui["prediction_matches_local"]
            v["docker.status_hu"] += (f" A konténerben futó alkalmazásba a böngészőn keresztül feltöltött tesztképre adott jóslat "
                                      f"{'megegyezett' if ok else 'NEM egyezett meg'} a helyben futtatott modellével (futtató a konténerben: {ui['container_runtime']}).")
            v["docker.status_en"] += (f" A test image uploaded through the web UI of the running container gave "
                                      f"{'the same' if ok else 'a DIFFERENT'} prediction as the local model (runtime in the container: {ui['container_runtime']}).")
    else:
        v["docker.status_en"] = "the build was not attempted on this machine (run `scripts/docker_check.sh`)."
        v["docker.status_hu"] = "A konténer felépítését ezen a gépen nem próbáltuk ki (futtasd: `scripts/docker_check.sh`)."

    info = load_json(R / best / "run_info.json")
    ver = info["versions"]
    v.update({"ver.python": ver["python"], "ver.tf": ver["tensorflow"], "ver.keras": ver["keras"], "ver.sklearn": ver["sklearn"],
              "ver.numpy": ver["numpy"], "ver.platform": ver["platform"], "ver.cpu_count": ver["cpu_count"], "ver.gpu": ver["gpu"]})
    return v
