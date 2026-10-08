"""Hungarian strings for the figures (see src/i18n.py).

EXACT: whole text artists or single lines of multi-line artists. PATTERNS: texts with numbers.
"""
import re

PLANTS = {"Apple": "Alma", "Blueberry": "Áfonya", "Cherry (including sour)": "Cseresznye/meggy", "Corn (maize)": "Kukorica",
          "Grape": "Szőlő", "Orange": "Narancs", "Peach": "Őszibarack", "Pepper bell": "Paprika", "Potato": "Burgonya",
          "Raspberry": "Málna", "Soybean": "Szója", "Squash": "Tök", "Strawberry": "Szamóca", "Tomato": "Paradicsom"}

EXACT: dict[str, str] = {
    **PLANTS,
    # identity entries (already language-neutral)
    **{k: k for k in ("MobileNetV2", "MobileNetV3-Small", "MobileNetV3-", "Small", "ONNX", "Keras", "TFLite", "float32", "fp16", "int8",
                      "Grad-CAM", "t-SNE 1", "t-SNE 2", "train", "valid", "MobileNetV2 / V3-Small", "tf.data pipeline",
                      "data/own_photos/<class>/")},
    # conditions used in the healthy-vs-diseased figure
    "healthy": "egészséges", "diseased": "beteg", "Apple scab": "varasodás", "Common rust": "közönséges rozsda",
    "Black rot": "feketerothadás", "Bacterial spot": "baktériumos levélfoltosság", "Late blight": "burgonyavész",
    "Early blight": "alternáriás levélfoltosság",
    # 01 pipeline
    "Project pipeline: from leaf photos to an on-device disease classifier": "A projekt folyamata: levélfotóktól az eszközön futó osztályozóig",
    "1 Data": "1 Adatok", "2 Quality & splits": "2 Minőség, felosztás", "3 Preprocessing": "3 Előfeldolgozás", "4 Models": "4 Modellek",
    "5 Evaluation": "5 Kiértékelés", "6 Packaging": "6 Becsomagolás", "7 Deployment": "7 Telepítés", "8 Real-world test": "8 Valós teszt",
    "Kaggle PlantVillage": "Kaggle PlantVillage", "(augmented), 38 classes": "(augmentált), 38 osztály", "+ own phone photos": "+ saját telefonos fotók",
    "corrupt / duplicate scan": "sérült / duplikált képek", "pHash + file-name groups": "pHash + fájlnév-csoportok", "leakage-safe split": "szivárgásmentes felosztás",
    "resize, normalise": "átméretezés, normalizálás", "standard / robust aug.": "standard / robusztus augm.",
    "HOG+colour SVM": "HOG+szín SVM", "custom CNN (Mish, focal)": "saját CNN (Mish, focal)",
    "accuracy, macro-F1, top-k": "pontosság, makró-F1, top-k", "confusions, Grad-CAM": "tévesztések, Grad-CAM", "latency, size, stress test": "késleltetés, méret, stresszteszt",
    "TFLite (fp32/fp16/int8)": "TFLite (fp32/fp16/int8)", "prediction parity check": "egyezés-ellenőrzés",
    "Streamlit app + Docker": "Streamlit app + Docker", "Raspberry Pi script": "Raspberry Pi szkript", "mobile integration notes": "mobil integrációs útmutató",
    "own photos -> same exported model": "saját fotók → exportált modell", "domain gap: lab vs field": "domain gap: labor és terep",
    "low-confidence warning": "bizonytalansági figyelmeztetés",
    # 02 class distribution
    "Number of images": "Képek száma", "Images per class: Kaggle train vs valid": "Képek osztályonként: Kaggle train és valid",
    "How the balance was achieved": "Hogyan lett kiegyensúlyozott?", "un-augmented files": "nem augmentált fájlok",
    "offline-augmented copies (flip / rotate)": "offline augmentált másolatok (tükrözés / forgatás)",
    # 03 samples
    "One sample per class (green title = healthy, red = diseased)": "Egy minta osztályonként (zöld cím = egészséges, piros = beteg)",
    "Healthy (top) vs diseased (bottom) leaves of the same species": "Egészséges (felül) és beteg (alul) levelek ugyanarról a fajról",
    # 04 properties
    "Image properties": "Képtulajdonságok", "Mean RGB per class (0-255)": "Átlagos RGB osztályonként (0–255)", "Images": "Képek",
    "Image size (pixels)": "Képméret (képpont)", "JPEG file size (kB)": "JPEG fájlméret (kB)", "File size distribution": "Fájlméret-eloszlás",
    "Mean brightness (0-255)": "Átlagos fényerő (0–255)", "Density": "Sűrűség", "Brightness: train vs valid": "Fényerő: train és valid",
    "Greenness (mean G - mean R)": "Zöldesség (átlag G − átlag R)", "Greenness: healthy vs diseased": "Zöldesség: egészséges és beteg",
    "Correlation of per-image statistics": "A képenkénti statisztikák korrelációja",
    "mean R": "átlag R", "mean G": "átlag G", "mean B": "átlag B", "greenness": "zöldesség", "brightness": "fényerő", "contrast": "kontraszt",
    "sharpness": "élesség", "file size": "fájlméret",
    # 05 quality / leakage
    "% of Kaggle valid images with an augmented sibling in train": "A Kaggle valid képek %-a, amelynek augmentált testvére van a train-ben",
    "Train/valid leakage per class": "Train–valid szivárgás osztályonként",
    "same source photo (file name)": "azonos forráskép (fájlnév alapján)", "different file-name stem": "eltérő fájlnévtő",
    "pHash Hamming distance (best of 8 flips/rotations)": "pHash Hamming-távolság (a 8 tükrözés/forgatás legjobbja)",
    "Within-class image pairs": "Osztályon belüli képpárok", "Perceptual-hash near-duplicates": "Közel-duplikátumok perceptuális hash szerint",
    "Data leakage check: offline augmentation puts copies of one photo on both sides":
        "Szivárgásvizsgálat: az offline augmentáció ugyanannak a fotónak a másolatait mindkét oldalra juttatja",
    "Near-duplicate pairs across Kaggle train (top) and valid (bottom)": "Közel azonos párok a Kaggle train (felül) és valid (alul) között",
    "same photo,": "ugyanaz a fotó,", "augmented copy": "augmentált másolat", "other file id: same picture,": "más fájlazonosító, ugyanaz a kép:",
    "colour channels swapped": "felcserélt színcsatornák", "pHash false positive": "pHash téves riasztás", "(different leaves)": "(különböző levelek)",
    "Rule-based 'bad image' flags: most extreme examples per rule": "Szabályalapú „gyanús kép” jelzők: a legszélsőségesebb példák",
    "too dark": "túl sötét", "too bright": "túl világos", "blurry": "életlen", "low contrast": "alacsony kontraszt",
    # 06 preprocessing
    "Preprocessing and augmentation: original -> resized -> normalised -> augmented":
        "Előfeldolgozás és augmentáció: eredeti → átméretezett → normalizált → augmentált",
    "original": "eredeti", "resized": "átméretezett", "normalised [-1, 1]": "normalizált [−1, 1]", "(shown as grey ramp of G)": "(a G csatorna szürkeárnyalatban)",
    "leaf mask": "levélmaszk", "(heuristic)": "(heurisztikus)", "standard aug.": "standard augm.", "robust aug.": "robusztus augm.",
    # 07 embeddings
    "healthy (circle)": "egészséges (kör)", "diseased (triangle)": "beteg (háromszög)", "Plant species": "Növényfaj",
    "Embedding similarity between classes (same-species blocks along the diagonal)":
        "Osztályok hasonlósága a beágyazási térben (azonos fajok blokkjai az átló mentén)",
    "cosine similarity of class centroids": "az osztályközéppontok koszinusz-hasonlósága",
    # 08 training curves
    "Epoch": "Epoch", "Loss": "Veszteség", "Accuracy": "Pontosság", "train (augmented)": "tanító (augmentált)", "validation": "validáció",
    " fine-tune": " finomhangolás", "Custom CNN": "Saját CNN", "MobileNetV2 + robust aug.": "MobileNetV2 + robusztus augm.",
    "MobileNetV3-Small + robust aug.": "MobileNetV3-Small + robusztus augm.", "+ robust aug.": "+ robusztus augm.",
    "Training curves on the leakage-safe split (shared axes per row)": "Tanítási görbék a szivárgásmentes felosztáson (soronként közös tengely)",
    # 09 comparison
    "Model comparison": "Modellek összehasonlítása", "Accuracy, macro-F1 and top-3 accuracy": "Pontosság, makró-F1 és top-3 pontosság",
    "Score on the leakage-safe test set (%)": "Érték a szivárgásmentes teszthalmazon (%)", "Macro-F1 (%)": "Makró-F1 (%)", "accuracy": "pontosság", "macro-F1": "makró-F1",
    "top-3 accuracy": "top-3 pontosság", "Single-image CPU latency, 1 thread (ms, log scale)": "CPU-késleltetés képenként, 1 szál (ms, log skála)",
    "Macro-F1": "Makró-F1", "Accuracy vs latency (bubble area = file size)": "Makró-F1 és késleltetés (buborékterület = fájlméret)",
    "HOG+colour": "HOG+szín", "SVM": "SVM",
    # 10 confusion
    "Predicted class": "Jósolt osztály", "True class": "Valódi osztály", "Top-10 confusions (true -> predicted)": "A 10 leggyakoribb tévesztés (valódi → jósolt)",
    "% of the true class predicted as the other class": "A valódi osztály %-a, amelyet a másik osztálynak jósolt",
    "misclassified": "tévesztett kép", "true class": "valódi osztály", "predicted class": "jósolt osztály",
    # 11 per-class / confidence
    "F1 score (bars); precision and recall as markers": "F1 (oszlopok); precízió és recall jelölőkkel", "precision": "precízió", "recall": "recall",
    "Top-1 confidence": "Top-1 konfidencia", "Test images (log scale)": "Tesztképek (log skála)",
    "Confidence of correct vs wrong predictions": "A helyes és a hibás jóslatok konfidenciája", "Confidence threshold": "Konfidenciaküszöb",
    "accuracy when NOT flagged": "pontosság a NEM megjelölt képeken", "accuracy when flagged": "pontosság a megjelölt képeken",
    "% of all errors caught": "az összes hiba elkapott %-a", "% of images flagged": "a megjelölt képek %-a",
    "Effect of the low-confidence threshold": "A bizonytalansági küszöb hatása",
    # 12 grad-cam
    "correct": "helyes", "failure": "hiba",
    # 13 leakage comparison
    "Effect of train/valid leakage on the reported performance": "A train–valid szivárgás hatása a mért teljesítményre",
    "Same models, same training size: error by split protocol": "Azonos modellek, azonos tanítóméret: hiba a felosztás szerint",
    "original Kaggle split (leaky)": "eredeti Kaggle-felosztás (szivárgó)", "leakage-safe group split": "szivárgásmentes csoportos felosztás",
    "Test error (%)  - lower is better": "Teszthiba (%) – a kisebb a jobb", "Test error (%) on Kaggle valid": "Teszthiba (%) a Kaggle valid halmazon",
    "test image HAS an augmented sibling in the training set": "a tesztképnek VAN augmentált testvére a tanítóhalmazban",
    "NO sibling in training (same class mix)": "NINCS testvére a tanítóhalmazban (azonos osztályösszetételre súlyozva)",
    "Inside the original split: with vs without a sibling in training": "Az eredeti felosztáson belül: testvérképpel és anélkül",
    # 14 domain gap
    "Domain gap: PlantVillage lab photos vs field conditions": "Domain gap: PlantVillage laborfotók és terepi körülmények",
    "Synthetic domain shift on the test set (proxy, not real photos)": "Szintetikus eltolódás a teszthalmazon (közelítés, nem valós fotók)",
    "Accuracy (%)": "Pontosság (%)", "standard augmentation": "standard augmentáció", "robust (field-style) augmentation": "robusztus (terepi jellegű) augmentáció",
    "Lab vs real world": "Labor és valós világ", "clean": "eredeti", "test set": "teszthalmaz", "darker": "sötétebb", "brighter": "világosabb",
    "warm": "meleg", "light": "fény", "blur": "életlen", "small,": "kicsi,", "off-centre": "nem középen", "cluttered": "zsúfolt",
    "background": "háttér", "combined": "kombinált", "robust aug.": "robusztus augm.", "standard aug.": "standard augm.", "dataset": "adathalmaz", "own photos": "saját fotók", "(top-1)": "(top-1)", "(top-3)": "(top-3)",
    "No own photos yet.\nAdd images to\ndata/own_photos/<class>/\nand run `make own`\nto fill this panel.":
        "Még nincs saját fotó.\nTölts fel képeket ide:\ndata/own_photos/<osztály>/\nmajd futtasd: make own",
    "Stress conditions used as a controlled proxy for field photos": "A terheléses teszt körülményei (kontrollált közelítés a terepi fotókhoz)",
    # 15 export
    "File size (MB)": "Fájlméret (MB)", "CPU latency, 1 thread (ms / image)": "CPU-késleltetés, 1 szál (ms / kép)",
    "Top-1 agreement with Keras (%)": "Top-1 egyezés a Keras-modellel (%)", "(reference)": "(referencia)", "dynamic": "dinamikus",
    # 17 autoencoder
    "Optional: convolutional autoencoder, reconstructions and unsupervised embedding":
        "Opcionális: konvolúciós autoencoder – rekonstrukciók és felügyelet nélküli beágyazás",
    "t-SNE of autoencoder latent vectors (by species)": "Az autoencoder látens vektorainak t-SNE vetülete (fajok szerint)",
    "typical": "tipikus", "highest error": "legnagyobb hiba", "input": "bemenet", "reconstruction": "rekonstrukció",
}

_N = r"([\d.,]+)"
PATTERNS: list[tuple[re.Pattern, str]] = [(re.compile(p), r) for p, r in [
    (rf"Class distribution: (\d+) classes, {_N} images \(largest/smallest class = {_N}x\)",
     r"Osztályeloszlás: \1 osztály, \2 kép (legnagyobb/legkisebb osztály = \3×)"),
    (rf"overall {_N}%", r"összesen \1%"),
    (rf"Export verification on (\d+) test images: exported models vs the Keras original",
     r"Export-ellenőrzés \1 tesztképen: exportált modellek és az eredeti Keras-modell"),
    (r"Grad-CAM of the selected model: correct predictions \(top\) and most confident failures \(bottom\)",
     "A kiválasztott modell Grad-CAM térképei: helyes jóslatok (felül) és a legmagabiztosabb hibák (alul)"),
    (r"mean share of attention on the leaf: (\d+)% \(leaf covers (\d+)% of the image\)",
     r"a figyelem átlagosan \1%-a esik a levélre (a levél a kép \2%-át fedi)"),
    (r"\(n = (\d+) with sibling, (\d+) classes compared\)", r"(n = \1 testvérképes tesztkép, \2 osztály összevetve)"),
    (rf"Normalised confusion matrix \(% of true class\), (\S+): accuracy {_N}%",
     r"Normalizált tévesztési mátrix (a valódi osztály %-ában), \1: pontosság \2%"),
    (rf"Per-class F1 of the selected model \(5 worst classes in red\), macro-F1 {_N}",
     r"A kiválasztott modell osztályonkénti F1-értéke (az 5 leggyengébb pirossal), makró-F1 \1"),
    (r"t-SNE of ImageNet MobileNetV2 features \((\d+) images, coloured by species\)",
     r"ImageNet MobileNetV2 jellemzők t-SNE vetülete (\1 kép, fajok szerint színezve)"),
    (rf"MSE {_N}", r"MSE \1"),
    (rf"min (-?[\d.]+) / max (-?[\d.]+)", r"min \1 / max \2"),
    (rf"best val {_N}", r"legjobb val. \1"),
    (rf"conf {_N} \| on-leaf (\d+)%", r"konf. \1 | levélen \2%"),
    (r"correct \(n=(\d+)\)", r"helyes (n=\1)"),
    (r"wrong \(n=(\d+)\)", r"hibás (n=\1)"),
    (r"max \|Δp\| (\S+)  ·  accuracy (\S+)%", r"max |Δp| \1  ·  pontosság \2%"),
    (r"app warning", "figyelmeztetés"),
    (rf"below {_N}", r"\1 alatt"),
    (r"(brightness|sharpness|contrast)=(-?\d+)", lambda m: {"brightness": "fényerő", "sharpness": "élesség", "contrast": "kontraszt"}[m.group(1)] + "=" + m.group(2)),
    (r"(TRAIN|VALID): original", r"\1: eredeti"),
    (r"(TRAIN|VALID): (\S+)", r"\1: \2"),
    (r"pHash distance (\d+)", r"pHash-távolság \1"),
    (r"true: (.*)", r"valódi: \1"),
    (r"pred: (.*)", r"jósolt: \1"),
    (r"-> (.*)", r"→ \1"),
    (r"(\d+)x(\d+)", r"\1×\2"),
    (rf"{_N} MB", r"\1 MB"),
    (r"\(n=(\d+)\)", r"(n=\1)"),
    (rf"Lab vs real world \(own photos: n=(\d+), (\d+) classes\)", r"Labor és valós világ (saját fotók: n=\1, \2 osztály)"),
]]
