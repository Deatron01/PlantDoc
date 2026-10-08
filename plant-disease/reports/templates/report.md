# Növényi levélbetegségek felismerése fényképről

{{note.profile}}

**Bevezetés a gépi tanulásba labor – féléves projekt · Óbudai Egyetem**

> **Összefoglaló.** A projekt egy levélfotóból megmondja a növény faját és állapotát ({{dq.n_classes}} osztály, {{dq.n_plants}} faj).
> A Kaggle „New Plant Diseases Dataset (Augmented)” adathalmazon három modellcsaládot hasonlítottunk össze. A telepítésre
> kiválasztott modell ({{best.model}}, {{best.size}} MB TFLite) a **szivárgásmentes** teszthalmazon **{{best.acc}}% pontosságot** és
> **{{best.f1}}% makró-F1-et** ér el, egy kép feldolgozása egy CPU-szálon {{best.lat}} ms.
> Két fontos, kellemetlen megállapítás: (1) a Kaggle `valid` képeinek {{dq.leak_pct}}%-a egy `train`-ben is szereplő fotó tükrözött
> vagy elforgatott másolata, tehát a `valid` nem független teszthalmaz (a másolatos tesztképeken a modellek hibája nagyjából fele akkora);
> (2) a képek laborkörülmények között
> készültek, ezért a valós, terepi fotókon a pontosság várhatóan érezhetően alacsonyabb – a saját fotós mérés állapota: {{own.status_hu}}.
> A jelentés minden száma a ténylegesen lefuttatott kód által mentett fájlokból származik (`reports/tables/`, `models/runs/`).

## 1. Probléma és cél

A növénybetegségek korai felismerése terméskiesést előz meg, de a kiskerttulajdonosnak vagy a gazdálkodónak ritkán áll
rendelkezésére szakértő. A cél egy olyan képosztályozó, amely **telefonon vagy beágyazott eszközön** (pl. Raspberry Pi) is
elfut: egy levélről készült fotóból megadja a három legvalószínűbb diagnózist, a megbízhatóságot, rövid tájékoztatót, és
figyelmeztet, ha bizonytalan. Ezért a modellválasztásnál a pontosság mellett a **méret és a késleltetés** is szempont.

A munka a tárgy fejezeteit követi (1. ábra): adatgyűjtés → adatfeldolgozás → modellek → teljesítményanalízis → becsomagolás →
valós eszközös teszt → alkalmazás.

![1. ábra – A projekt folyamata az adatoktól az eszközön futó alkalmazásig.](figures/01_pipeline_diagram.png)

**Futtatási környezet és lépték.** A tanítás GPU nélküli laptopon futott ({{ver.platform}}, {{ver.cpu_count}} logikai mag,
Python {{ver.python}}, TensorFlow {{ver.tf}}, scikit-learn {{ver.sklearn}}). Emiatt csökkentett beállításokkal dolgoztunk
(`{{cfg.profile}}` profil): {{cfg.img_size}}×{{cfg.img_size}} képpontos bemenet, osztályonként {{cfg.train_per_class}} tanítókép, néhány epoch.
A teljes léptékű beállítás ({{cfg.full_img_size}} px, minden kép, több epoch) a `configs/config.yaml` `full` profiljában elérhető,
de **nem futtattuk le**. A teszthalmaz viszont teljes: az összes kijelölt tesztképen mértünk.

## 2. Adatgyűjtés

**Nyilvános adathalmaz.** A Kaggle `vipoooool/new-plant-diseases-dataset` adathalmazt használtuk, amely a PlantVillage
gyűjteményre épül. A letöltött archívumot magunk ellenőriztük: {{dq.n_train}} `train` és {{dq.n_valid}} `valid` kép
(összesen {{dq.n_total}}), {{dq.n_classes}} osztály, {{dq.n_plants}} növényfaj, valamint egy külön, {{dq.n_kaggle_test}} képes `test` mappa.
Minden kép 256×256-os RGB JPEG. Érdekesség, hogy a zip a `train`/`valid` mappákat **kétszer** tartalmazza (két azonos
mappafa); csak az egyik példányt csomagoltuk ki.

**Saját fotók.** A valós körülmények közti teszthez saját levélfotók kerülnek a `data/own_photos/<osztálynév>/` mappába.
A kiértékelő kód elkészült, és üres mappa esetén hibajelzés nélkül, egyértelmű üzenettel kihagyja ezt a lépést.
Jelenlegi állapot: **{{own.status_hu}}**. A README leírja, mely 5–8 könnyen fellelhető osztályt (paradicsom, alma, szőlő,
paprika, burgonya stb.) és hogyan érdemes fotózni (semleges és természetes háttér előtt is, osztályonként legalább 10 kép).

![2. ábra – Osztályeloszlás. Bal: train és valid képek száma osztályonként; jobb: az eredeti fájlok és az offline augmentált másolatok aránya.](figures/02_class_distribution.png)

A 2. ábra szerint az adathalmaz kiegyensúlyozott: a legkisebb osztály {{dq.class_min}}, a legnagyobb {{dq.class_max}} képet tartalmaz
(arány: {{dq.class_ratio}}×). Ezt azonban **offline augmentációval** érték el: a fájlok {{dq.augmented_pct}}%-a
({{dq.n_augmented_files}} db) egy másik kép tükrözött vagy elforgatott másolata – ennek a 3. fejezetben lesz jelentősége.

![3. ábra – Minden osztályból egy mintakép (zöld cím: egészséges, piros: beteg).](figures/03a_sample_grid.png)

![4. ábra – Egészséges (felül) és beteg (alul) levelek ugyanarról a fajról.](figures/03b_healthy_vs_diseased.png)

A 3–4. ábra mutatja, hogy a képek laborjellegűek: egyetlen letépett levél, egyszínű háttér, egyenletes megvilágítás.
A betegségek jellemzően folt-, szín- és textúraváltozásként jelennek meg.

## 3. Adatfeldolgozás

### 3.1. Adatminőség

Mind a {{dq.n_total}} képet teljesen dekódoltuk (így a csonka fájlok is kiderülnek), md5 és perceptuális hash készült róluk,
és egyszerű statisztikákat mértünk (fényerő, kontraszt, élesség). Eredmény: **{{dq.n_corrupted}} sérült fájl**, minden kép RGB és
azonos méretű; {{dq.exact_duplicate_files}} fájlnak van bájtra azonos párja. A szabályalapú „gyanús kép” jelzők
(túl sötét: {{dq.flag_too_dark}}, túl világos: {{dq.flag_too_bright}}, életlen: {{dq.flag_blurry}}, alacsony kontraszt: {{dq.flag_low_contrast}})
szemrevételezés alapján érvényes fotókat jelölnek (5. ábra), ezért **nem töröltünk** képet – a jelzők ellenőrzési segédletként szolgálnak.

![5. ábra – A szabályalapú jelzők legszélsőségesebb példái: világos hátterű, sötét vagy homogén, de érvényes fotók.](figures/05c_flagged_images.png)

![6. ábra – Képtulajdonságok: osztályonkénti átlagos RGB (hőtérkép), képméret, fájlméret, fényerő-eloszlás (train és valid), valamint a „zöldesség” eloszlása egészséges és beteg leveleknél.](figures/04_image_properties.png)

A 6. ábra szerint a train és a valid fényerő-eloszlása egybeesik (nincs eltolódás a két rész között), az osztályok átlagszíne
viszont jelentősen eltér. Ez hasznos jel, de figyelmeztetés is: a szín részben a **háttérből és a megvilágításból** ered.

![7. ábra – Egyszerű képstatisztikák korrelációja egymással és a „beteg” címkével.](figures/04b_feature_correlation.png)

A 7. ábra korrelációs mátrixa alapján egyetlen egyszerű statisztika sem választja szét önmagában az egészséges és a beteg
leveleket, de a „beteg” címke mérsékelten negatívan korrelál a zöldességgel (r = {{corr.greenness}}), a fényerővel (r = {{corr.brightness}})
és az élességgel (r = {{corr.sharpness}}): a beteg levelek képei átlagosan sötétebbek és kevésbé zöldek.

### 3.2. Szivárgás a train és a valid között

A fájlnevek megőrzik a forráskép azonosítóját és az alkalmazott augmentációt (pl. `…7437.JPG`, `…7437_180deg.JPG`,
`…_flipTB.JPG`, `…_new30degFlipLR.JPG`). Az utótag levágásával {{dq.n_source_images}} forrásképet azonosítottunk, és kiderült:

* {{dq.source_ids_in_both_splits}} forráskép **mindkét** részben szerepel;
* a `valid` {{dq.n_valid}} képéből **{{dq.valid_images_with_source_in_train}} ({{dq.leak_pct}}%)** olyan, amelynek tükrözött/elforgatott
  „testvére” a `train`-ben van (8. ábra);
* a külön `test` mappa {{dq.n_kaggle_test}} képéből {{dq.kaggle_test_dist0}} képnek van 0 pHash-távolságú (tükrözéstől/forgatástól eltekintve azonos)
  párja a train/valid képek között, vagyis ez sem független teszt.

![8. ábra – Bal: osztályonként a valid képek hány százalékának van testvérképe a train-ben. Jobb: perceptuális hash szerinti közel-duplikátum párok a Hamming-távolság függvényében.](figures/05a_leakage_per_class.png)

**Független megerősítés perceptuális hash-sel.** A fájlnevektől függetlenül minden képre 64 bites pHash-t számoltunk a
8 lehetséges tükrözésre/90°-os forgatásra, így az augmentált másolatok név nélkül is megtalálhatók. A train és a valid között
{{dq.near_dup_pairs_cross_split}} közel azonos pár van (távolság ≤ {{dq.phash_threshold}}), ebből {{dq.near_dup_pairs_cross_split_other_source}}
olyan, amelyet a fájlnév **nem** magyaráz. Ezekből {{dq.crossid_n}} párt megvizsgálva {{dq.crossid_permuted}} esetben
ugyanarról a képről van szó **felcserélt színcsatornákkal**, más fájlazonosító alatt ({{dq.crossid_classes}} osztályokban) –
ezt a fájlnév-alapú csoportosítás nem venné észre. A nagyobb (4–6) távolságú találatok között viszont sok a téves riasztás
(homogén osztályok hasonló, de különböző levelei – a 8. ábra jobb oldalán ezeknél már az eltérő fájlnevű párok vannak többségben), ezért a
csoportosításhoz csak a legfeljebb 2 távolságú párokat használtuk. A tetszőleges szögű forgatásokat a pHash nem látja – a két módszer kiegészíti egymást.

![9. ábra – Közel azonos train–valid párok: augmentált másolatok, színcsatorna-cserés duplikátumok és egy pHash téves riasztás.](figures/05b_near_duplicate_pairs.png)

### 3.3. Szivárgásmentes felosztás

Csoportokat képeztünk: azonos forráskép ∪ bájtra azonos fájlok ∪ pHash-távolság ≤ {{dq.phash_merge_threshold}} (így {{dq.n_groups_strict}} csoport
keletkezett, a legnagyobb {{dq.largest_group}} képes). A felosztás **csoportonként** történik, osztályonként rétegezve
(70 / 15 / 15% train / validáció / teszt), és a kód assert-tel ellenőrzi, hogy egyetlen csoport sem kerül két oldalra.
Két protokollt használunk:

| Protokoll | Tanító | Validáció | Teszt | Tesztképek, amelyeknek testvére van a tanítóhalmazban |
|---|---:|---:|---:|---:|
| Eredeti (Kaggle train → Kaggle valid) | {{split.original_train}} | {{split.original_val}} | {{split.original_test}} | {{split.original_leak_subset_pct}}% (a teljes train-nel: {{split.original_leak_full_pct}}%) |
| **Szivárgásmentes (csoportos)** | {{split.safe_train}} | {{split.safe_val}} | {{split.safe_test}} | {{split.safe_leak_subset_pct}}% |

A validációs részt csak a korai leállításhoz és a legjobb checkpoint kiválasztásához, a tesztet egyetlen végső méréshez használtuk.
A fő eredmények mindenhol a szivárgásmentes tesztre vonatkoznak; az eredeti protokoll csak az összehasonlítást szolgálja (5.7. fejezet).

### 3.4. Átméretezés, normalizálás, bemeneti pipeline

A `tf.data` pipeline lépései: dekódolás → átméretezés {{cfg.img_size}}×{{cfg.img_size}}-ra (bilineáris, élsimítással) → gyorsítótár →
keverés → augmentáció → {{cfg.batch_size}}-es kötegek → előtöltés. A modellek 0…255 tartományú RGB képet várnak; a **normalizáló
réteg a modell része** (MobileNetV2: x/127,5 − 1; saját CNN: x/255), így a Keras-, TFLite- és ONNX-változat bemeneti szerződése
azonos, és nem fordulhat elő, hogy az alkalmazás másképp skáláz, mint a tanítás. A klasszikus modellnél a skálázást (StandardScaler)
és a dimenziócsökkentést (PCA) az sklearn `Pipeline` tartalmazza, tehát csak a tanítóadatra illeszkednek.

### 3.5. Augmentáció

![10. ábra – Előfeldolgozás és augmentáció: eredeti → átméretezett → normalizált → heurisztikus levélmaszk → standard és robusztus augmentáció.](figures/06_preprocessing_augmentation.png)

Két stratégiát valósítottunk meg (10. ábra). A **standard** tükrözést, 90°-os forgatást, enyhe kivágást és fényerő-/kontrasztváltozást
alkalmaz. A **robusztus** („terepi jellegű”) a labor–terep különbséget célozza: a képek felén egy színalapú, heurisztikus levélmaszk
segítségével **kicseréli a hátteret** procedurális mintára, emellett erős lépték- és színváltoztatást, valamint elmosást használ.
A maszk nem tökéletes (pl. vöröses leveleknél hibázik); ha a maszk területe valószerűtlen, a háttércsere kimarad.

### 3.6. Beágyazások és az osztályok hasonlósága

![11. ábra – ImageNet-en előtanított MobileNetV2 jellemzőinek t-SNE vetülete (finomhangolás előtt), fajok szerint színezve.](figures/07a_embedding_tsne.png)

![12. ábra – Az osztályközéppontok koszinusz-hasonlósága a beágyazási térben.](figures/07b_class_similarity.png)

A 11. ábrán már finomhangolás nélkül is fajonként csoportosulnak a képek, ami indokolja a transfer learninget. A 12. ábra
blokkos szerkezete szerint az azonos fajhoz tartozó osztályok (pl. a paradicsom betegségei) állnak egymáshoz legközelebb –
ezek között várható a legtöbb tévesztés, amit az 5.3. fejezet igazol.

## 4. Modellek

Három megközelítést (és egy opcionális negyediket) építettünk, mindegyiket azonos adatokon és azonos teszthalmazon mérve.

**a) Klasszikus baseline: HOG + színhisztogram → SVM.** Egyetlen sklearn `Pipeline`: `FeatureUnion`(HOG → skálázás → PCA;
HSV-színhisztogram → skálázás) → RBF-kernelű SVM, Platt-kalibrációval a valószínűségekhez ({{cfg.baseline_img_size}}×{{cfg.baseline_img_size}} px bemenet).
A jellemzők validációs pontossága külön-külön: csak HOG ({{abl.hog_dim}} dimenzió) {{abl.hog}}%, csak szín ({{abl.color_dim}} dimenzió) **{{abl.color}}%**.
A kettő egyszerű összefűzése rosszabb, mint a szín egyedül ({{abl.both_unbalanced}}%), mert az RBF-kernel távolságát a nagyobb
összvarianciájú HOG-blokk uralja. Ezért a két blokkot rögzített összvarianciára skáláztuk (a HOG-blokk súlya a validációs halmazon
választott hiperparaméter); így a kombináció {{abl.both}}%-ot ér el, ez lett a baseline. Tanulságos, hogy egy {{abl.color_dim}} elemű színleíró
önmagában ilyen erős: az adathalmazban a szín (és vele a háttér, megvilágítás) sok információt hordoz az osztályról – ez a terepi
általánosítás szempontjából kockázat.

**b) Saját CNN nulláról tanítva.** Kis hálózat ({{m.cnn_safe.params}} paraméter): két lépésközös konvolúció (4× leskálázás), majd három
dupla konvolúciós blokk mélységenként szeparálható konvolúcióval és BatchNorm-mal, globális átlagolás, dropout, softmax.
A tárgy követelménye szerint **kézzel írt aktivációt és veszteségfüggvényt** használ (`src/losses.py`):

* **Mish aktiváció:** f(x) = x · tanh(ln(1 + eˣ));
* **Focal loss** címkesimítással: FL = −Σₖ qₖ (1 − pₖ)^γ log pₖ, ahol q a simított célvektor; γ = 2 mellett a könnyű példák
  súlya lecsökken, γ = 0 esetén pontosan a keresztentrópiát kapjuk.

Mindkettőt egységtesztek ellenőrzik (`tests/test_losses.py`): γ = 0 mellett a veszteség megegyezik a Keras keresztentrópiájával,
címkesimítással a Keras megfelelőjével, a Mish pedig a képlet numerikus értékével.

**c) Transfer learning: MobileNetV2 és MobileNetV3-Small.** ImageNet-en előtanított gerinc, új osztályozó fejjel, két szakaszban:
előbb {{cfg.head_epochs}} epoch csak a fej (befagyasztott gerinc), majd {{cfg.finetune_epochs}} epoch finomhangolás a gerinc felső részével, tizedakkora
tanulási rátával (a BatchNorm rétegek végig befagyasztva). A veszteség ugyanaz a kézzel írt függvény γ = 0, ε = 0,1 beállítással
(címkesimított keresztentrópia). Koszinuszos tanulásiráta-ütemezést, Adam optimalizálót és validációs pontosság szerinti
checkpoint-mentést használtunk.

**d) Opcionális: konvolúciós autoencoder.** Elkészült: {{ae.done}}. 64×64-es képek rekonstrukciójára tanítva felügyelet nélküli
beágyazást és rekonstrukciós hibán alapuló „szokatlanság” nézetet ad (részletek a függelékben).

![13. ábra – Tanítási görbék a szivárgásmentes felosztáson (soronként közös tengely): veszteség és pontosság, tanító (augmentált) és validációs adaton.](figures/08_training_curves.png)

A 13. ábrán a transfer modellek már az első epochokban magas validációs pontosságot érnek el, a finomhangolás (szaggatott vonal után)
további javulást hoz. A nulláról tanított CNN lassabban és ingadozva konvergál, de {{cfg.cnn_epochs}} epoch alatt felzárkózik
(tanítási idő: CNN {{m.cnn_safe.train_min}} perc, MobileNetV2 {{m.mobilenetv2_safe.train_min}} perc, MobileNetV3-Small {{m.mobilenetv3s_safe.train_min}} perc). A tanítógörbe augmentált képeken és dropout mellett készül, ezért
lehet a validációs pontosság alatt.

## 5. Teljesítményanalízis

### 5.1. Modellek összehasonlítása

Mérőszámok a szivárgásmentes teszthalmazon ({{best.n_test}} kép): pontosság, makró-F1 (minden osztály azonos súllyal), top-3 és top-5
pontosság; emellett paraméterszám, a telepíthető fájl mérete és az egy képre jutó CPU-késleltetés (1 szál, TFLite float32; a baseline-nál
a teljes sklearn pipeline).

{{table.model_comparison}}

*A késleltetést nyugalmi állapotú gépen, {{cfg.latency_runs}} futás mediánjaként mértük. A tanítási idők tájékoztató jellegűek: a futások
egy része alatt más folyamatok (kiértékelés, export) is használták a processzort.*

![14. ábra – Bal: pontosság, makró-F1 és top-3 pontosság modellenként. Jobb: makró-F1 a késleltetés függvényében (a buborék területe a fájlméret).](figures/09_model_comparison.png)

A klasszikus baseline {{m.baseline_safe.acc}}%-ot ér el, a nulláról tanított CNN {{m.cnn_safe.acc}}%-ot, a transfer learning
modellek {{m.mobilenetv3s_safe.acc}}% (MobileNetV3-Small) és {{m.mobilenetv2_safe.acc}}% (MobileNetV2) pontosságot. A top-3 pontosság
a transfer modelleknél {{m.mobilenetv3s_safe.top3}}% és {{m.mobilenetv2_safe.top3}}% – ezért mutat az alkalmazás három tippet.

### 5.2. Modellválasztás – nem csak pontosság alapján

A cél mobil/beágyazott eszköz, ezért a választási szabályt előre rögzítettük (`src/evaluate.py: select_model`):
(1) jelöltek a szivárgásmentes felosztáson tanított neurális modellek; (2) „egyformán pontosnak” tekintjük azokat, amelyek
makró-F1-e a legjobbtól legfeljebb {{sel.f1_tol}} százalékponttal marad el; (3) közülük a **legkisebb késleltetésű** nyer;
(4) ha a robusztus augmentációval tanított változat legfeljebb 2 százalékpontot veszít a tiszta teszten, és a terheléses
teszten jobb, azt telepítjük.

A legjobb makró-F1 {{sel.best_f1}}%; a tűréshatáron belül: {{sel.eligible}}. **Kiválasztott architektúra: {{best.model}}**
({{best.params}} paraméter, {{best.size}} MB, {{best.lat}} ms/kép egy szálon, azaz kb. {{best.fps}} kép/s).
A MobileNetV3-Small {{m.mobilenetv3s_safe.size}} MB-os és {{m.mobilenetv3s_safe.lat}} ms-os, makró-F1-e {{m.mobilenetv3s_safe.f1}}% a
MobileNetV2 {{m.mobilenetv2_safe.f1}}%-ával szemben – a tűréshatárról épphogy lemarad, nagyon szűkös eszközön észszerű alternatíva.
A saját CNN a legkisebb ({{m.cnn_safe.size}} MB) és makró-F1-e {{m.cnn_safe.f1}}%, de a legkisebb fájl nem a leggyorsabb: késleltetése
{{m.cnn_safe.lat}} ms – feltehetően azért, mert a Mish aktivációt (tanh és softplus) a futtatókörnyezet lassabban számolja, mint a MobileNet
műveleteit (ezt külön nem mértük ki).
A terheléses teszten (7. fejezet) is elmarad: átlagos pontossága {{stress.mean.cnn_standard}}%, a MobileNetV2-é {{stress.mean.mobilenetv2_standard}}%.
Robusztus változat telepítve: **{{sel.robust_deployed}}** (tiszta teszt makró-F1: standard {{sel.standard_f1}}%, robusztus {{sel.robust_f1}}%;
átlagos pontosság a terheléses teszten: standard {{sel.stress_std}}%, robusztus {{sel.stress_rob}}%). A robusztus változat tehát a terhelt
körülmények között sokkal jobb, de a tiszta teszten a megengedett 2 százalékpontnál többet veszít, ezért az előre rögzített szabály szerint
nem ez a telepített modell. Terepi használatra ettől még ígéretes: a döntést a saját fotókon mért eredmény alapján érdemes felülvizsgálni
(a robusztus modell exportja: `python -m src.export --run mobilenetv2_safe_robust`). A telepített futás: `{{best.run}}`,
a további elemzések erre vonatkoznak: pontosság **{{best.acc}}%**, makró-F1 **{{best.f1}}%**, top-3 {{best.top3}}%, top-5 {{best.top5}}%.

### 5.3. Tévesztési mátrix és a leggyakoribb tévesztések

![15. ábra – A kiválasztott modell normalizált tévesztési mátrixa (a valódi osztály százalékában).](figures/10a_confusion_matrix.png)

![16. ábra – A tíz leggyakoribb tévesztés (valódi → jósolt) példaképekkel: a tévesen osztályozott kép, valamint egy-egy minta a valódi és a jósolt osztályból.](figures/10b_top_confusions.png)

A 15. ábra átlója erős, a hibák kevés osztálypárra koncentrálódnak. A három leggyakoribb tévesztés: {{best.top_confusions}}.
A 16. ábra példaképei alapján ezek jellemzően azonos faj hasonló tünetű betegségei vagy hasonló levélformájú fajok – összhangban a
12. ábra beágyazási hasonlóságaival.

{{table.top_confusions}}

### 5.4. Osztályonkénti teljesítmény

![17. ábra – Osztályonkénti F1 (oszlop), precízió és recall (jelölők) növekvő sorrendben; az öt leggyengébb osztály pirossal.](figures/11_per_class_f1.png)

A {{dq.n_classes}} osztályból {{best.n_classes_f1_above_95}} F1-értéke legalább 95%. A leggyengébbek: {{best.worst_classes}}.
A teljes táblázat: `reports/tables/per_class_metrics_best_model.csv`.

### 5.5. Megbízhatóság (konfidencia) és kalibráció

A címkesimítás miatt a nyers modell **alulmagabiztos**: a teszten a várható kalibrációs hiba (ECE) {{cal.ece_before}}%, az átlagos
konfidencia {{cal.conf_before}}% a {{best.acc}}%-os pontosság mellett. Ezért hőmérséklet-skálázást alkalmaztunk: a validációs adaton
illesztett T = {{cal.T}} értékkel a softmax bemenetét elosztjuk (a jósolt osztály nem változik). A teszten az ECE {{cal.ece_after}}%-ra
változott, az átlagos konfidencia {{cal.conf_after}}%. A skálázás az exportált modell része, így az alkalmazás kalibrált százalékokat mutat.

![18. ábra – Bal: a helyes és a hibás jóslatok konfidencia-eloszlása. Jobb: a küszöb hatása – pontosság a megjelölt és a nem megjelölt képeken, az elkapott hibák és a megjelölt képek aránya.](figures/11b_confidence_threshold.png)

Az alkalmazás {{cfg.threshold}} alatti top-1 valószínűségnél (vagy ha az első két tipp különbsége kisebb, mint {{cfg.margin}}) figyelmeztet.
A {{cfg.threshold}} küszöb a tesztképek {{conf.flagged_pct}}%-át jelöli meg; a megjelölt képeken a pontosság {{conf.acc_flagged}}%, a nem
megjelölteken {{conf.acc_not_flagged}}%, és az összes hiba {{conf.errors_caught}}%-a esik a megjelöltek közé (18. ábra). A figyelmeztetés tehát
valódi információt hordoz, de a hibák nagyobb részét nem szűri ki: a modell a tévedései többségében is magabiztos. Szigorúbb,
{{conf.hi_thr}} küszöbbel a hibák {{conf.hi_errors_caught}}%-a lenne megjelölve, a képek {{conf.hi_flagged_pct}}%-ának megjelölése árán
(a küszöb az alkalmazás oldalsávjában állítható).

### 5.6. Grad-CAM: a levelet vagy a hátteret nézi a modell?

![19. ábra – Grad-CAM hőtérképek: helyes jóslatok (felül) és a legmagabiztosabb hibák (alul).](figures/12_gradcam.png)

A Grad-CAM azt mutatja, mely képrészek növelik a jósolt osztály valószínűségét. Egy osztályonként kiegyensúlyozott, {{cam.n}} képes
mintán a hőtérkép „tömegének” átlagosan {{cam.focus}}%-a esik a (heurisztikusan szegmentált) levélre, miközben a levél a kép
{{cam.mask_area}}%-át fedi. A modell figyelme tehát túlnyomórészt a levélen van, nem a háttéren vagy a kép szélein, és a bemutatott hibás
jóslatoknál is így van (19. ábra alsó sorai) – ezekben a példákban a hiba nem abból fakad, hogy a modell „rossz helyre néz”, hanem hasonló
tünetek összetévesztéséből. Két korlát: (1) a hőtérkép nagyon durva, mert a MobileNetV2 utolsó jellemzőtérképe {{cfg.img_size}} px-es bemenetnél
mindössze 4×4-es, így az egyes foltokat nem különíti el; (2) a levélmaszk színalapú heurisztika, szokatlan színű képeken téved (az ábra
egyik hibás esetén a mért 0% ennek a következménye). A Grad-CAM ezért itt annyit bizonyít, hogy a modell nem a háttérből dönt
ezeken a laborfotókon; azt nem, hogy más háttér előtt is így viselkedne (lásd a 7. fejezet terheléses tesztjét).

### 5.7. A szivárgás hatása: eredeti és szivárgásmentes felosztás

Ugyanazokat a modelleket ugyanakkora tanítóhalmazzal az eredeti Kaggle-felosztáson is betanítottuk és a Kaggle `valid`-on mértük.

{{table.leakage}}

![20. ábra – Bal: teszthiba a két protokoll szerint. Jobb: az eredeti felosztáson belül a hiba azokon a tesztképeken, amelyeknek van, illetve nincs augmentált testvére a tanítóhalmazban.](figures/13_leakage_safe_vs_original.png)

Két megfigyelés adódik.

**(1) Az összesített hiba ennél a léptéknél alig különbözik** (20. ábra, bal oldal): baseline {{leak.baseline.err_orig}}% és {{leak.baseline.err_safe}}%,
saját CNN {{leak.cnn.err_orig}}% és {{leak.cnn.err_safe}}%, MobileNetV2 {{leak.mobilenetv2.err_orig}}% és {{leak.mobilenetv2.err_safe}}% (eredeti, illetve
szivárgásmentes felosztás). Ennek oka, hogy a csökkentett tanítóhalmaz a Kaggle train töredéke, így a tesztképeknek csak
{{split.original_leak_subset_pct}}%-a „szivárgott” ténylegesen (a teljes train használatakor ez {{split.original_leak_full_pct}}% lenne); ráadásul a két
protokoll teszthalmaza nem ugyanazokból a képekből áll, ezért a néhány tizedszázalékpontos eltérés nem értelmezhető.

**(2) A hatás ugyanazon a modellen belül látszik tisztán** (jobb oldal). A Kaggle valid képeit kettéválasztottuk aszerint, hogy van-e
augmentált testvérük a ténylegesen használt tanítóképek között ({{leak.n_leaked}} ilyen kép), és a testvér nélküli képeket ugyanarra az
osztályösszetételre súlyoztuk ({{leak.n_classes}} osztály), hogy az osztályok eltérő nehézsége ne torzítson. A hiba a testvérképes, illetve a
testvér nélküli képeken: baseline {{leak.baseline.err_leaked}}% és {{leak.baseline.err_clean}}%, saját CNN {{leak.cnn.err_leaked}}% és {{leak.cnn.err_clean}}%,
MobileNetV2 {{leak.mobilenetv2.err_leaked}}% és {{leak.mobilenetv2.err_clean}}%. Ha tehát a tesztkép egy másolata szerepelt a tanításban, a modell
ritkábban hibázik rajta – a mérés ezeken a képeken nem az általánosítást méri.

Következtetés: a Kaggle `valid` nem független teszthalmaz. Teljes léptékű tanításnál, ahol a valid képek {{dq.leak_pct}}%-a érintett, az
optimista torzítás várhatóan nagyobb az itt mértnél; ezt a csökkentett lépték miatt közvetlenül nem mértük meg.

## 6. Becsomagolás

A kiválasztott modellt hőmérséklet-skálázással együtt exportáltuk (`src/export.py`): TFLite float32, float16, dinamikus tartományú
és teljes egész értékű (int8, float be-/kimenettel) kvantálással, valamint ONNX (opset 13) formátumban. A címkesorrend egyetlen
forrása a `models/labels.json`, amelyet a tanítás, az export, az alkalmazás és az edge-szkript is használ; a `model_card.json`
rögzíti a bemeneti szerződést és a származást.

**Ellenőrzés.** {{exp.n}} osztályonként kiegyensúlyozott tesztképen hasonlítottuk össze az exportált fájlok kimenetét a Keras-modellével:

{{table.export}}

![21. ábra – Export-ellenőrzés: fájlméret, CPU-késleltetés és top-1 egyezés a Keras-modellel formátumonként.](figures/15_export_verification.png)

A float32 TFLite és az ONNX a Keras-modellel gyakorlatilag azonos kimenetet ad (legnagyobb valószínűség-eltérés {{exp.tfl_float32.maxdiff}},
illetve {{exp.onnx.maxdiff}}; top-1 egyezés {{exp.tfl_float32.agree}}% és {{exp.onnx.agree}}%). A float16 változat fele akkora
({{exp.tfl_fp16.size}} MB) {{exp.tfl_fp16.agree}}% egyezéssel. A kvantált változatok kisebbek, de nem ingyen: a dinamikus tartományú változat
pontossága {{exp.tfl_dynamic.acc}}%, a teljes int8 változaté {{exp.tfl_int8.acc}}% (top-1 egyezés {{exp.tfl_int8.agree}}%) a referencia {{exp.keras.acc}}%-ával
szemben, ezért az alkalmazás alapértelmezése a float32 TFLite. A top-3 *halmaz* egyezése a kvantált változatoknál azért alacsony, mert a
kalibrált modell a második–harmadik helyre gyakran nullához közeli valószínűségeket ad, amelyek sorrendje a legkisebb numerikus
eltérésre is megváltozik – a gyakorlatban a top-1 egyezés és a pontosság a mérvadó.

**Előfeldolgozási paritás.** Az alkalmazás és az edge-szkript Pillow-val méretez, a tanítás TensorFlow-val. {{par.n}} tesztképen a két
útvonal top-1 egyezése {{par.agree}}%, a pontosság {{par.acc_app}}% (alkalmazás) és {{par.acc_tf}}% (tanítási pipeline).

## 7. Valós eszközös teszt

**CPU-futtatókörnyezet.** A célhardvert TFLite-, illetve ONNX Runtime-futtatással közelítettük ugyanezen a laptopon: a float32 TFLite
modell egy szálon {{exp.tfl_float32.lat}} ms/kép, az ONNX {{exp.onnx.lat}} ms/kép (medián; a Keras-modell {{exp.keras.lat}} ms).
Négy szálon a TFLite {{best.lat4}} ms.

**Raspberry Pi.** Az `edge/raspberry_pi_infer.py` önálló szkript (csak numpy, Pillow és egy TFLite-futtató kell hozzá): egy képet,
egy mappát vagy a Pi-kamera képét osztályozza, és késleltetést mér. **Valódi Raspberry Pi hardveren nem tudtuk kipróbálni**; a szkriptet
ezen a laptopon futtattuk (05-ös notebook), a Pi-n várható késleltetés ennél lényegesen nagyobb lesz.

**Saját fotók (valós domain).** Állapot: **{{own.status_hu}}**. A kiértékelés ugyanazzal az exportált TFLite-fájllal és ugyanazzal az
előfeldolgozással történik, mint az alkalmazásban (`make own`), az eredmény automatikusan bekerül a 22. ábrába.

**Kontrollált terheléses teszt (közelítés, nem valós fotók).** Amíg nincs saját fotó, a domain-eltolódást szintetikusan közelítettük:
a tesztképeket sötétítettük, világosítottuk, meleg fényűre színeztük, elmostuk, lekicsinyítve a szélre toltuk, illetve a levelet más
levélfotókból kevert, zsúfolt háttérre helyeztük (23. ábra). A zsúfolt háttér szándékosan más családból való, mint a robusztus
augmentáció procedurális hátterei.

{{table.stress}}

![22. ábra – Domain gap: pontosság szintetikus eltolódások mellett standard és robusztus augmentációval tanítva, valamint a labor- és a valós fotók összevetése (a jobb oldali panel a saját fotók hozzáadása után töltődik ki).](figures/14_domain_gap.png)

![23. ábra – A terheléses teszt körülményei két tesztképen.](figures/14b_stress_examples.png)

A standard augmentációval tanított MobileNetV2 átlagos pontossága a terhelt körülmények között {{stress.mean_standard}}% (legrosszabb eset:
{{stress.min_standard}}%), a robusztus augmentációval tanítotté {{stress.mean_robust}}% (legrosszabb: {{stress.min_robust}}%). Részletesen:

* **Elmosás:** a standard modell {{stress.mobilenetv2_standard.blur}}%-ra esik vissza, a robusztus {{stress.mobilenetv2_robust.blur}}%-ot tart – a finom
  folttextúra elvesztése a standard modellt nagyon megzavarja.
* **Zsúfolt háttér:** {{stress.mobilenetv2_standard.background_clutter}}% → {{stress.mobilenetv2_robust.background_clutter}}%; a **kombinált** esetben
  (meleg fény + zsúfolt háttér + elmosás) {{stress.mobilenetv2_standard.combined}}% → {{stress.mobilenetv2_robust.combined}}%.
* **Megvilágítás** (sötétebb, világosabb, meleg fény): az ImageNet-en előtanított modellek alig érzékenyek rá
  ({{stress.mobilenetv2_standard.dark}}%, {{stress.mobilenetv2_standard.bright}}%, {{stress.mobilenetv2_standard.warm_light}}%), a nulláról tanított saját CNN
  viszont meleg fényben {{stress.cnn_standard.warm_light}}%-ra, a kombinált esetben {{stress.cnn_standard.combined}}%-ra zuhan – erősen a színre támaszkodik.
* **Kicsi, nem középen lévő levél:** itt a robusztus változat **rosszabb** ({{stress.mobilenetv2_robust.small_offcentre}}% a standard
  {{stress.mobilenetv2_standard.small_offcentre}}%-ával szemben). Az ok: az augmentáció csak belenagyít a képbe (kivágás), kicsinyíteni nem kicsinyít,
  így a kisebb levél a tanítási eloszláson kívül esik – konkrét javítási irány a kicsinyítés/kitöltés felvétele az augmentációba.

A robusztus augmentáció ára a tiszta teszten {{m.mobilenetv2_safe_robust.acc}}% a {{m.mobilenetv2_safe.acc}}% helyett. Mindez megmutatja, mennyire
érzékeny a modell a háttérre és az élességre, és hogy a célzott augmentáció sokat segít – de **nem helyettesíti** a valódi fotókon végzett
mérést, mert a szintetikus eltolódás nem fedi le a terepi képek minden sajátosságát (több levél, takarás, más kameratípus).

## 8. Alkalmazás

**Streamlit webalkalmazás** (`app/streamlit_app.py`, magyar és angol felület): fotófeltöltés, kamera vagy példakép → top-3 becslés
valószínűséggel, „egészséges / betegség gyanúja” jelzés, rövid leírás és teendők mind a {{dq.n_classes}} osztályhoz, valamint
figyelmeztetés bizonytalan becslésnél. Az alkalmazás az exportált TFLite-modellt futtatja (TensorFlow nélkül), és kiírja a következtetési időt.

![24. ábra – A futó alkalmazás képernyőképe: magabiztos, helyes jóslat (headless Chromiummal készítve).](figures/16a_app_high_confidence.png)

![25. ábra – A futó alkalmazás képernyőképe: bizonytalan eset a figyelmeztetéssel.](figures/16b_app_low_confidence.png)

**Docker.** A `Dockerfile` karcsú képet épít (python:3.11-slim, Streamlit, LiteRT/ONNX Runtime, a modellfájlok), a `docker-compose.yml`
a 8501-es porton indítja. {{docker.status_hu}}

**Mobil.** A `mobile/README.md` leírja a bemeneti szerződést és egy Flutter-, illetve Android-/iOS-integráció lépéseit a float16 TFLite
modellel. **Mobilalkalmazást nem építettünk és nem futtattunk**, ezért ezt nem állítjuk működőnek; ami ellenőrzött, az a modellfájl
viselkedése a TFLite-futtatóban.

## 9. Korlátok és tanulságok

**Korlátok**

* **Csökkentett lépték:** GPU hiányában osztályonként {{cfg.train_per_class}} képen, {{cfg.img_size}} px-en, kevés epochkal tanítottunk. A teljes
  adaton, nagyobb felbontással jobb eredmény várható; ezt nem mértük.
* **A „szivárgásmentes” nem tökéletes:** a csoportosítás az augmentált másolatokat és a közel-duplikátumokat kezeli, de a PlantVillage-ben
  ugyanarról a levélről, ugyanabban a fotózási helyzetben több különböző kép is készült; ezek továbbra is átkerülhetnek a két oldalra.
* **Laborfotók, domain gap:** a valós pontosság a saját fotók nélkül ismeretlen ({{own.status_hu}}). A terheléses teszt csak közelítés.
* **Zárt osztálykészlet:** a modell mindig a {{dq.n_classes}} osztály egyikét adja vissza, nem levelet ábrázoló képre is; a
  bizonytalansági figyelmeztetés ezt csak részben kezeli.
* **Nem ellenőrzött elemek:** Raspberry Pi hardver és mobilalkalmazás (egyiket sem tudtuk futtatni). Docker: {{docker.status_hu}}
* **Egyetlen futás, mért szórás nélkül:** modellenként egyszer, egy véletlen maggal ({{cfg.seed}}) tanítottunk. Egyetlen konfigurációt
  (MobileNetV3-Small, robusztus augmentáció) – egy tévedésből törölt futás pótlása miatt – kétszer is betanítottunk azonos beállítással:
  {{rerun.first}}% és {{rerun.second}}% tesztpontosság adódott ({{rerun.diff}} százalékpont eltérés, mert a többszálú CPU-tanítás nem
  determinisztikus). A modellek közti ennél kisebb különbségek – például az, hogy a MobileNetV3-Small éppen a tűréshatáron kívül esik –
  ezért nem tekinthetők megbízhatónak.

**Tanulságok**

1. **Az adat ellenőrzése többet ért, mint egy újabb modell.** A {{dq.leak_pct}}%-os szivárgás és a színcsatorna-cserés duplikátumok csak a
   fájlnevek és a perceptuális hash vizsgálatával derültek ki.
2. **A magas pontosság gyanús.** Egy {{abl.color_dim}} dimenziós színhisztogram {{abl.color}}%-os validációs pontossága jelzi, hogy az
   adathalmazban a szín és a háttér „súg”.
3. **A transfer learning a legpontosabb, de a kis saját CNN is közel került:** osztályonként {{cfg.train_per_class}} képpel a MobileNetV2
   {{m.mobilenetv2_safe.acc}}%, a {{m.cnn_safe.size}} MB-os, nulláról tanított CNN {{m.cnn_safe.acc}}%. A laborfotók „könnyű” feladatot jelentenek;
   a különbség a terhelt körülmények között nagyobb ({{stress.mean.mobilenetv2_standard}}% és {{stress.mean.cnn_standard}}%).
4. **A modellválasztás a céleszköztől függ:** a szabályt (pontossági tűrés + késleltetés) előre rögzítettük.
5. **Az exportot mérni kell:** a float32/ONNX változat azonos a Kerasszal, a kvantált változatoknál viszont a táblázat szerinti eltérés van.

**Lehetséges folytatás:** saját fotók gyűjtése és a domain gap valós mérése; terepi képekkel (pl. PlantDoc adathalmaz) kiegészített
tanítás; „nem levél / ismeretlen” osztály; teljes léptékű tanítás GPU-n; több véletlen maggal mért szórás; mérés valódi Raspberry Pi-n és telefonon.

## Függelék

### A. Reprodukálhatóság

* Rögzített véletlen mag ({{cfg.seed}}) a Python, NumPy és TensorFlow számára; rögzített csomagverziók (`requirements.txt`);
  minden futás `run_info.json` fájlja tartalmazza a beállításokat és a verziókat.
* Egy parancsos pipeline: `make data eda train eval export figures`, kis léptékű bizonyítás: `make all PROFILE=smoke`.
* A többszálú CPU-tanítás nem bitre determinisztikus: azonos beállítással megismételt tanításnál {{rerun.diff}} százalékpont eltérést mértünk
  a tesztpontosságban (9. fejezet), újrafuttatáskor tehát néhány tizedszázalékpontos különbség várható.
* A teljes pipeline-t tiszta állapotból, kis léptékben (`make all PROFILE=smoke`, majd `scripts/finalize.sh smoke`) újrafuttattuk: hiba nélkül
  lefutott, a `reports/smoke/` mappába írt, a fő eredményeket nem érintette (a `smoke` profil számai szándékosan értelmetlenek).
* A jelentés számai sablonból, a mentett metrikafájlokból kerülnek a szövegbe (`make report`), kézi másolás nélkül.

### B. Opcionális autoencoder

![26. ábra – Konvolúciós autoencoder: tipikus és legnagyobb rekonstrukciós hibájú képek (bemenet és rekonstrukció), valamint a látens vektorok t-SNE vetülete.](figures/17_autoencoder.png)

A 64×64-es képeken {{ae.epochs}} epochig tanított autoencoder teszt rekonstrukciós hibája (MSE) {{ae.mse}}. A látens térben felügyelet nélkül
csak gyenge faj szerinti rendeződés látszik (leginkább a kukorica és a szőlő különül el), a legnagyobb hibájú képek pedig a túlexponált,
világos hátterű vagy természetes hátterű fotók – ez egyszerű
anomáliaszűrőként használható lenne, de ebben a projektben csak szemléltetés.

### C. Eredményfájlok

`reports/tables/model_comparison.csv`, `leakage_comparison.csv`, `stress_test.csv`, `export_verification.csv`, `data_quality.csv`,
`per_class_metrics_best_model.csv`, `top_confusions.csv`, `confidence_threshold.csv`, `calibration.json`, `model_selection.json`;
futásonként: `models/runs/<futás>/{history.csv, metrics_test.json, preds_test.npz, run_info.json}`.
