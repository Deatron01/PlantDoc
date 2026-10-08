# Várható kérdések és válaszok

{{note.profile}}

Tíz valószínű oktatói kérdés rövid, a tényleges eredményeken alapuló válasszal. A számok a mentett metrikafájlokból származnak.

**1. Honnan tudod, hogy a modell nem „magolt”? Miért nem a Kaggle valid halmazon mértél?**
Mert a Kaggle `valid` {{dq.n_valid}} képéből {{dq.valid_images_with_source_in_train}} ({{dq.leak_pct}}%) egy `train`-beli fotó tükrözött vagy
elforgatott másolata – ezt a fájlnevekből és perceptuális hash-sel is kimutattam. Ezért forráskép szerint csoportosított,
szivárgásmentes train/validáció/teszt felosztást készítettem, és a fő számok ({{best.acc}}% pontosság, {{best.f1}}% makró-F1) erre vonatkoznak.
A hatást is megmértem: ugyanazon a modellen belül a saját CNN hibája azokon a tesztképeken, amelyeknek másolata szerepelt a tanításban,
{{leak.cnn.err_leaked}}%, a többin – azonos osztályösszetétel mellett – {{leak.cnn.err_clean}}%. Az összesített hiba a két felosztáson ennél a kis
tanítóméretnél alig tér el ({{leak.cnn.err_orig}}% és {{leak.cnn.err_safe}}%), mert a tesztképeknek csak {{split.original_leak_subset_pct}}%-a szivárgott ténylegesen.

**2. Mi a különbség a validációs és a teszthalmaz között, és mire használtad őket?**
A validációs halmazzal választottam ki a legjobb checkpointot (korai leállítás), és ezen illesztettem a kalibrációs hőmérsékletet.
A teszthalmazt ({{best.n_test}} kép) csak a végső méréshez használtam, a modellválasztás hiperparamétereit nem hangoltam rajta.
A három rész között nincs közös forráskép-csoport, ezt a kód assert-tel ellenőrzi.

**3. Miért éppen ezt a modellt választottad, ha nem (csak) a pontosság döntött?**
A cél telefon vagy beágyazott eszköz, ezért előre rögzített szabályt alkalmaztam: a legjobb makró-F1-től legfeljebb {{sel.f1_tol}} százalékponttal
elmaradó modellek közül a leggyorsabb nyer. A tűréshatáron belül: {{sel.eligible}}. A kiválasztott {{best.model}} {{best.size}} MB és
{{best.lat}} ms/kép egy CPU-szálon. A MobileNetV3-Small kisebb ({{m.mobilenetv3s_safe.size}} MB, {{m.mobilenetv3s_safe.lat}} ms), makró-F1-e
{{m.mobilenetv3s_safe.f1}}% a MobileNetV2 {{m.mobilenetv2_safe.f1}}%-ával szemben.

**4. Mit csinál a saját veszteségfüggvény és az aktiváció, és honnan tudod, hogy helyes?**
A focal loss a keresztentrópiát (1 − p)^γ tényezővel súlyozza, így a már jól osztályozott, könnyű példák kevésbé számítanak; címkesimítást
is tartalmaz. A Mish aktiváció x · tanh(softplus(x)), sima és nem monoton. Mindkettőt kézzel írtam, és egységtesztek igazolják:
γ = 0 esetén a veszteség megegyezik a Keras keresztentrópiájával, a Mish pedig a képlet numerikus értékével.

**5. Mennyivel jobb a transfer learning, mint a saját CNN, és megérte-e?**
A tiszta teszten kisebb a különbség, mint várnánk: MobileNetV2 {{m.mobilenetv2_safe.acc}}%, a nulláról tanított, {{m.cnn_safe.size}} MB-os saját CNN
{{m.cnn_safe.acc}}%. A laborfotók „könnyű” feladatot jelentenek. A transfer learning előnye máshol látszik: rövidebb tanítás
({{m.mobilenetv2_safe.train_min}} perc a CNN {{m.cnn_safe.train_min}} percével szemben), gyorsabb következtetés ({{m.mobilenetv2_safe.lat}} ms a CNN
{{m.cnn_safe.lat}} ms-ával szemben), és a terhelt körülmények közti átlagos pontosság {{stress.mean.mobilenetv2_standard}}% a CNN
{{stress.mean.cnn_standard}}%-ával szemben.

**6. Mely osztályokat téveszti a modell, és miért?**
A leggyakoribb tévesztések: {{best.top_confusions}}. Ezek jellemzően ugyanazon faj hasonló tünetű betegségei; a beágyazások
osztály-hasonlósági térképe ezt előre jelezte. A leggyengébb osztályok: {{best.worst_classes}}.

**7. Működik-e valódi, kertben készült fotókon?**
Gyengébben, mint a teszten – a tanítóképek egyszínű hátterű laborfotók. Saját fotós mérés: {{own.status_hu}}. Kontrollált
terheléses teszttel közelítettem: megvilágítás-, élesség- és háttérváltozás mellett a standard modell átlagos pontossága
{{stress.mean_standard}}% (legrosszabb eset {{stress.min_standard}}%), a robusztus augmentációval tanítotté {{stress.mean_robust}}%
(legrosszabb {{stress.min_robust}}%). Ez közelítés, a valódi mérést a saját fotók adják.

**8. A levelet nézi a modell, vagy a hátteret?**
A Grad-CAM szerint a figyelem átlagosan {{cam.focus}}%-a esik a levélre, miközben a levél a kép {{cam.mask_area}}%-át fedi – ezeken a laborfotókon
tehát a levelet nézi. A térkép viszont durva (4×4-es jellemzőtérkép), és ez nem garancia más háttér előtt: a terheléses teszten zsúfolt
háttérrel a pontosság {{stress.mobilenetv2_standard.background_clutter}}%-ra esik. Figyelmeztető jel az is, hogy egy {{abl.color_dim}} dimenziós színhisztogram önmagában {{abl.color}}%-os
validációs pontosságot ér el: az adathalmazban a szín és a háttér sokat elárul az osztályról.

**9. Honnan tudod, hogy az exportált modell ugyanazt adja, mint az eredeti?**
{{exp.n}} tesztképen összehasonlítottam a kimeneteket: a float32 TFLite top-1 egyezése {{exp.tfl_float32.agree}}%, a legnagyobb
valószínűség-eltérés {{exp.tfl_float32.maxdiff}}; az ONNX-é {{exp.onnx.agree}}% és {{exp.onnx.maxdiff}}. A float16 változat fele akkora
({{exp.tfl_fp16.size}} MB), egyezése {{exp.tfl_fp16.agree}}%. Az int8 változat egyezése {{exp.tfl_int8.agree}}%, pontossága {{exp.tfl_int8.acc}}% –
ezért az alapértelmezés a float32. Az alkalmazás és a tanítás eltérő képátméretezését is ellenőriztem ({{par.agree}}% egyezés).

**10. Mennyire megbízható a kiírt százalék, és mit tesz az alkalmazás, ha bizonytalan?**
A nyers modell a címkesimítás miatt alulmagabiztos volt (ECE {{cal.ece_before}}%), ezért hőmérséklet-skálázással kalibráltam a validációs
adaton (T = {{cal.T}}); a teszten az ECE {{cal.ece_after}}% lett. A {{cfg.threshold}} alatti valószínűségnél az alkalmazás figyelmeztet:
ez a tesztképek {{conf.flagged_pct}}%-át érinti, ezeken a pontosság {{conf.acc_flagged}}%, a többin {{conf.acc_not_flagged}}%.

## Tartalék kérdések

**Mi nem futott le vagy nincs ellenőrizve?** A teljes léptékű tanítás (GPU hiányában), a Raspberry Pi hardveres mérés és a mobilalkalmazás.
Docker: {{docker.status_hu}} Saját fotók: {{own.status_hu}}.

**Mit csinálnál másképp több idővel?** Terepi képeket vennék a tanításba, „ismeretlen / nem levél” osztályt adnék hozzá, több véletlen
maggal mérném a szórást, és valódi eszközön mérném a késleltetést.

**Miért 128×128-as a bemenet?** A CPU-s tanítás ideje miatt; a kisebb bemenet az eszközön is gyorsabb. A `full` profil {{cfg.full_img_size}} px-et
használ, de azt nem futtattam le.
