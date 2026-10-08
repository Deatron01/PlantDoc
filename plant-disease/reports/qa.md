# Várható kérdések és válaszok



Tíz valószínű oktatói kérdés rövid, a tényleges eredményeken alapuló válasszal. A számok a mentett metrikafájlokból származnak.

**1. Honnan tudod, hogy a modell nem „magolt”? Miért nem a Kaggle valid halmazon mértél?**
Mert a Kaggle `valid` 17 572 képéből 10 856 (61,8%) egy `train`-beli fotó tükrözött vagy
elforgatott másolata – ezt a fájlnevekből és perceptuális hash-sel is kimutattam. Ezért forráskép szerint csoportosított,
szivárgásmentes train/validáció/teszt felosztást készítettem, és a fő számok (96,7% pontosság, 96,7% makró-F1) erre vonatkoznak.
A hatást is megmértem: ugyanazon a modellen belül a saját CNN hibája azokon a tesztképeken, amelyeknek másolata szerepelt a tanításban,
2,7%, a többin – azonos osztályösszetétel mellett – 4,3%. Az összesített hiba a két felosztáson ennél a kis
tanítóméretnél alig tér el (4,7% és 4,7%), mert a tesztképeknek csak 19,5%-a szivárgott ténylegesen.

**2. Mi a különbség a validációs és a teszthalmaz között, és mire használtad őket?**
A validációs halmazzal választottam ki a legjobb checkpointot (korai leállítás), és ezen illesztettem a kalibrációs hőmérsékletet.
A teszthalmazt (13 136 kép) csak a végső méréshez használtam, a modellválasztás hiperparamétereit nem hangoltam rajta.
A három rész között nincs közös forráskép-csoport, ezt a kód assert-tel ellenőrzi.

**3. Miért éppen ezt a modellt választottad, ha nem (csak) a pontosság döntött?**
A cél telefon vagy beágyazott eszköz, ezért előre rögzített szabályt alkalmaztam: a legjobb makró-F1-től legfeljebb 1 százalékponttal
elmaradó modellek közül a leggyorsabb nyer. A tűréshatáron belül: MobileNetV2. A kiválasztott MobileNetV2 9,06 MB és
4,9 ms/kép egy CPU-szálon. A MobileNetV3-Small kisebb (3,82 MB, 1,1 ms), makró-F1-e
95,6% a MobileNetV2 96,7%-ával szemben.

**4. Mit csinál a saját veszteségfüggvény és az aktiváció, és honnan tudod, hogy helyes?**
A focal loss a keresztentrópiát (1 − p)^γ tényezővel súlyozza, így a már jól osztályozott, könnyű példák kevésbé számítanak; címkesimítást
is tartalmaz. A Mish aktiváció x · tanh(softplus(x)), sima és nem monoton. Mindkettőt kézzel írtam, és egységtesztek igazolják:
γ = 0 esetén a veszteség megegyezik a Keras keresztentrópiájával, a Mish pedig a képlet numerikus értékével.

**5. Mennyivel jobb a transfer learning, mint a saját CNN, és megérte-e?**
A tiszta teszten kisebb a különbség, mint várnánk: MobileNetV2 96,7%, a nulláról tanított, 0,64 MB-os saját CNN
95,3%. A laborfotók „könnyű” feladatot jelentenek. A transfer learning előnye máshol látszik: rövidebb tanítás
(33 perc a CNN 50 percével szemben), gyorsabb következtetés (4,9 ms a CNN
9,1 ms-ával szemben), és a terhelt körülmények közti átlagos pontosság 76,2% a CNN
53,8%-ával szemben.

**6. Mely osztályokat téveszti a modell, és miért?**
A leggyakoribb tévesztések: Paradicsom: alternáriás levélfoltosság → Paradicsom: szeptóriás levélfoltosság (7,5%, n=27); Paradicsom: alternáriás levélfoltosság → Paradicsom: korineszpórás levélfoltosság (7,0%, n=25); Paradicsom: korineszpórás levélfoltosság → Paradicsom: kétfoltos takácsatka (7,1%, n=24). Ezek jellemzően ugyanazon faj hasonló tünetű betegségei; a beágyazások
osztály-hasonlósági térképe ezt előre jelezte. A leggyengébb osztályok: Paradicsom: alternáriás levélfoltosság (F1 83,1%); Paradicsom: korineszpórás levélfoltosság (F1 85,6%); Paradicsom: szeptóriás levélfoltosság (F1 89,5%); Paradicsom: kétfoltos takácsatka (F1 90,8%); Paradicsom: paradicsomvész (F1 90,9%).

**7. Működik-e valódi, kertben készült fotókon?**
Gyengébben, mint a teszten – a tanítóképek egyszínű hátterű laborfotók. Saját fotós mérés: még nem készült el – a `data/own_photos/` mappa üres, a valós pontosság ezért ismeretlen. Kontrollált
terheléses teszttel közelítettem: megvilágítás-, élesség- és háttérváltozás mellett a standard modell átlagos pontossága
76,2% (legrosszabb eset 44,6%), a robusztus augmentációval tanítotté 85,6%
(legrosszabb 63,7%). Ez közelítés, a valódi mérést a saját fotók adják.

**8. A levelet nézi a modell, vagy a hátteret?**
A Grad-CAM szerint a figyelem átlagosan 87%-a esik a levélre, miközben a levél a kép 48%-át fedi – ezeken a laborfotókon
tehát a levelet nézi. A térkép viszont durva (4×4-es jellemzőtérkép), és ez nem garancia más háttér előtt: a terheléses teszten zsúfolt
háttérrel a pontosság 79,5%-ra esik. Figyelmeztető jel az is, hogy egy 54 dimenziós színhisztogram önmagában 87,2%-os
validációs pontosságot ér el: az adathalmazban a szín és a háttér sokat elárul az osztályról.

**9. Honnan tudod, hogy az exportált modell ugyanazt adja, mint az eredeti?**
1 140 tesztképen összehasonlítottam a kimeneteket: a float32 TFLite top-1 egyezése 100,00%, a legnagyobb
valószínűség-eltérés 1,7e-05; az ONNX-é 100,00% és 7,4e-06. A float16 változat fele akkora
(4,56 MB), egyezése 99,82%. Az int8 változat egyezése 92,37%, pontossága 91,9% –
ezért az alapértelmezés a float32. Az alkalmazás és a tanítás eltérő képátméretezését is ellenőriztem (99,2% egyezés).

**10. Mennyire megbízható a kiírt százalék, és mit tesz az alkalmazás, ha bizonytalan?**
A nyers modell a címkesimítás miatt alulmagabiztos volt (ECE 12,6%), ezért hőmérséklet-skálázással kalibráltam a validációs
adaton (T = 0,52); a teszten az ECE 0,6% lett. A 0,60 alatti valószínűségnél az alkalmazás figyelmeztet:
ez a tesztképek 1,9%-át érinti, ezeken a pontosság 50,0%, a többin 97,6%.

## Tartalék kérdések

**Mi nem futott le vagy nincs ellenőrizve?** A teljes léptékű tanítás (GPU hiányában), a Raspberry Pi hardveres mérés és a mobilalkalmazás.
Docker: Ellenőrizve: a konténer felépült és kiszolgál. Részlet: image plantdoc-app:latest (274 MB) built; /_stcore/health returned 200 on http://localhost:8501 (2026-10-08 07:17). A konténerben futó alkalmazásba a böngészőn keresztül feltöltött tesztképre adott jóslat megegyezett a helyben futtatott modellével (futtató a konténerben: LiteRT). Saját fotók: még nem készült el – a `data/own_photos/` mappa üres, a valós pontosság ezért ismeretlen.

**Mit csinálnál másképp több idővel?** Terepi képeket vennék a tanításba, „ismeretlen / nem levél” osztályt adnék hozzá, több véletlen
maggal mérném a szórást, és valódi eszközön mérném a késleltetést.

**Miért 128×128-as a bemenet?** A CPU-s tanítás ideje miatt; a kisebb bemenet az eszközön is gyorsabb. A `full` profil 224 px-et
használ, de azt nem futtattam le.
