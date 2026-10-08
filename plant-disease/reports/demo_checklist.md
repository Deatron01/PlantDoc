# Demó ellenőrzőlista (1 oldal)



**Cél:** 3–4 perces élő bemutató a Streamlit alkalmazással. Modell: MobileNetV2 (9,06 MB TFLite), teszt pontosság 96,7%.

## Előző este

- [ ] `cd plant-disease && make test` – az egységtesztek zöldek.
- [ ] `make app` → böngészőben `http://localhost:8501` megnyílik, egy példakép eredményt ad.
- [ ] A `reports/slides.pptx` megnyílik a bemutató gépen; a betűk és ábrák rendben vannak.
- [ ] Tartalék: a `reports/figures/16a_app_high_confidence.png` és `16b_app_low_confidence.png` képernyőképek megvannak (a diákban is szerepelnek).
- [ ] Ha lesznek saját fotók: `data/own_photos/<osztály>/` feltöltve, `make own && make report slides` lefutott.
- [ ] Laptop töltőn, alvó mód kikapcsolva, értesítések némítva.

## Indítás (a bemutató előtt 5 perccel)

1. Terminál: `cd plant-disease && make app` (vagy Dockerrel: `docker compose up -d`).
2. Böngésző: `http://localhost:8501` – teljes képernyő, nyelv: Magyar.
3. Készíts elő a telefonon vagy az asztalon 1–2 saját levélfotót, és legyen kéznél egy „nem levél” kép is.

## Mit mutass meg (sorrendben)

| # | Lépés | Mit mondj |
|---|---|---|
| 1 | **Példaképek** fül → egy beteg levél (pl. paradicsom alternáriás levélfoltosság) | Top-3 tipp valószínűséggel, piros „betegség gyanúja” jelzés, leírás és teendők. A kép feldolgozása néhány ms (kiírva a kép alatt). |
| 2 | Egy egészséges levél példaképe | Zöld jelzés; a top-3 pontosság a teszten 99,8%. |
| 3 | **Feltöltés** fül → saját fotó (természetes háttérrel) | Ez a nehéz eset: a modell laborfotókon tanult. Ha téved vagy bizonytalan, megjelenik a sárga figyelmeztetés – ez a domain gap élőben. |
| 4 | „Nem levél” kép feltöltése | A modell mindig a 38 osztály egyikét adja; a figyelmeztetés (0,60 alatti valószínűség) jelzi a bizonytalanságot. Ez ismert korlát. |
| 5 | Oldalsáv: modellinformáció, küszöb csúszka | 9,06 MB-os TFLite-modell, TensorFlow nélkül fut; ugyanez a fájl menne telefonra vagy Raspberry Pi-re. |
| 6 | (Ha van idő) terminál: `python edge/raspberry_pi_infer.py --benchmark 100` | Késleltetésmérés az edge-szkripttel: ezen a gépen kb. 4,9 ms/kép egy szálon. |

## Ha valami nem működik

| Hiba | Teendő |
|---|---|
| Nincs hálózat | Nem kell: az alkalmazás teljesen helyben fut (`localhost`). |
| A Docker nem indul | Használd a `make app` parancsot (nem kell hozzá Docker). |
| A `make app` hibát ad / foglalt a port | `.venv/bin/python -m streamlit run app/streamlit_app.py --server.port 8502`, majd `http://localhost:8502`. |
| A kamera nem engedélyezett a böngészőben | Használd a **Feltöltés** vagy a **Példaképek** fület. |
| Az alkalmazás egyáltalán nem indul | Mutasd a diákban lévő képernyőképeket (16a, 16b), és futtasd: `python edge/raspberry_pi_infer.py --image app/examples/<kép>.jpg` – ez a terminálban ad top-3 eredményt. |
| HEIC (iPhone) fotó nem töltődik be | Küldd át JPG-ként, vagy válts a telefonon „Legkompatibilisebb” formátumra. |

## Amit érdemes kimondani

- A fő szám (96,7%) a **szivárgásmentes** teszten mért érték; a Kaggle `valid` képeinek 61,8%-a a tanítóképek másolata.
- Valós fotókon a pontosság alacsonyabb – saját fotós mérés: még nem készült el – a `data/own_photos/` mappa üres, a valós pontosság ezért ismeretlen.
- Nem ellenőrzött: Raspberry Pi hardver, mobilalkalmazás. Docker: Ellenőrizve: a konténer felépült és kiszolgál. Részlet: image plantdoc-app:latest (274 MB) built; /_stcore/health returned 200 on http://localhost:8501 (2026-10-08 07:17). A konténerben futó alkalmazásba a böngészőn keresztül feltöltött tesztképre adott jóslat megegyezett a helyben futtatott modellével (futtató a konténerben: LiteRT).
