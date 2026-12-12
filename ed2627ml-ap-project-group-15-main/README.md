# Model d'expected goals (xG) amb StatsBomb Open Data

Projecte d'Aprenentatge Computacional (UAB, 2026-27), proposta 2, *Football analyst: the xG model*.

**Objectiu:** estimar la probabilitat que un xut acabi en gol a partir del que se sap en el moment del xut. També volem agrupar els jugadors pel seu estil de xut i trobar jugadors semblants.

Els números d'aquest document surten de les execucions incloses al repositori (`reports/` i `outputs/`).

---

## Dades

- **Font:** [StatsBomb Open Data](https://github.com/statsbomb/open-data), descarregades amb [`statsbombpy`](https://github.com/statsbomb/statsbombpy).
- **Competicions:** La Liga 2020/21, Mundial 2018 i Mundial 2022 (`pipeline/config.py`).
- **Mida:** 3.959 xuts de 163 partits. Són gols l'11,0%.
- **Ampliació:** a la branca d'ampliació el dataset passa a 34.180 xuts de 1.374 partits. Vegeu [D2c](#d2c-s3--ampliació-del-dataset). Les seccions D1, D2a i D2b descriuen encara el dataset petit.

| Competició | Xuts | Partits | % gols |
|---|---:|---:|---:|
| Mundial 2018 | 1.667 | 64 | 9,4% |
| Mundial 2022 | 1.453 | 64 | 11,6% |
| La Liga 2020/21 | 839 | 35 | 13,2% |

**Què cal saber de les dades**
- **La Liga 2020/21 només inclou partits del Barça.** El 65% dels xuts de la Lliga són del Barcelona. Per tant, "Lliga" vol dir de fet "el Barça i els seus rivals", i això explica el percentatge de gols més alt.
- **Penals (64):** acaben en gol el 75% de les vegades, davant del 10% de la resta de xuts. Els traiem del model de joc (vegeu D2a).
- **Variables que no fem servir mai com a entrada:** `statsbomb_xg`, perquè és la predicció de StatsBomb i la fem servir només com a referència; `outcome`, perquè és d'on surt el target; i `end_x`/`end_y`, perquè només es coneixen després del xut. Vegeu `NON_FEATURE_COLUMNS` a `pipeline/features.py`.

**Exploració (`eda.py`, figures a `reports/figures/`)**

| Distància a porteria (tots els xuts, penals inclosos) | Xuts | % gols |
|---|---:|---:|
| 0–6 | 135 | 44% |
| 6–12 | 898 | 21% |
| 12–18 | 957 | 11% |
| 18–25 | 1.016 | 5% |
| 25–35 | 852 | 3% |
| >35 | 101 | 2% |

Totes les figures excepte la del tipus de xut es fan sense penals, perquè distorsionarien la distància i l'angle.

**`gol_per_distancia.png` (taxa de gol segons la distància).** La probabilitat de gol cau molt de pressa amb la distància. Passa del 48% a menys de 5 unitats al 22% entre 5 i 10, i queda per sota del 5% a partir de 20. La caiguda no és lineal: és molt forta els primers metres i després s'aplana. Per això a la logística afegim termes com `log_distance` i `distance_sq`, perquè una recta no pot reproduir aquesta forma.

**`gol_per_angle.png` (taxa de gol segons l'angle de visió de la porteria).** Com més gran és l'angle des d'on es veu la porteria, més gols: del 3% amb menys de 10 graus al 45% amb més de 60. L'angle porta informació que la distància sola no té. Per exemple, un xut a 10 unitats des del costat de la línia de fons té un angle molt petit i entra poc. La majoria de xuts (1.853) es fan amb un angle d'entre 10 i 20 graus, on la taxa és només del 4%.

**`mapa_xuts.png` (mapa de xuts).** El 62% dels xuts es fan dins de l'àrea gran, però hi cau el 87% dels gols. Els gols es concentren davant de la porteria, sobretot a l'àrea petita. Fora de l'àrea hi ha molts xuts i molt pocs gols, i des de les bandes gairebé no se'n marca cap. La figura confirma que la posició és la variable més important del model.

**`gol_per_part_cos.png` (taxa de gol segons la part del cos).** Els xuts amb el peu esquerre entren un 11,3% de les vegades, els de cap un 10,6% i els del peu dret un 8,7%. Els caps, però, es fan molt més a prop (distància mediana de 9,6, davant de 20 amb el peu), així que a igual distància un cap és molt menys efectiu que un xut amb el peu. La diferència entre esquerra i dreta es manté si traiem Messi (11,0% davant de 8,7%). Amb unes 1.100 observacions, però, és una diferència petita i caldria confirmar-la amb més dades. La categoria "Other" (18,8%) té només 32 xuts i no és fiable.

**`gol_per_tipus_xut.png` (taxa de gol segons el tipus de xut).** Els penals entren el 75% de les vegades, set vegades més que els xuts en joc (10,2%). Això justifica que els traguem del model (vegeu D2a): són una població a part que sempre es llança des del mateix punt. Les faltes directes entren només el 6,6%, perquè es xuten de lluny (distància mediana de 28) i amb barrera.

**`gol_per_patro_joc.png` (taxa de gol segons com comença la jugada).** Les jugades que comencen amb un contraatac (16,9%) o amb una pilota del porter (16,7%) acaben en gol més sovint que el joc normal (10,1%). En canvi, les que comencen amb un córner o un servei de banda es queden al 8,7%, tot i que els xuts de córner es fan més a prop (distància mediana d'11,8). Això té sentit: quan es contraataca la defensa està desorganitzada, mentre que a pilota aturada està col·locada i molts xuts són de cap. Les categories amb pocs xuts ("Other", n=9, i "From Kick Off", n=42) no són fiables.

---

## Com executar-ho

```bash
conda env create -f environment.yml && conda activate projecte-xg   # o bé: pip install -r requirements.txt

python main.py                 # 1. descarrega i genera data/processed/shots.csv
python eda.py                  # 2. exploració → reports/figures/
python -m models.train         # 3. setmana 2: comparació amb GroupKFold → reports/w2_*.csv
python run_setmana3.py         # 4. setmana 3: 7 famílies × 3 balancejos, calibratge, test → outputs/
python run_clustering.py       # 5. setmana 3: clustering de jugadors i cercador → outputs/clustering/
python run_clustering.py --player Messi   # cercador de jugadors semblants
python run_robustesa.py        # 6. setmana 3: partició aleatòria vs per partit i bootstrap del test → outputs/robustesa/
```

---

## Registre de decisions

Format de cada decisió: **problema → proposta → evidència → decisió**.

### S1 — Partició i baseline

- **Problema.** Els xuts d'un mateix partit comparteixen equip, rival i marcador, així que no són independents. Amb una partició aleatòria, el model veuria el mateix partit a train i a test.
- **Proposta.** Fer la partició agrupada per `match_id`: `GroupKFold` a la S2 i `GroupShuffleSplit` 60/20/20 a la S3 (`pipeline/modeling/splits.py`). Com a baseline fem servir una logística amb només distància i angle.
- **Evidència.** Baseline (CV 5 folds per partit): log loss 0,289, AUC 0,743.
- **Comprovació: quant ens enganyaria una partició aleatòria?** (`run_robustesa.py`, `outputs/robustesa/particio_resum.csv`, `figures/particio.png`). Hem fet la mateixa validació creuada de 5 folds sense penals amb les dues particions, repetida amb 10 llavors. Hem provat dos models: la logística recomanada i un random forest sense límit de profunditat, que pot memoritzar xuts concrets.

| Model | Partició | Log loss (mitjana ± desv. entre llavors) | AUC |
|---|---|---:|---:|
| Logística C=0,01 | aleatòria | 0,2754 ± 0,0007 | 0,778 ± 0,002 |
| Logística C=0,01 | per partit | 0,2757 ± 0,0009 | 0,776 ± 0,002 |
| Random forest sense límit | aleatòria | 0,3247 ± 0,0068 | 0,739 ± 0,004 |
| Random forest sense límit | per partit | 0,3253 ± 0,0062 | 0,734 ± 0,006 |

  La partició aleatòria surt una mica més optimista en tots dos models, i ho fa en la majoria de llavors (en 7 de 10 per a la log loss de la logística i en 8 de 10 per a l'AUC). La diferència, però, és molt petita: menys de 0,001 de log loss i 0,002-0,004 d'AUC. Hi esperàvem més efecte. L'explicació és que les nostres variables descriuen només el xut (posició, part del cos, situació) i no el partit (equip, rival, marcador). Per tant, el model no té cap manera de "reconèixer" un partit que ja ha vist. Si afegíssim variables de context del partit, la fuita seria molt més gran.
- **Decisió.** Mantenim la partició per partit. No costa res, és l'única correcta perquè els xuts d'un partit no són independents, i ens protegeix si més endavant afegim variables de context.

### D1 (S2) — Quin model supervisat, i com l'avaluem?

- **Problema.** Només l'11% dels xuts són gol. Un model que sempre digui "no gol" encerta el 89% dels casos i no serveix per a res. Per això l'accuracy no és una mètrica vàlida.
- **Proposta.** Avaluar probabilitats i no encerts: log loss, Brier, AUC i calibratge. Comparem la logística completa i el gradient boosting amb el baseline i amb StatsBomb.
- **Evidència** (`reports/w2_metriques.csv`, CV per partit):

| Model | Log loss | Brier | AUC | xG total / gols reals |
|---|---:|---:|---:|---:|
| Baseline (dist+angle) | 0,289 | 0,082 | 0,743 | 388 / 389 |
| Gradient boosting | 0,287 | 0,081 | 0,754 | 378 / 389 |
| **Logística completa** | **0,276** | **0,078** | **0,776** | 388 / 389 |
| StatsBomb (referència) | 0,261 | 0,073 | 0,799 | 386 / 389 |

- **Anàlisi.** Els pitjors errors (`reports/w2_errors.csv`) són gols de molt lluny amb xG < 0,02 (Bruno Fernandes, Carrasco, Coutinho) i ocasions sota pals que no van entrar (Piqué, Griezmann). L'xG de StatsBomb també falla en aquests casos, perquè ell tampoc no sap on eren els defenses ni el porter.
- **Decisió.** Ens quedem amb la logística completa, triada amb mètriques de probabilitat.
- **Per què no avaluem amb llindars.** Un model d'xG no ha de dir "gol" o "no gol": ha de donar una probabilitat. És el que el professor anomena "eliminar la dualitat 1/0". Un xut amb xG 0,3 que no entra no és un error: de cada 10 xuts així, n'haurien d'entrar uns 3. Per això el model es tria i es valida amb log loss, Brier i calibratge, que comparen la probabilitat amb el que va passar sense convertir-la en 1/0.
- **Anàlisi complementària amb llindars** (`confusio.py`, `llindars.py`, `reports/llindars.csv`). Només la fem servir per il·lustrar el desequilibri de classes, no per triar el model. Amb la logística completa:

| Llindar | Precisió | Recall | F1 | Gols predits (gols reals: 389) |
|---:|---:|---:|---:|---:|
| 0,10 | 0,22 | 0,69 | 0,34 | 1.202 |
| 0,18 | 0,34 | 0,46 | 0,39 | 525 |
| 0,30 | 0,44 | 0,26 | 0,33 | 230 |
| 0,50 | 0,57 | 0,10 | 0,17 | 70 |

  Amb el llindar habitual de 0,5, el model només "detecta" el 10% dels gols. No és perquè funcioni malament, sinó perquè gairebé cap xut té més d'un 50% de probabilitat de gol. El llindar que maximitza l'F1 (0,18) depèn de quant pesin els falsos positius respecte als falsos negatius, i aquesta tria no té sentit en un model d'xG. Si s'ha d'escollir un llindar per a un ús concret (per exemple, marcar les ocasions clares en un informe), s'escull després, sobre les probabilitats calibrades, i no canvia el model.

### D2a (S3) — Eliminar soroll, balancejar i ajustar els pesos

Aquest apartat respon a les correccions del professor: "dataset més balancejat / eliminar soroll / 60-20-20 / weights / més models".

- **Problema.**
  1. Els penals es comporten com una població a part (75% de gols) i distorsionen el que el model aprèn de la distància i l'angle.
  2. Hi ha poca proporció de gols.
  3. Volem saber si un altre model supera la logística.
- **Proposta** (`run_setmana3.py`, `models/setmana3/`).
  - Treure els 64 penals.
  - Fer una partició 60/20/20 per partit: 2.323 xuts per entrenar, 795 per validar i 777 per al test.
  - Provar 7 famílies de models (logística, kNN, RF, GB, SVM, arbre i Naive Bayes), cadascuna amb una graella d'hiperparàmetres, i 3 estratègies de balanceig: `undersample`, `class_weight="balanced"` i cap.
  - Calibrar amb Platt sobre la validació i triar el model per la log loss calibrada de validació.
- **Evidència 1: el balanceig distorsiona les probabilitats, i el calibratge ho corregeix** (`outputs/search_validation.csv`, `outputs/figures/strategy_comparison.png`).

| Estratègia | Millor log loss de validació, sense calibrar | Calibrada |
|---|---:|---:|
| Cap | 0,262 | **0,259** |
| `class_weight` | 0,273 | 0,260 |
| `undersample` | 0,578 | 0,262 |

  Un model entrenat amb un 50% de gols prediu probabilitats unes 5 vegades massa altes. Després del calibratge, totes les estratègies queden pràcticament empatades, i **no balancejar és lleugerament millor**. Per a un model d'xG, balancejar no aporta res: el que importa és que les probabilitats estiguin ben calibrades.

- **Evidència 2: test (777 xuts, mai vistos)** (`outputs/test_results.csv`, `outputs/figures/`).

| Model | Balanceig | Log loss | Brier | AUC | ECE |
|---|---|---:|---:|---:|---:|
| Constant (taxa de train) | – | 0,326 | 0,090 | 0,500 | 0,005 |
| Random forest | class_weight | **0,270** | **0,079** | **0,809** | 0,023 |
| Gradient boosting | cap | 0,274 | 0,079 | 0,800 | **0,013** |
| Logística (C=0,01) | cap | 0,277 | 0,080 | 0,792 | 0,034 |
| Arbre de decisió | cap | 0,283 | 0,082 | 0,769 | 0,020 |
| SVM | class_weight | 0,286 | 0,082 | 0,767 | 0,021 |
| kNN | undersample | 0,287 | 0,082 | 0,767 | 0,028 |
| Naive Bayes | undersample | 0,304 | 0,086 | 0,741 | 0,025 |
| StatsBomb (referència) | – | 0,252 | 0,071 | 0,825 | 0,023 |

- **Evidència 3: entrenar amb la Lliga i provar amb els Mundials** (`outputs/ood_results.csv`). La logística generalitza millor: log loss 0,269 i AUC 0,761, davant de 0,273 / 0,746 de l'RF i 0,280 / 0,720 del GB.

- **Anàlisi: per què els models subestimen els gols un 13% al test** (xG mitjà de 0,087 davant d'una taxa de gols de 0,100). No és un problema del model sinó de la partició. El calibratge de Platt s'ajusta sobre la validació, i la validació té només un 8,4% de gols, mentre que el train en té un 10,5% i el test un 10,0%. El calibrador "aprèn" la taxa de gols de 33 partits concrets. Amb tan pocs partits, la taxa canvia molt d'una partició a una altra.
  Possibles millores:
  1. Calibrar amb validació creuada (`CalibratedClassifierCV` amb `GroupKFold`) en lloc d'una sola partició.
  2. Repetir la partició amb diverses llavors i donar la mitjana ± la desviació.
  3. Afegir més temporades per tenir més partits.

- **Decisió.** Recomanem la **logística amb C=0,01 i sense balanceig**. Al test empata amb l'RF i el GB (la diferència de log loss és < 0,007, i amb 777 xuts està dins del soroll). És la que generalitza millor de la Lliga als Mundials, i és interpretable.
- **Comprovació de l'empat amb bootstrap** (`run_robustesa.py`, `outputs/robustesa/bootstrap_test.csv`, `bootstrap_diferencies.csv`, `figures/bootstrap_logloss.png`). Hem fet 2.000 remostrejos dels 33 partits del test. Remostregem partits i no xuts, perquè els xuts d'un mateix partit no són independents. Per a cada model calculem l'interval de confiança del 95% (IC 95%) i la diferència aparellada de log loss respecte a la logística, és a dir, amb els mateixos partits a cada remostreig.

| Model | Log loss al test (IC 95%) | Diferència amb la logística (IC 95%) | % de remostrejos en què supera la logística |
|---|---:|---:|---:|
| StatsBomb (referència) | 0,252 (0,203-0,309) | −0,025 (−0,044 a −0,008) | 100% |
| Random forest | 0,270 (0,223-0,326) | −0,007 (−0,019 a +0,006) | 84% |
| Gradient boosting | 0,274 (0,225-0,331) | −0,003 (−0,016 a +0,008) | 70% |
| **Logística C=0,01** | **0,277 (0,224-0,337)** | – | – |
| Arbre de decisió | 0,283 (0,236-0,338) | +0,006 (−0,012 a +0,025) | 23% |
| SVM | 0,286 (0,237-0,346) | +0,010 (−0,001 a +0,020) | 3% |
| kNN | 0,287 (0,236-0,346) | +0,010 (+0,001 a +0,019) | 1% |
| Naive Bayes | 0,304 (0,252-0,359) | +0,027 (+0,010 a +0,043) | 0% |
| Constant | 0,326 (0,278-0,380) | +0,049 (+0,026 a +0,069) | 0% |

  Els intervals de cada model són amples (uns ±0,05), perquè 33 partits són pocs. Per això comparem les diferències aparellades, que són molt més precises. L'RF i el GB tenen una log loss lleugerament més baixa, però l'interval de la diferència inclou el 0: **no podem dir que siguin millors que la logística**. En canvi, kNN i Naive Bayes sí que són pitjors amb seguretat, i StatsBomb és millor amb seguretat (té informació que nosaltres no tenim, com la posició dels defenses). Això confirma la decisió: amb el mateix rendiment estadístic, triem el model més simple, interpretable i robust fora de distribució.

### D2c (S3) — Ampliació del dataset

- **Problema.** Amb 163 partits, la validació i el test tenien només 33 partits cadascun. El calibratge de Platt aprenia la taxa de gols d'aquests 33 partits (els models subestimaven els gols un 13% al test), els intervals del bootstrap eren de ±0,05 i no podíem distingir la logística de l'RF i el GB. A més, el 65% dels xuts de la Lliga eren del Barça.
- **Proposta** (`pipeline/config.py`). Afegir totes les temporades modernes de La Liga de l'open data (2004/05 a 2020/21) i la Premier League 2015/16. La Liga 2015/16 i la Premier 2015/16 són temporades **completes** (380 partits cadascuna, tots els equips). Els Mundials es mantenen com a test fora de distribució. Les descàrregues es fan en paral·lel (`DOWNLOAD_WORKERS`). Es tornen a executar `run_setmana3.py` i `run_robustesa.py` sense cap altre canvi.
- **Dades.** 34.180 xuts de 1.374 partits (abans 3.959 de 163). Gols: 11,6%. Penals: 388. Els xuts del Barça passen del 65% de la Lliga al 24% del total. Partició 60/20/20 per partit: 20.130 / 6.795 / 6.867 xuts.
- **Evidència 1: test** (`outputs/test_results.csv`). Els valors absoluts no són del tot comparables, perquè el test és un altre conjunt de partits amb una altra barreja de competicions.

| Model | Log loss abans → ara | AUC abans → ara | ECE abans → ara |
|---|---:|---:|---:|
| Logística | 0,277 → **0,272** | 0,792 → 0,797 | 0,034 → **0,006** |
| Gradient boosting | 0,274 → 0,274 | 0,800 → 0,795 | 0,013 → 0,004 |
| Random forest | 0,270 → 0,277 | 0,809 → 0,793 | 0,023 → 0,014 |
| SVM | 0,286 → 0,280 | 0,767 → 0,782 | 0,021 → 0,007 |
| kNN | 0,287 → 0,286 | 0,767 → 0,768 | 0,028 → 0,006 |
| Arbre de decisió | 0,283 → 0,282 | 0,769 → 0,776 | 0,020 → 0,005 |
| Naive Bayes | 0,304 → 0,306 | 0,741 → 0,735 | 0,025 → 0,030 |
| StatsBomb (referència) | 0,252 → 0,265 | 0,825 → 0,806 | 0,023 → 0,009 |

  **La subestimació desapareix.** L'xG mitjà de la logística al test és 0,103 davant d'una taxa de gols de 0,104 (abans 0,087 davant de 0,100). Amb 6.795 xuts de validació, el calibratge de Platt ja no depèn de la taxa de gols d'uns pocs partits.

- **Evidència 2: bootstrap per partits** (`outputs/robustesa/bootstrap_*.csv`, 2.000 remostrejos dels partits del test).

| Model | Diferència de log loss amb la logística, abans (IC 95%) | Ara (IC 95%) | % de remostrejos en què supera la logística, abans → ara |
|---|---:|---:|---:|
| StatsBomb | −0,025 (−0,044 a −0,008) | −0,008 (−0,013 a −0,003) | 100% → 100% |
| Random forest | −0,007 (−0,019 a +0,006) | **+0,004 (+0,001 a +0,007)** | 84% → **0%** |
| Gradient boosting | −0,003 (−0,016 a +0,008) | +0,002 (−0,001 a +0,004) | 70% → 7% |
| SVM | +0,010 (−0,001 a +0,020) | +0,008 (+0,005 a +0,011) | 3% → 0% |
| kNN | +0,010 (+0,001 a +0,019) | +0,013 (+0,010 a +0,017) | 1% → 0% |
| Arbre de decisió | +0,006 (−0,012 a +0,025) | +0,010 (+0,006 a +0,014) | 23% → 0% |
| Naive Bayes | +0,027 (+0,010 a +0,043) | +0,034 (+0,028 a +0,040) | 0% → 0% |

  L'interval de la log loss de la logística passa de 0,224-0,337 a 0,257-0,289: uns 5 cops més estret. Ara **la logística és millor que l'RF amb seguretat**, i empata amb el GB (l'interval inclou el 0 i el GB només la supera en un 7% dels remostrejos). La distància amb StatsBomb s'escurça de 0,025 a 0,008.

- **Evidència 3: Lliga → Mundials** (`outputs/ood_results.csv`). La part de lliga (La Liga i Premier) té ara 1.246 partits (abans 35); se'n fa servir el 60% per entrenar i el 20% per calibrar.

| Model | Log loss abans → ara | AUC abans → ara |
|---|---:|---:|
| Logística | 0,269 → 0,258 | 0,761 → 0,791 |
| Gradient boosting | 0,280 → 0,258 | 0,720 → 0,793 |
| Random forest | 0,273 → 0,261 | 0,746 → 0,787 |

  Tots els models milloren molt fora de distribució. El GB atrapa la logística (abans era el pitjor dels tres) perquè ara té prou dades per aprendre interaccions sense sobreajustar.

- **Evidència 4: partició aleatòria vs per partit** (`outputs/robustesa/particio_resum.csv`). Logística: 0,2834 ± 0,0001 en tots dos casos (AUC 0,7915 vs 0,7914). Random forest sense límit: 0,3316 vs 0,3303. Amb 1.374 partits la diferència desapareix del tot, cosa que confirma que les nostres variables no permeten "reconèixer" un partit.
- **Hiperparàmetre C.** Amb més dades, la validació tria la logística amb C=10 en lloc de C=0,01, perquè cal menys regularització. La diferència és molt petita: log loss calibrada de validació 0,2740 (C=10) davant de 0,2743 (C=0,01). La conclusió no canvia, només el valor de C.
- **Decisió.** Mantenim la **logística sense balanceig** com a model recomanat, i ara amb més arguments: és la millor per validació, és millor que l'RF amb seguretat, empata amb el GB, està ben calibrada (ECE 0,006) i generalitza als Mundials. Amb aquestes dades el valor de C gairebé no importa.
- **Pendent.** El clustering (`run_clustering.py`) no s'ha tornat a executar amb el dataset ampliat. Amb molts més jugadors amb ≥10 xuts, probablement sostindria més de dos estils.

### D2b (S3) — Part no supervisada: clustering de jugadors i cercador de jugadors semblants

- **Problema.** L'xG valora xuts, però un analista vol entendre jugadors: quins tipus de rematador hi ha, i quin jugador s'assembla a un altre, per exemple per buscar un substitut.
- **Proposta** (`models/setmana3/clustering.py`, `run_clustering.py`).
  - **Perfil d'estil de cada jugador** amb ≥10 xuts sense penals (78 jugadors). Inclou 10 variables: distància mitjana, angle mitjà, % de xuts fora de l'àrea, % de cap, % amb l'esquerra (sobre els xuts amb el peu), % de primer toc, % sota pressió, % d'un contra un, % de jugades que comencen a pilota aturada, i xG mitjà per xut.
  - **L'xG per xut surt del nostre model** (logística C=0,01), calculat out-of-fold per partit. Així cap xut rep una predicció d'un model que l'ha vist entrenant. **No** fem servir l'xG de StatsBomb.
  - **Els gols menys l'xG no entren al clustering.** Amb 10 o 20 xuts és pur soroll, i només el fem servir per descriure els clústers.
  - **Clustering:** KMeans sobre les variables estandarditzades, comparat amb el clustering jeràrquic (Ward).
  - **Cercador:** els veïns més propers en el mateix espai estandarditzat.
- **Evidència 1: quants clústers?** (`outputs/clustering/seleccio_k.csv`, `figures/seleccio_k.png`)

| k | Silueta KMeans | Silueta Ward | Estabilitat (ARI entre llavors) |
|---|---:|---:|---:|
| **2** | **0,34** | 0,34 | **0,89** |
| 3 | 0,29 | 0,32 | 0,57 |
| 4 | 0,20 | 0,19 | 0,55 |
| 5–8 | ≤0,20 | ≤0,19 | 0,42–0,54 |

  Amb k=2, els dos mètodes coincideixen i els grups surten gairebé idèntics canviant la llavor. A partir de k=3 la silueta baixa i els grups canvien d'una execució a una altra. És a dir, **amb 78 jugadors les dades només sostenen dos estils clars**.

- **Evidència 2: com són els clústers** (`outputs/clustering/resum_clusters.csv`, `figures/perfil_clusters.png`, `figures/clusters_pca.png`)

| Clúster | Jugadors | Distància | % fora de l'àrea | % de cap | xG/xut | Gols − xG (mitjana) | Exemples |
|---|---:|---:|---:|---:|---:|---:|---|
| 0: "xutadors de segona línia" | 54 | 20,9 | 47% | 5% | 0,09 | +0,5 | Messi, Griezmann, Dembélé, Coutinho, Perišić |
| 1: "rematadors d'àrea" | 24 | 12,7 | 10% | 40% | 0,15 | −0,6 | Giroud, Braithwaite, Mitrović, Lewandowski, Lukaku |

  La primera component del PCA (45% de la variància) separa exactament aquests dos grups.

- **Evidència 3: el cercador troba estils reals?** Sense etiquetes, el validem amb una **prova de meitats**.
  - Repartim els partits de cada jugador en dues meitats disjuntes i fem un perfil amb cada meitat.
  - Per a cada perfil de la meitat A, mirem en quina posició apareix el mateix jugador entre els 68 perfils de la meitat B.
  - Fem 20 repeticions (`outputs/clustering/avaluacio_cercador.csv`).

| Variables | Top-1 | Top-5 | Rang mitjà (de 68) |
|---|---:|---:|---:|
| Atzar (referència) | 1,5% | 7,4% | 34,5 |
| Només geometria (dist, angle, % fora de l'àrea) | 4,5% | 23,9% | 18,9 |
| Estil complet sense xG | 12,1% | 31,6% | 18,2 |
| **Estil complet + xG per xut** | **12,8%** | **31,6%** | **18,2** |

  Un jugador es troba a si mateix entre els 5 primers **4 vegades més sovint que a l'atzar**. Les variables d'estil (cap, peu, pressió...) hi aporten molt per sobre de la geometria. L'xG per xut gairebé no hi suma res, perquè ja depèn de la distància i l'angle.

- **Exemples qualitatius** (`outputs/clustering/exemples_cercador.csv`):
  - **Modrić →** Rakitić, De Bruyne, Kroos, Cristiano Ronaldo, Bruno Fernandes. Són migcampistes que xuten de fora de l'àrea, i té sentit.
  - **Mbappé →** Neymar, Carrasco, Cavani, Coutinho, Sarr. Són atacants de banda i davanters mòbils.
  - **Messi →** Trincão, Asensio, Cheryshev, Perišić, Dembélé. Són esquerrans o extrems que xuten des de la frontal.
  - **Griezmann →** Dest, Jordi Alba, Pedri. **Aquí falla:** com que gairebé totes les dades de la Lliga són del Barça, els companys d'equip comparteixen context i surten com a "semblants".
- **Limitacions.**
  1. Pocs jugadors amb prou xuts (78). Afegir més temporades n'augmentaria el nombre i permetria més clústers.
  2. No tenim minuts jugats, i per això el perfil descriu l'estil i no el volum.
  3. El biaix cap al Barça.
- **Decisió.** Fem servir **k=2** per descriure els estils, perquè és l'únic k estable. El cercador fa servir les **10 variables d'estil**.

### D3 (S4) — Test fora de distribució i producte final

[Pendent per a la setmana 4. L'experiment Lliga → Mundial de D2a serveix de punt de partida.]

---

## Estructura

```
pipeline/          descàrrega, extracció, variables i validació del dataset (S1)
  modeling/        partició 60/20/20, matriu de variables i gràfics (S3)
models/train.py    comparació de models de la S2
models/setmana3/   cerca de models i calibratge (experiments_model.py); clustering i cercador (clustering.py)
eda.py             exploració
confusio.py, llindars.py   anàlisi per llindars (complementària)
reports/           resultats de la S1 i la S2
outputs/           resultats de la S3 (robustesa/: partició i bootstrap)
```

[Pendent: `models/train_iker.py`, `models/run_iker.py` i `proves.py` dupliquen part de `models/train.py`. Cal unificar-los o treure'ls abans de l'entrega.]
