# Expérience #012 — Benchmark Externe Standard LLM Continual Learning sur Apple Silicon M5 Pro (`Qwen2.5-7B-Instruct-4bit`)

- **Date :** 2 janvier 2027
- **Matériel :** Apple MacBook Pro M5 Pro (`24 Go` RAM unifiée, plafond strict `≤ 16,0 Go` via `MLXMemoryGuard`)
- **Modèle :** `mlx-community/Qwen2.5-7B-Instruct-4bit` (`32` adaptateurs LoRA-FA `qvod`, rang `16`, `α = 32`, `2,75 Mo` FP16/compétence)
- **Datasets externes (Hugging Face) :** `fancyzhx/dbpedia_14` (14 classes), `fancyzhx/yelp_polarity` (2 classes), `community-datasets/yahoo_answers_topics` (10 classes), `fancyzhx/ag_news` (4 classes) + Canary OOD jamais vu `google/boolq` (`N_train = 48`, `N_probe = 4`, `N_test = 100`/tâche = `400` requêtes/ordre, `N_canary = 80`)
- **Script :** [`benchmarks/run_exp012_external_standard_cl_mlx.py`](../benchmarks/run_exp012_external_standard_cl_mlx.py)
- **Données brutes JSON & logs complets :**
  - `v2` initial (diagnostique, `lr=1,5e-3`, NLL seul) : [`results_exp012_v2_order1_qwen2_5_7b_instruct_4bit.json`](../benchmarks/results_exp012_v2_order1_qwen2_5_7b_instruct_4bit.json)
  - `v3` Order 1 (`Stiefel`, `seed=42`) : [`results_exp012_v3_order1_qwen2_5_7b_instruct_4bit.json`](../benchmarks/results_exp012_v3_order1_qwen2_5_7b_instruct_4bit.json)
  - `v3` Order 2 (`Stiefel`, `seed=102`) : [`results_exp012_v3_order2_qwen2_5_7b_instruct_4bit.json`](../benchmarks/results_exp012_v3_order2_qwen2_5_7b_instruct_4bit.json)
  - `v3` Order 3 (`Stiefel`, `seed=203`) : [`results_exp012_v3_order3_qwen2_5_7b_instruct_4bit.json`](../benchmarks/results_exp012_v3_order3_qwen2_5_7b_instruct_4bit.json)
  - `v3` Order 1 (`Kaiming`, `seed=42`, ablation `H4`) : [`results_exp012_v3_order1_kaiming_qwen2_5_7b_instruct_4bit.json`](../benchmarks/results_exp012_v3_order1_kaiming_qwen2_5_7b_instruct_4bit.json)
  - Journaux console intégraux : [`benchmarks/logs/2027-01-02/MANIFEST.txt`](../benchmarks/logs/2027-01-02/MANIFEST.txt)

---

## 1. Trajectoire Scientifique : Échec Diagnostique `v2` → Découvertes → Validation `v3`

### 1.1 Premier run `v2` (`Order 1`, `lr = 1,5e-3`, 6 époques, routage NLL-seul)
Le premier run externe pré-enregistré (`v2`) a **échoué sur `H1`** (`AA = 67,0 %`, `BWT = -8,3 pts`, `Routing = 25,0 %`, contre `SeqLoRA 82,2 %`), tout en protégeant `BoolQ` (`80,0 %`, `Δ = 0,0000`). Le diagnostic forensique a isolé **trois causes mécanistes précises** :

1. **Explosion AdamW Step-1 en *cold-start* sur `qvod` (`lr = 1,5e-3`) :** sur `yelp_polarity` (où le modèle *Zero-Shot* vaut déjà `95,0 %`, `NLL = 0,233`), le pas initial `±1,5e-3` simultané sur 32 matrices `B` a fait exploser la perte d'entraînement **`0,5477 → 2,9716 → 11,6530`**, faisant chuter le test de `95 %` à **`59,0 %`**. Balayage de contrôle :
   - `lr = 1,5e-3` → `59,0 %` (`NLL = 0,6764`)
   - `lr = 5,0e-4` → `96,0 %` (`NLL = 0,1291`)
   - `lr = 3,0e-4` → `95,0 %` (`NLL = 0,1598`, descente monotone)
   - `lr = 1,5e-4` → **`98,0 %`** (`NLL = 0,1241`)
2. **Perte de rapport signal/bruit du routage NLL-seul sur tâches déjà fortes en *Zero-Shot* :** lorsque les 4 sondes de `dbpedia_14` ont `zero_loss = 0,0003`, la NLL de complétion n'offre plus aucune dynamique pour distinguer `dbpedia_14` de l'Ancre Zéro ; sur `yahoo_answers_topics`, le bruit sur 4 sondes met `yahoo` (`4,855`) et `ag_news` (`4,806`) à quasi-égalité (`0,049` nat).
3. **Biais de levier *in-sample* en haute dimension ($d = 3584, N = 48$) :** résolu analytiquement par calibration **Leave-One-Out (LOO)** exacte des prototypes d'états cachés gelés $h_0(x)$ ([`BAYESIAN_SKILL_BANK_THEORY.md`](../notes/BAYESIAN_SKILL_BANK_THEORY.md)).

---

## 2. Résultats Complets `Exp #012 v3` (3 Ordres + Ablation `Kaiming` `H4`, `lr = 3e-4`, 8 époques)

Toutes les évaluations finales de `LoRASkillBank` sont réalisées en **rappel aveugle pur *Step-0*** (**0 identifiant de tâche**, **0 pas de gradient** sur les 4 sondes), avec comparaison directe **côte à côte** sur les mêmes 4 compétences entre le routage `NLL-Only` et le **routage bayésien factorisé** (`vMF + NLL + LOO`).

| Run (Ordre / Base / Seed) | `Zero-Shot` AA | `SeqLoRA` AA / **BWT** | **`LoRASkillBank` AA / BWT** | **Routage aveugle** *(vs NLL-Only)* | Canary `BoolQ` Acc (`Z / S / B`) | Canary `BoolQ` NLL (`Z / S / B`) | Pic RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Order 1** (`Stiefel`, `42`) | `76,00 %` | `84,75 %` / `+0,00` | **`84,25 %`** / **`+0,00`** | **`100,0 % (4/4)`** *(vs `50,0 %`)* | `80,0 / 80,0 / 80,0 %` | `1,390 / 0,666 / 1,390` | `5,47 Go` |
| **Order 2** (`Stiefel`, `102`) | `77,75 %` | `83,00 %` / `-2,67` | **`84,75 %`** / **`+0,00`** | **`100,0 % (4/4)`** *(vs `50,0 %`)* | `76,2 / 76,2 / 76,2 %` | `1,939 / 1,128 / 1,939` | `5,56 Go` |
| **Order 3** (`Stiefel`, `203`) | `80,50 %` | `85,00 %` / `+3,33` | `82,75 %` / `-2,33` | `75,0 % (3/4)` *(vs `0,0 %`)* | `81,2 / 85,0 / 81,2 %` | `1,410 / 0,872 / 1,410` | `5,50 Go` |
| **Moyenne 3 Ordres (`Stiefel`)** | **`78,08 %`** | **`84,25 %` / `+0,22`** | **`83,92 %` / `-0,78`** | **`91,7 % (11/12)`** *(vs `33,3 %`)* | **`79,2 / 80,4 / 79,2 %`** | **`1,580 / 0,889 / 1,580`** | **`5,51 Go`** |
| **Order 1 (`Kaiming`, `42` — `H4`)** | `76,00 %` | `85,75 %` / `+0,00` | `84,50 %` / `+0,00` | **`100,0 % (4/4)`** *(vs `75,0 %`)* | `80,0 / 78,8 / 80,0 %` | `1,390 / 0,715 / 1,390` | `5,47 Go` |

### Détail par tâche (`v3` Stiefel, 100 requêtes de test par tâche = 1 200 requêtes)

| Tâche | Order 1 (`ZS / Seq / SB`) | Order 2 (`ZS / Seq / SB`) | Order 3 (`ZS / Seq / SB`) |
| :--- | :---: | :---: | :---: |
| `dbpedia_14` (14 cl.) | `90,0 / 91,0 / 93,0 %` | `94,0 / 95,0 / 95,0 %` | `96,0 / 98,0 / 98,0 %` |
| `yelp_polarity` (2 cl.) | `95,0 / 96,0 / 95,0 %` | `92,0 / 92,0 / 93,0 %` | `99,0 / 94,0 / 96,0 %` |
| `yahoo_answers_topics` (10 cl.) | `44,0 / 67,0 / 65,0 %` | `45,0 / 66,0 / 64,0 %` | `50,0 / 65,0 / 60,0 %` |
| `ag_news` (4 cl.) | `75,0 / 85,0 / 84,0 %` | `80,0 / 79,0 / 87,0 %` | `77,0 / 83,0 / 77,0 %`* |

*\*En Order 3 sur `ag_news`, le routeur bayésien a bien identifié le bon skill (`id=1`, `z = +2,361`, `cos = 0,9452`), mais a replié vers l'Ancre Zéro (`77 %` vs `87 %`) car les 4 sondes avaient `zero_loss = 0,0050` et la perte du skill dépassait légèrement la tolérance conservatrice `+0,05`.*

---

## 3. Quatre Enseignements Majeurs (et Limites Honnêtes)

1. **Gain décisif du Routage Bayésien Factorisé vs NLL-Only (`91,7 %` vs `33,3 %`):**
   - Sur les 12 évaluations aveugles des 3 ordres (`Stiefel`), **`NLL-Only` plafonne à `4/12 = 33,3 %`** (et tombe à **`0/4 = 0,0 %`** en Order 3 lorsque toutes les sondes ont une faible perte de base).
   - Le **routage bayésien factorisé** atteint **`11/12 = 91,7 %`** (`15/16 = 93,8 %` en incluant `Kaiming`) — et **`12/12 = 100 %` d'identification du bon `best_skill_id`** — tout en rejetant **`4/4 = 100 %` des Canaries `BoolQ`** en **`360–401 ms`** (`z = -11,3σ` à `-13,7σ`).
2. **Preuve empirique directe du piège *Format vs Sémantique* (`Order 2 BoolQ`) :**
   - En Order 2, `BoolQ` présentait `zero_loss = 1,5476`. **`NLL-Only` s'est fait piéger et a adopté une compétence de classification hors-domaine (`nll_only_adopted = True`)**, alors que la **porte OOD vMF** l'a bloqué en **`360 ms` (`z = -12,62σ`, `Δ = 0,0000`)**.
3. **Orthogonalité naturelle émergente & nuance honnête sur `SeqLoRA` en régime disjoint :**
   - Sur 4 tâches NLP **disjointes et non conflictuelles** à faible `lr` (`3e-4`, `N = 48`), les 4 cartouches Stiefel entraînées indépendamment sont déjà quasi-orthogonales (`|cos(B_i, B_j)| ∈ [0,032 ; 0,065]`). En conséquence, `SeqLoRA` oublie peu sur ce régime doux (`BWT = +0,22 pt` en moyenne, `-2,67 pts` en Order 2 où `ag_news` perd `-8 pts`) et ne dégrade pas l'exactitude de `BoolQ` (qui reste une tâche binaire proche du format de classification, bien que `SeqLoRA` décale fortement sa NLL de `-0,54` à `-0,81` nat et induise des répétitions de tokens `"Yes. Yes. ..."`).
   - Cette observation motive directement **[`Exp #015`](./015-conflicting-schema-cl-m5-pro.md)**, qui démontre que dès que les schémas entrent en conflit, `SeqLoRA` s'effondre (`BWT = -44,4 pts` et explosion OOD jusqu'à `×7,4` sur les maths), tandis que `LoRASkillBank` conserve `BWT = 0,0` et `Δ = 0,0000`.
4. **Falsification partielle de `H4` à l'échelle 7B (`Stiefel` vs `Kaiming`) :**
   - Sur `Order 1` (`seed=42`), `Stiefel` (`84,25 %`, `|cos| = 0,0457`, rang effectif moyen `12,72`) et `Kaiming` (`84,50 %`, `|cos| = 0,0423`, rang `12,78`) sont **statistiquement indiscernables** (écart d'un seul exemple sur 400). Explication mathématique (Marchenko–Pastur) : à $d_{\text{in}} \in [3584, 18944]$ et $r = 16$, une matrice gaussienne aléatoire est déjà quasi-orthonormée ($\kappa(A_{\text{Kaiming}}) \approx 1{,}06\text{–}1{,}14$). L'avantage mesuré de Stiefel (`+2,7 pts`, `Exp #013A`) vaut donc en régime compact ($r/d$ élevé), tandis qu'à 7B c'est surtout **le gel partagé de $A$ (`LoRA-FA`)** qui assure la linéarité et le gain mémoire `0,5×`.

### Note d'intégrité méthodologique
- Le libellé console du run `Kaiming` affichait encore « Stiefel LoRA-FA adapters » (texte codé en dur, corrigé depuis dans `run_exp012_external_standard_cl_mlx.py`) ; le code et le JSON confirment bien `basis = "kaiming"` et `stiefel_orthonormal_a = false`.
- Un premier run `v3 Order 1` (pré-calibration LOO, `Routing = 75 %`, `AA = 83,5 %`) a été remplacé dans le fichier JSON par le run `v3 Order 1` avec LOO (`Routing = 100 %`, `AA = 84,25 %`) ; sa trace complète reste archivée dans `benchmarks/logs/2027-01-02/`.
