# Expérience #010 (Lazarus v4) — Attention Relationnelle par Emplacement (*Slot-to-Slot*) & Calibration v3.2

- **Date :** 2026-12-29
- **Questions liées :** [`Q16`, `Q17` & `Q18`](../notes/RESEARCH_QUESTIONS.md), [Expérience #009](./009-lazarus-v3-novel-continual-mechanisms.md)
- **Statut :** `Succès en efficience paramétrique (-24,8 % params), gain profondeur K=4 > K=1 (+4,73 pts AUC) & calibration v3.2 validée ; limite algorithmique 2-Hop OOD documentée`

---

## 1. Hypothèses testées

Cette expérience cible les **3 points laissés ouverts** à l'issue de l'[Expérience #009](./009-lazarus-v3-novel-continual-mechanisms.md) :

1. **H1 — Attention relationnelle par emplacement sur règles profondes 2-sauts OOD (`Q18`) :**  
   En Exp #009C, les architectures MLP récurrentes plates (`65–67K` params) plafonnaient autour de `42 %` sur les familles 2-sauts à routage indirect de pointeurs. **Lazarus v4** ([`src/lazarus_cl/lazarus_v4_relational.py`](../src/lazarus_cl/lazarus_v4_relational.py), `RelationalSlotReasoningEngine`) conserve **5 registres explicites** (`4` emplacements + `1` registre de travail `[CLS]`) et place des **poids rapides *In-Place* directement dans les projections `Q` et `V`** de l'attention multi-têtes (en plus de `fc_down` et de la tête de décision), pour un budget total de **`49 145` paramètres (`0,188 Mo` FP32)** — soit **`-24,8 %` de paramètres** par rapport à Lazarus v3 (`65 385`).  
   On teste si (a) `v4` dépasse `v3` en 2-Hop OOD et 1-Hop OOD malgré sa taille réduite, et si (b) la profondeur récurrente **`K=4` bat nettement `K=1`** une fois les registres relationnels présents.
2. **H2 — Calibration du seuil d'ancre vierge (`min_zero_anchor_gain = 0,08` vs `0,35`) :**  
   En Exp #009B, le seuil bas `0,08` laissait passer de rares faux rappels au Tour 1 sur règle étrangère orthogonale `alien_D` (`-2,08 pts` T1). Relever le seuil à `0,35` doit éliminer la perte Tour 1 sur `alien_D` sans réduire le rappel sur `return_A` ni le transfert sur `hybrid_A'`.
3. **H3 — Calibration en ligne de la sonde mécaniste en mode actif unifié (`calibrate_probe_online = False` vs `True`) :**  
   En Exp #009D, l'échantillonnage épistémique actif déplaçait la distribution du buffer vers la frontière de décision (`ECE = 0,203`). Activer la calibration en ligne découplée doit réduire l'`ECE` tout en améliorant l'AUC globale.

Parallèlement, le module [`src/lazarus_cl/lora_skill_bank.py`](../src/lazarus_cl/lora_skill_bank.py) porte l'Invention #2 (`FastWeightSkillBank`, mélange de Boltzmann, ancre vierge `0,35`, protection post-rappel et persistance FP16 `.npz`) en version agnostique branchée dans [`src/lazarus_cl/mlx_backend.py`](../src/lazarus_cl/mlx_backend.py) pour le déploiement sur **MacBook Pro M5 Pro (`Qwen2.5-7B-4bit` / `Qwen3-8B-4bit`, ≤ 16 Go RAM)**.

---

## 2. Protocole & Environnement

- **Machine :** VM Linux x86_64 (`Python 3.12.16`, `PyTorch 2.16.0+cpu`, `OMP_NUM_THREADS=1`).
- **Méta-entraînement :** FOMAML (1er ordre, 110 pas externes × 4 tâches × 4 pas internes — mieux conditionné pour $K=4$ d'après Exp #008B et ~3× plus rapide que le 2e ordre sur l'attention multi-têtes).
- **Empreinte mesurée :**
  - `Lazarus v3 (MLP)` : `65 385` paramètres (`0,249 Mo` FP32), `33,27 Ko`/skill.
  - **`Lazarus v4 (Relational Slot Attention)`** : **`49 145` paramètres (`0,188 Mo` FP32, `-24,8 %`)**, dont `9 556` poids rapides (`Q`, `V`, `fc_down`, `action_head`) = **`37,33 Ko`/skill** FP32 (`~18,7 Ko` FP16).
- **Commandes reproduites :**
  ```bash
  OMP_NUM_THREADS=1 .venv/bin/python -u benchmarks/run_exp010_lazarus_v4_relational.py
  OMP_NUM_THREADS=1 .venv/bin/pytest -v
  ```
- **Données brutes :** [`benchmarks/results_exp010_lazarus_v4_relational.json`](../benchmarks/results_exp010_lazarus_v4_relational.json) (`418,4 s` total sur 1 thread CPU).

---

## 3. Résultats Mesurés

### 3.1 Exp 10A — Règles Profondes 2-Sauts OOD (`DeepTwoHopRuleArena`, 12 règles inédites, 18 tours)

| Modèle | Paramètres (`FP32`) | Exactitude Finale OOD | **AUC d'apprentissage** | Étapes moy. $\bar{K}$ | Latence / tour (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v3_MLP_K4_spectral` *(Exp #009)* | `65 385` (`0,249 Mo`) | `44,10 %` | `38,52 %` | `4,00` | `39,5 ms` |
| `v4_RelationalSlot_K1` *(ablation 1 saut)* | `48 995` (`0,187 Mo`) | `42,19 %` | `35,47 %` | `1,00` | `32,4 ms` |
| **`v4_RelationalSlot_K4_spectral`** | **`49 145` (`0,188 Mo`)** | **`44,27 %`** | **`40,20 %`** *(**+4,73 pts** vs K=1 / **+1,68 pts** vs v3)* | `4,00` | `105,1 ms` |
| `v4_RelationalSlot_AdaptiveHalting` | **`49 145` (`0,188 Mo`)** | `43,23 %` | **`40,16 %`** *(**+1,64 pts** vs v3)* | **`3,160`** *(**-21,0 %**)* | `102,4 ms` |

*(En 2e ordre exact sur 160 pas avant bascule FOMAML, l'écart `K=1 → K=4` de `v4` sur 24 tours était encore plus marqué : `38,72 % → 45,49 %`, soit `+6,77 pts`.)*

### 3.2 Exp 10B — Vérification Croisée 1-Hop OOD (`12` règles inédites, 16 tours)

| Modèle | Paramètres (`FP32`) | **Exactitude Finale OOD** | **AUC d'apprentissage** | Étapes moy. $\bar{K}$ | Portes $\gamma_k$ apprises |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v3_MLP_K4_spectral` | `65 385` (`0,249 Mo`) | `60,76 %` | `53,09 %` | `4,00` | — |
| `v4_RelationalSlot_K4_spectral` | **`49 145` (`0,188 Mo`)** | `61,81 %` *(+1,05 pt)* | **`53,71 %`** *(+0,62 pt)* | `4,00` | `[0,450, 0,592, 0,707, 0,799]` |
| **`v4_RelationalSlot_AdaptiveHalting`** | **`49 145` (`0,188 Mo`)** | **`62,50 %`** *(**+1,74 pt** vs v3)* | `53,60 %` | **`2,804`** *(**-29,9 %**)* | *(même modèle ; 2-Hop : `[0,447..0,783]`)* |

### 3.3 Exp 10C.1 — Calibration du Seuil d'Ancre Vierge (`min_zero_anchor_gain = 0,08` vs `0,35`)

Ablation contrôlée sur le modèle v3 d'Exp #009B (`4` triplets OOD, baseline `Flush-Only` strictement partagée) :

| Scénario Phase 4 | Seuil `0,08` ($\Delta$ Tour 1 / $\Delta$ AUC) | **Seuil `0,35` ($\Delta$ Tour 1 / $\Delta$ AUC)** | Verdict |
| :--- | :---: | :---: | :--- |
| **Retour `A`** | `-0,52 pt` / `+13,49 pts` (`52,86 %` AUC) | **`0,00 pt` / `+13,65 pts` (`53,02 %` AUC)** | Légèrement meilleur |
| **Hybride muté `A'`** | `+17,19 pts` / `+18,39 pts` (`60,99 %` AUC) | **`+16,15 pts` / `+18,49 pts` (`61,09 %` AUC)** | Meilleure AUC |
| **Étranger orthogonal `D`** | `-1,56 pt` / `+0,05 pt` (`escape 50 %`) | **`0,00 pt` / `+1,15 pt` (`escape 50 %`)** | **Perte Tour 1 totalement éliminée** |

### 3.4 Exp 10C.2 — Calibration en Ligne de la Sonde Mécaniste en Arène Unifiée Active (`A → B → A → A'`)

| Mode (arène unifiée 4 phases, sélection épistémique active) | **AUC Global** | **Phase 3 Retour (AUC)** | **ECE OOD** *(plus bas = mieux)* | AUROC OOD | Profondeur moy. $\bar{K}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `calibrate_probe_online = False` | `50,40 %` | `46,17 %` | `0,2936` | `0,6305` | `2,541` |
| **`calibrate_probe_online = True`** | **`50,96 %`** *(+0,56 pt)* | **`50,07 %`** *(**+3,90 pts**)* | **`0,1802`** *(**-38,6 %**)* | `0,5932` | `2,544` |

---

## 4. Analyse Scientifique & Limites Honnêtes

1. **Confirmation architecturale (`v4` vs `v3`) :** `RelationalSlotReasoningEngine` (`49,1K` params, `0,188 Mo`) surpasse `v3 MLP` (`65,4K` params, `0,249 Mo`) à la fois sur **Deep 2-Hop OOD** (`+1,68 pt` d'AUC) et sur **1-Hop OOD** (`+1,74 pt` final en arrêt adaptatif), tout en utilisant **24,8 % de paramètres en moins** et **`-21 %` à `-30 %` d'étapes récursives**. De plus, au sein d'un cœur relationnel, **`K=4` bat clairement `K=1`** (`+4,73 pts` d'AUC en FOMAML, `+6,77 pts` en 2e ordre).
2. **Limite fondamentale honnête sur le *pointer-chasing* modulaire OOD :** malgré l'attention par emplacement et les poids rapides sur `Q/V`, l'exactitude absolue sur les règles 2-sauts strictement inédites (`(xs[a] + xs[b]) % 4 → xs[ptr]`) reste plafonnée autour de **`44–45 %`** en 36–48 plateaux. Ce résultat reflète une limite réelle du *few-shot* continu purement neuronal sur l'arithmétique modulaire indirecte sans primitives symboliques — et justifie précisément l'approche hybride de Lazarus sur SLM 7B/8B (coupler poids rapides continus + vérification/cristallisation symbolique Système 0).
3. **Calibration v3.2 validée (avec une piste fine) :** le seuil `min_zero_anchor_gain = 0,35` domine `0,08` sur les 3 scénarios de `FastWeightSkillBank` et supprime toute perte Tour 1 sur règle orthogonale. En mode actif unifié, `calibrate_probe_online = True` réduit l'`ECE` de **`-38,6 %`** et améliore la Phase 3 de `+3,90 pts`, mais les mises à jour SGD bruitées sur les 601 paramètres de la sonde abaissent légèrement son AUROC local (`0,631 → 0,593`) ; une calibration en ligne restreinte à 2 scalaires (*Platt scaling* température + biais) permettra de réduire l'ECE sans jamais altérer l'ordre des scores.

---

## 5. Prochaine Étape Matérielle (MacBook Pro M5 Pro)

Le module [`lora_skill_bank.py`](../src/lazarus_cl/lora_skill_bank.py) est implémenté, couvert par tests unitaires, et branché dans [`MLXLazarusAgent`](../src/lazarus_cl/mlx_backend.py) (`crystallize_lora_skill` / `recall_lora_skill`). La prochaine expérience mesurera le rappel 1-shot, le transfert hybride et l'empreinte RAM/latence réelle sur **Qwen2.5-7B-4bit / Qwen3-8B-4bit en Apple MLX** (`≤ 16 Go`).
