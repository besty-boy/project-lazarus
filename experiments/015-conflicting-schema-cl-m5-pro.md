# Expérience #015 — Apprentissage Continu à Schémas Conflictuels (`Régime I + II` Unifié) sur `Qwen2.5-7B-Instruct-4bit` (M5 Pro MLX)

- **Date :** 2 janvier 2027
- **Matériel :** Apple MacBook Pro M5 Pro (`24 Go` RAM unifiée, pic mesuré `5,438 Go ≤ 16,0 Go`)
- **Modèle :** `mlx-community/Qwen2.5-7B-Instruct-4bit` (`32` adaptateurs Stiefel LoRA-FA `qvod`, rang `16`, `2,75 Mo` FP16/compétence)
- **Script :** [`benchmarks/run_exp015_conflicting_cl_m5_pro.py`](../benchmarks/run_exp015_conflicting_cl_m5_pro.py)
- **Données brutes :** [`benchmarks/results_exp015_conflicting_cl_7b.json`](../benchmarks/results_exp015_conflicting_cl_7b.json)
- **Journal console :** [`benchmarks/logs/2027-01-02/126_exp015_conflicting_cl.log`](../benchmarks/logs/2027-01-02/126_exp015_conflicting_cl.log)

---

## 1. Objectif : Résoudre la Question Clé Posée par `Exp #012`

Dans [`Exp #012`](./012-external-standard-cl-m5-pro.md), sur 4 tâches de classification NLP **disjointes** (instructions et vocabulaires sans recouvrement), les cartouches LoRA-FA se sont révélées naturellement quasi-orthogonales (`|cos| ≈ 0,046`), permettant à un `SeqLoRA` doux (`lr = 3e-4`) d'éviter un oubli sévère (`BWT ≈ +0,2 pt`).

**Question falsifiable de `Exp #015` :** que se passe-t-il sur le **même LLM 7B** lorsque le flux continu mélange **des tâches à schéma d'entrée partagé et règles conflictuelles (Régime I)** avec **une tâche d'extraction structurée JSON externe (Régime II)** et **4 Canaries OOD hétérogènes** ?

### Protocole séquentiel (4 tâches + 4 suites OOD jamais vues)
1. **T1 (`protocol_alpha`) :** schéma neutre `Packet: src=N* | lvl=L*` → `VORTEX/PRISM/HELIX / HOLD/SHUNT/PURGE` (`9` train, `2` probes, `6` test).
2. **T2 (`protocol_beta`) :** **même schéma neutre** → `QUARTZ/AMBER/ONYX / SEAL/DRAIN/SPARK` *(conflit frontal avec T1 !)*.
3. **T3 (`protocol_gamma`) :** **même schéma neutre** → `DELTA/SIGMA/OMEGA / SYNC/DROP/FORK` *(conflit frontal avec T1 & T2 !)*.
4. **T4 (`yelp_json`) :** avis externes `fancyzhx/yelp_polarity` convertis en extraction JSON stricte `{"sent":"POS"|"NEG","ok":1|0}` (`24` train, `4` probes, `40` test).
5. **4 Canaries OOD jamais vus :** `google/boolq`, `math_arithmetic`, `python_code`, `general_factual_qa`.

---

## 2. Résultats Tête-à-Tête (`Zero-Shot` vs `SeqLoRA` vs `LoRASkillBank`)

### 2.1 Rétention & Oubli Catastrophique

| Méthode | **Exact AA** | **Exact BWT** | **Slot AA** | **Slot BWT** | Routage aveugle (`0` ID) | Pic RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Zero-Shot Base` | `0,0 %` | — | `0,0 %` | — | — | `4,01 Go` |
| `SeqLoRA` (séquentiel sans banque) | `31,9 %` | **`-44,4 pts`** | `38,1 %` | **`-55,6 pts`** | — | `5,44 Go` |
| **`LoRASkillBank` (Bayésien unifié)** | **`47,9 %`** (`+16,0`) | **`+0,0 pts`** | **`64,6 %`** (`+26,5`) | **`+0,0 pts`** | **`4/4 (100,0 %)`** | **`5,44 Go`** |

**Trajectoire d'oubli catastrophique de `SeqLoRA` (Exact / Slot) :**
- Après T1 (`alpha`) : `alpha = 50,0 %` (`75,0 %` Slot)
- Après T2 (`beta`) : **`alpha = 0,0 %` (`0,0 %` Slot — effacement total !)** · `beta = 50,0 %` (`75,0 %`)
- Après T3 (`gamma`) : **`alpha = 0,0 %` · `beta = 0,0 %`** · `gamma = 83,3 %` (`91,7 %`)
- Après T4 (`yelp_json`) : **`alpha = 0,0 %` · `beta = 0,0 %`** · `gamma = 50,0 %` (`75,0 %`) · `yelp_json = 77,5 %`

**Rappel aveugle Step-0 de `LoRASkillBank` (1 seul routeur unifié Régime I + II) :**
- `protocol_alpha` : `routed = True` (`id=0`, `z = -0,177`, `465 ms`) → **`50,0 %` Exact / `75,0 %` Slot** (`NLL = 0,1931`)
- `protocol_beta` : `routed = True` (`id=1`, `z = -0,177`, `453 ms`) → **`33,3 %` Exact / `50,0 %` Slot** (`NLL = 0,2706`)
- `protocol_gamma` : `routed = True` (`id=2`, `z = -0,177`, `453 ms`) → **`33,3 %` Exact / `58,3 %` Slot** (`NLL = 0,2816`)
- `yelp_json` : `routed = True` (`id=3`, `z = +0,160`, `1 234 ms`) → **`75,0 %` Exact** (`NLL = 0,1504`)

### 2.2 Intégrité des Capacités Générales (4 Canaries OOD jamais vus)

| Canary OOD | `Zero-Shot` NLL | `SeqLoRA` NLL (**Dérive**) | **`LoRASkillBank` NLL (Δ)** | Porte OOD vMF (`z`) |
| :--- | :---: | :---: | :---: | :---: |
| `boolq` | `0,8376` | `1,2240` (**`+0,3864`**) | **`0,8376` (`+0,0000`)** | Rejeté (`-63,50σ`) |
| `math_arithmetic` | `0,3450` | `2,5369` (**`+2,1919`, ×7,4 !**) | **`0,3450` (`+0,0000`)** | Rejeté (`-72,69σ`) |
| `python_code` | `0,3143` | `1,3033` (**`+0,9890`, ×4,1 !**) | **`0,3143` (`+0,0000`)** | Rejeté (`-75,31σ`) |
| `general_factual_qa` | `1,0979` | `1,7401` (**`+0,6422`**) | **`1,0979` (`+0,0000`)** | Rejeté (`-67,28σ`) |

---

## 3. Portée & Limites Honnêtes

- **Ce que `Exp #015` établit fermement :** dès que des tâches partagent une entrée conflictuelle ou modifient le format de sortie (cas réel de personnalisation locale multi-projets), `SeqLoRA` détruit intégralement les règles antérieures (`BWT = -44,4 / -55,6 pts`) **et** dégrade sévèrement les 4 capacités générales OOD (`Math ×7,4`, `Python ×4,1`). Un **seul** `LoRASkillBank` bayésien unifié gère simultanément les deux régimes (`4/4` routages aveugles, `BWT = 0,0`, `4/4` Canaries OOD à `Δ = 0,0000`) dans `5,44 Go` RAM et `11,0 Mo` FP16.
- **Limites d'échantillon à combler en v2 :** les 3 protocoles symboliques ne comportent que `n_eval = 6` requêtes de test chacun (contre `n_eval = 40` sur `yelp_json`), et une seule seed (`42`) a été exécutée. Une réplication multi-seeds à `n_eval ≥ 50` par protocole (et sur tâches NLP conflictuelles publiques, ex. inversion de polarité ou remapping de taxonomies) consolidera la puissance statistique pour soumission conférence.
