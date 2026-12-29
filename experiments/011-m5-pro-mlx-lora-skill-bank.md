# Expérience #011 — Premier Benchmark Réel Apple Silicon M5 Pro (MLX) de `LoRASkillBank` (7B & 8B)

- **Date :** 2026-12-29
- **Matériel :** Apple MacBook Pro M5 Pro (24 Go RAM unifiée, plafond strict `<= 16,0 Go` via `MLXMemoryGuard`)
- **Modèles testés (4-bit MLX) :** `mlx-community/Qwen2.5-7B-Instruct-4bit` (`v1` & `v2`) et `mlx-community/Qwen3-8B-4bit` (`v2`)
- **Code :** [`src/lazarus_cl/lora_skill_bank.py`](../src/lazarus_cl/lora_skill_bank.py), [`src/lazarus_cl/mlx_backend.py`](../src/lazarus_cl/mlx_backend.py), [`benchmarks/run_exp011_m5_pro_lora_skill_bank.py`](../benchmarks/run_exp011_m5_pro_lora_skill_bank.py)
- **Données brutes :**
  - `v1` (`Qwen2.5-7B`, `q+v`, 27 pas `batch=1`) : [`benchmarks/results_exp011_m5_pro_lora_skill_bank.json`](../benchmarks/results_exp011_m5_pro_lora_skill_bank.json)
  - `v2` (`Qwen2.5-7B`, `q+v+o+down`, 18 époques full-batch) : [`benchmarks/results_exp011_v2_m5_pro_lora_skill_bank.json`](../benchmarks/results_exp011_v2_m5_pro_lora_skill_bank.json)
  - `v2` (`Qwen3-8B`, `q+v+o+down`, 18 époques full-batch) : [`benchmarks/results_exp011_v2_qwen3_8b_4bit_qvod.json`](../benchmarks/results_exp011_v2_qwen3_8b_4bit_qvod.json)

---

## 1. Objectif & Protocole

Porter la banque de compétences en poids rapides validée sur nos prototypes 49K–65K ([Exp #009](./009-lazarus-v3-novel-continual-mechanisms.md), [Exp #010](./010-lazarus-v4-relational-slot-attention.md)) sur de **vrais LLMs 7B–8B 4-bit en Apple MLX** en exploitant **LoRA-FA** (matrice $A$ aléatoire Kaiming gelée, seule la matrice $B$ est entraînée et archivée en FP16) :

1. **Composition linéaire exacte :** $A \sum_m \pi_m B_m = \sum_m \pi_m (A B_m)$, sans aucun terme croisé lors du mélange de Boltzmann.
2. **Ancre Zéro sans point selle :** $B = 0 \Rightarrow \Delta W = 0$ (modèle de base strictement intact), tout en gardant un gradient immédiat non nul $\nabla_B \mathcal{L} = A^\top g$.
3. **Empreinte compacte :** `1,00 Mo` FP16/compétence sur `q_proj+v_proj`, et seulement `2,75 Mo` (`Qwen2.5-7B`) / `3,25 Mo` (`Qwen3-8B`) en ajoutant `o_proj + mlp.down_proj`.

### Protocole à régimes cachés (zéro fuite de label)
Les 5 régimes utilisent **exactement le même schéma d'entrée neutre** (`Packet: src=<N1|N2|N3>-<id> | lvl=<L1|L2|L3> | tag=<X|Y>\nRule output:`), sans aucun nom de régime dans le prompt. Pour chaque régime, 9 exemples d'entraînement (`tag=X`), 2 exemples de sonde (`tag=P`) et 6 requêtes de test (`tag=Y`, IDs inédits) sont strictement disjoints :
- **Phases 1–3 (`protocol_alpha` → `protocol_beta` → `protocol_gamma`) :** 3 règles inventées à 2 emplacements (`SLOT1 / SLOT2`), apprises par TTT masqué sur la complétion uniquement, archivées en FP16, puis purgées (`B = 0`) entre chaque régime.
- **Phase 4.1 — Retour exact sur `protocol_alpha` (sonde 2-shot) :** `Flush-Only` vs Rappel 1-Shot (`Step 0`, *forward-only*) + ablation **Protection Post-Rappel** (`1` pas @ `0,25× LR`) vs **Non protégé** (`8` pas @ `1,5× LR`).
- **Phase 4.2 — Hybride compositionnel `hybrid_ab` (`SLOT1` d'Alpha + `SLOT2` de Beta, jamais vu) :** diagnostic des compétences individuelles `Alpha` / `Beta`, `Flush-Only`, et mélange linéaire de Boltzmann.
- **Phase 4.3 — Protocole alien orthogonal `alien_cobalt` (`{COBALT:<num>-><word>}`) :** vérification que le **Zero-Delta Anchor** (`min_zero_anchor_gain = 0,35`) bloque tout transfert négatif.
- **Phase 4.4 — Intégrité Canary & mémoire unifiée Metal.**

---

## 2. Résultats Complets (`v1` vs `v2` sur `Qwen2.5-7B` & `Qwen3-8B`)

| Métrique | **v1** `Qwen2.5-7B` (`qv`, 27×1) | **v2** `Qwen2.5-7B` (`qvod`, 18 ep FB) | **v2** `Qwen3-8B` (`qvod`, 18 ep FB) |
| :--- | :---: | :---: | :---: |
| Temps chargement / TTT par régime | `1,18 s` / `1,80 s` | `0,87 s` / `11,33 s` | `0,87 s` / `11,34 s` |
| Pic RAM Metal (plafond `≤ 16,0 Go`) | **`4,558 Go`** | **`4,627 Go`** | **`4,859 Go`** |
| Taille par skill FP16 (×3 skills) | `1,000 Mo` (`3,00 Mo`) | `2,750 Mo` (`8,25 Mo`) | `3,250 Mo` (`9,75 Mo`) |
| **Phase 1 `alpha`** (NLL / Exact / Slot) | `0,3359` / `16,7 %` / `33,3 %` | **`0,1578` / `66,7 %` / `83,3 %`** | `0,3840` / `16,7 %` / `41,7 %` |
| **Phase 2 `beta`** (NLL / Exact / Slot) | `0,4888` / `16,7 %` / `33,3 %` | **`0,2626` / `50,0 %`** / `58,3 %` | `0,2804` / **`50,0 %` / `66,7 %`** |
| **Phase 3 `gamma`** (NLL / Exact / Slot) | `0,4510` / `16,7 %` / `41,7 %` | `0,3288` / `33,3 %` / `58,3 %` | **`0,3203`** / `33,3 %` / **`66,7 %`** |
| **4.1 Recall Step 0** vs Flush-12 (NLL) | **`0,3359`** vs `3,6283` | **`0,1578`** vs `4,2620` | **`0,3841`** vs `4,8467` |
| **4.1 Recall Step 0** Exact / Slot (latence) | `16,7 %` / `33,3 %` (`441 ms`) | **`66,7 %` / `83,3 %`** (`484 ms`) | `16,7 %` / `41,7 %` (`494 ms`) |
| **4.1 + Protected** (`1s @ 0,25×`) NLL / Exact | **`0,3339` / `33,3 %`** | `0,5075` / `16,7 %` | `1,2212` / `0,0 %` |
| **4.1 + Unprotected** (`8s @ 1,5×`) NLL / Exact | `1,3537` / `0,0 %` | `3,3137` / `0,0 %` | `5,6919` / `0,0 %` |
| **4.2 Hybrid A+B** Alpha / Beta / Blend S0 (NLL) | `2,546` / `2,457` / **`2,252`** | `4,538` / `5,274` / **`4,016`** | `2,583` / `5,133` / **`2,557`** |
| **4.2 Hybrid A+B** raffiné 4 / 12 vs Flush-12 (NLL) | **`1,401` / `1,392`** vs `3,970` | **`1,983` / `2,623`** vs `4,456` | **`2,098` / `1,949`** vs `3,349` |
| **4.3 Alien** forcé vs Zero-Anchor (NLL) | `6,8971` vs **`5,9349`** | `18,9824` vs **`5,9349`** | `7,6706` vs **`5,5482`** |
| **4.3 Alien** garde-fou / après 8 ep TTT (NLL) | `clean_slate` / `1,5134` | `clean_slate` / `1,5007` | `clean_slate` / **`1,2430`** |
| **4.4 Canary** Zero-Anchor / Skill A actif ($\Delta$) | **`+0,0000`** / `+0,1832` | **`+0,0000`** / `+4,6489` | **`+0,0000`** / `+5,0371` |

---

## 3. Analyse & 4 Enseignements Clés

### 3.1 Diagnostic `v1 → v2` : pourquoi l'accumulation full-batch + `o_proj`/`down_proj` débloque le routage conditionnel
- En `v1` (`q_proj+v_proj`, 27 pas séquentiels `batch=1`), le 7B apprenait rapidement le vocabulaire du protocole (`NLL 6,37 → 0,34` en `1,8 s`) mais plafonnait à `16,7 %` d'Exact Match (`33,3 %` Slot = hasard sur 3 mots), avec effondrement vers le dernier exemple vu en 2-shot (`3/3` sur `HELIX / HOLD` en Phase 4.1 `Flush-12`).
- Le passage en `v2` à l'**accumulation de gradient full-batch** (décroissance cosinus) et aux projections **`q_proj + v_proj + o_proj + mlp.down_proj`** quadruple l'Exact Match de `protocol_alpha` (**`16,7 % → 66,7 %`**, `Slot 83,3 %`), triple celui de `beta` (`50,0 %` sur 7B et 8B) et double celui de `gamma` (`33,3 %`, `Slot 66,7 %` sur 8B).
- **Observation fine sur les prédictions :** `SLOT2` (conditionné par le token propre `lvl=L1/L2/L3`) atteint déjà **`6/6 = 100 %`** sur `Qwen2.5-7B` (`alpha`) et `Qwen3-8B` (`gamma`). Les erreurs restantes portent sur `SLOT1` (`src=N1-801`), où l'identifiant aléatoire inédit `-801` est accolé au préfixe.

### 3.2 Loi de protection post-rappel à 3 régimes sur LLM 7B/8B (`Pure-Recall Lock`)
- **Non protégé (`8` pas @ `1,5× LR` sur 2 sondes) :** l'effondrement découvert sur 65K en Exp #009 se reproduit de façon encore plus violente sur 7B/8B — génération dégénérée en boucle (`"VORTEXTEXTEXT..."` sur `Qwen2.5-7B`, NLL `3,31` ; `"/ / / / / /"` sur `Qwen3-8B`, NLL `5,69`, `0 %` Slot).
- **Nuance propre aux adaptateurs `qvod` à fort LR (`2e-3`) :** en `v2 7B`, le rappel Step 0 atteint déjà `selected_loss = 0,0777` sur les sondes (`66,7 %` Exact / `83,3 %` Slot) ; appliquer même `1` pas à `0,25×` (`5e-4`) sur 2 sondes le dégrade (`0,1578 → 0,5075`, Exact `66,7 % → 16,7 %`).
- **Correctif intégré dans [`post_recall_schedule`](../src/lazarus_cl/lora_skill_bank.py) :** ajout d'un **verrou `Pure-Recall Lock` (`0` pas, `lr_scale = 0,0`)** dès que `selected_loss < 0,25` (et abaissement du raffinement modéré `0,25–0,70` à `1` pas @ `0,15× LR`).

### 3.3 Compromis spécialisation / interférence (`qv` vs `qvod`) résolu par l'Ancre Zéro
- Ajouter `mlp.down_proj` fait bondir la maîtrise symbolique, mais spécialise fortement les logits quand la compétence reste montée (`Canary +4,65` sur 7B / `+5,04` sur 8B, et NLL forcée sur `alien_cobalt` jusqu'à `18,98` vs `5,93` neutre).
- Sur **3/3 runs**, le garde-fou **Zero-Delta Anchor** détecte immédiatement l'incompatibilité en `< 510 ms` (`adopted=False`, `clean_slate_zero_anchor`), bloque l'intégralité du transfert négatif (`+13,05 nats` évités sur `v2 7B`) et garantit un **Canary strictement intact (`delta = 0,0000`)** dès retour à $B = 0$.

### 3.4 Superposition linéaire LoRA-FA sur hybride inédit `A+B`
- Sur **3/3 runs** (`v1 7B`, `v2 7B`, `v2 8B`), le mélange linéaire de Boltzmann dès le **Step 0 (zéro gradient)** obtient une NLL strictement inférieure à **Alpha seul ET Beta seul** (`2,252` vs `2,546/2,457` ; `4,016` vs `4,538/5,274` ; `2,557` vs `2,583/5,133`), puis converge systématiquement bien plus bas que `Flush-Only` après raffinement (`1,39–2,62` vs `3,35–4,46`).

---

## 4. Limites Ouvertes & Suites Directes
1. **Budget d'époques non saturé :** aucun des 6 runs `qvod` n'a atteint `early_stop=0,03` en 18 époques (`train_end` entre `0,112` et `0,335`) ; un test à `30` époques permettra de mesurer jusqu'où monte `SLOT1` (`src=N1-<id>`).
2. **Pondération asymétrique en hybride `A+B` :** même avec `boltzmann_beta = 1,8`, l'écart de NLL probe entre `Alpha` et `Beta` concentre `> 94 %` du poids sur `Alpha` en `v2` — un mélange par **normalisation de rang / température adaptative** (ou per-token routing) sera à tester pour obtenir une vraie superposition `50/50`.
3. **Profiling énergétique :** mesurer la consommation réelle en Watts / Joules par rappel et par phase TTT via `powermetrics` sur M5 Pro.
