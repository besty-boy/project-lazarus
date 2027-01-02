# Expérience #014 — Frontières Théoriques & Contrôles Adversariaux (`EVT K=4..64`, Régime I + `H4` 7B, 4 Canaries OOD, Contrôle Sans Instructions & `Q21` SPRM)

- **Date :** 2 janvier 2027
- **Matériel :** Apple MacBook Pro M5 Pro (`Qwen2.5-7B-Instruct-4bit` MLX pour `14B/14C` ; PyTorch CPU déterministe `OMP_NUM_THREADS=1` pour `14A/14D`)
- **Scripts :**
  - `14A` : [`benchmarks/run_exp014a_evt_scaling_5seed.py`](../benchmarks/run_exp014a_evt_scaling_5seed.py) → [`results_exp014a_evt_scaling.json`](../benchmarks/results_exp014a_evt_scaling.json)
  - `14B & 14C` : [`benchmarks/run_exp014bc_mlx_frontiers.py`](../benchmarks/run_exp014bc_mlx_frontiers.py) → [`results_exp014bc_mlx_frontiers.json`](../benchmarks/results_exp014bc_mlx_frontiers.json)
  - `14D` (`Q21`) : [`benchmarks/run_exp014d_sprm_v4_2hop.py`](../benchmarks/run_exp014d_sprm_v4_2hop.py) → [`results_exp014d_sprm_v4_2hop.json`](../benchmarks/results_exp014d_sprm_v4_2hop.json)

---

## 1. Exp #014A — Loi des Valeurs Extrêmes ($\sqrt{\ln K}$) & Passage à l'Échelle `K = 4 → 64` (5 Seeds)

Teste directement le Défi Ouvert #1 de `paper/DRAFT_PAPER_LAZARUS_SKILLBANK.md` sur **64 compétences archivées + 16 tâches *alien* inédites**, dans **les deux régimes limites** :

### Régime II — Variétés de domaine distinctes (`K = 4 → 64`, moyenne ± écart-type sur 5 seeds)

| Méthode | `K = 4` (Rec / Rej) | `K = 16` (Rec / Rej) | `K = 32` (Rec / Rej) | **`K = 64` (Rec / Rej / BalAcc)** | Appels avant (`K=64`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fixed_zero_anchor` ($\tau = 0,35$) | `100 % / 78,8 %` | `100 % / 58,8 %` | `98,3 % / 48,8 %` | `95,0 % / 36,2 % / 65,6 %` | `67,0` |
| `evt_calibrated_anchor` (zéro prototype) | `100 % / 78,8 %` | `86,7 % / 98,8 %` | `78,3 % / 96,2 %` | `71,7 % / 88,8 % / 80,2 %` | `67,0` |
| `two_stage_prefilter_m4` (`top_m = 4`) | `100 % / 78,8 %` | `100 % / 86,2 %` | `100 % / 92,5 %` | `100 % / 85,0 % / 92,5 %` | `7,0` |
| **`bayesian_vmf_dual_gate`** | **`100 % / 100 %`** | **`100 % / 98,8 %`** | **`100 % / 98,8 %`** | **`100,0 % / 98,8 % / 99,4 %`** | **`2,9` (`×23,1`)** |

### Régime I — Variété d'entrée neutre partagée (zéro séparation de domaine, `K = 64`)

| Méthode | `K = 4` (Rec / Rej) | `K = 16` (Rec / Rej) | **`K = 64` (Rec / Rej / BalAcc)** | Gain alien brut (`K=64`) |
| :--- | :---: | :---: | :---: | :---: |
| `fixed_zero_anchor` | `90,0 % / 88,8 %` | `98,3 % / 48,8 %` | `91,7 % /` **`6,2 %`** `/ 49,0 %` | `0,382` |
| **`evt_calibrated_anchor`** | `90,0 % / 88,8 %` | `86,7 % / 82,5 %` | **`75,0 % / 82,5 % / 78,8 %`** | `0,382` |
| **`bayesian_vmf_dual_gate`** *(même algo !)* | `90,0 % / 88,8 %` | `83,3 % / 82,5 %` | **`71,7 % / 82,5 % / 77,1 %`** | `0,374` |

- **Verdict `14A` :** la dérive EVT en $\sqrt{\ln K}$ est confirmée (`AlienBestGain` : `0,108 → 0,174 → 0,251 → 0,337 → 0,447`), faisant chuter l'ancre fixe à `6,2 %` de rejet alien en Régime I. Le **pré-filtrage adaptatif par variance (`spread ≥ 0,08`) + porte vMF + EVT** résout simultanément les deux régimes : **`99,4 %` BalAcc (`×23,1` plus rapide)** en Régime II et **`+28,1 pts`** en Régime I sans effondrement.

---

## 2. Exp #014B — Invariance Régime I & Falsification Honnête de `H4` sur Hybride 7B (`Qwen2.5-7B-4bit`, `n = 6`)

Test direct sur les protocoles cachés à prompts neutres identiques (`Exp #011` : `alpha`, `beta`, `hybrid_ab`, `alien_cobalt`) avec le routeur bayésien unifié activé (`use_domain_prototype = True`) :

| Métrique (`Qwen2.5-7B-4bit`, `qvod`, 18 ep) | `Stiefel` ($A^\top A = I_r$) | `Kaiming` |
| :--- | :---: | :---: |
| `protocol_alpha` (Exact / Slot / NLL) | `50,0 % / 75,0 % / 0,1931` | `50,0 % / 75,0 % / 0,1834` |
| `protocol_beta` (Exact / Slot / NLL) | `33,3 % / 50,0 % / 0,2705` | `33,3 % / 50,0 % / 0,2292` |
| Rappel 1-Shot `alpha` + `Pure-Recall Lock` | **Adopté (`id=0`, `z=-0,177`, `0` pas)** · `50,0 %` | **Adopté (`id=0`, `z=-0,177`, `0` pas)** · `50,0 %` |
| Rejet `alien_cobalt` (même prompt, `z=-0,177`) | **Rejeté (`adopted=False`, `Canary Δ=0,0000`)** | **Rejeté (`adopted=False`, `Canary Δ=0,0000`)** |
| `hybrid_ab` : Alpha / Beta seuls (NLL / Slot) | `3,585` (`33,3 %`) / `4,496` (`16,7 %`) | `3,752` (`33,3 %`) / `4,774` (`16,7 %`) |
| `hybrid_ab` : **Mélange linéaire `50/50`** (NLL / **Slot**) | **`1,0334`** / **`0,0 %`** (`"ON / SHUNT"`) | **`1,0775`** / **`0,0 %`** (`"ONYX / SHUNT"`) |
| `hybrid_ab` : Boltzmann Step-0 (NLL / Slot / poids) | `3,381` / `33,3 %` (`[0,001, 0,973, 0,026]`) | `3,527` / `25,0 %` (`[0,001, 0,966, 0,033]`) |

- **Double enseignement critique (falsification lucide de `H4` sur 7B) :**
  1. **Invariance Régime I validée :** même avec les prototypes activés, le routeur reconnaît que `alpha`, `beta` et `alien_cobalt` partagent la même variété (`z = -0,177`), rappelle `alpha` à `0` pas et rejette `alien_cobalt` (`Canary Δ = 0,0000`).
  2. **Linéarité dans l'espace des poids $\neq$ composition sémantique en décodage glouton :** le mélange `50/50` réduit massivement la NLL (`3,58 → 1,03`, bon *warm-start* pour quelques pas de TTT), **mais effondre le Slot Match glouton à `0,0 %`** (`"ON / SHUNT"`) parce que `Alpha` et `Beta` écrivent tous deux des logits concurrents sur **les deux emplacements** (`SLOT1` et `SLOT2`) ! Contrairement à `Exp #013A` (où les deux skills avaient des sorties disjointes), une simple somme globale de poids ne sépare pas deux emplacements sur un LLM 7B — cela requiert un **routage par token ou par couche** (nouvelle question `Q22`). De plus, `Stiefel` ne surpasse pas significativement `Kaiming` à 7B (`r=16 \ll d=3584`).

---

## 3. Exp #014C — 4 Canaries OOD, Contrôle « Sans Instructions » (Reviewer #2) & Géométrie Spectrale 7B

### 3.1 Suite de 4 Canaries OOD hétérogènes (sur banque 4 tâches `Exp #012 Order 1`)

| Domaine OOD jamais vu | `Zero-Anchor` NLL | `LoRASkillBank` NLL (**Δ**) | Rejet OOD Domaine (`z` / latence) |
| :--- | :---: | :---: | :---: |
| `boolq` (compréhension) | `0,0004` | `0,0004` (**`+0,0000`**) | **Rejeté (`z = -13,66σ`, `361 ms`)** |
| `math_arithmetic` (problèmes) | `0,3450` | `0,3450` (**`+0,0000`**) | **Rejeté (`z = -24,68σ`, `197 ms`)** |
| `python_code` (fonctions) | `0,3143` | `0,3143` (**`+0,0000`**) | **Rejeté (`z = -40,16σ`, `168 ms`)** |
| `general_factual_qa` (culture) | `1,0979` | `1,0979` (**`+0,0000`**) | **Rejeté (`z = -23,82σ`, `150 ms`)** |

### 3.2 Contrôle Adversarial « Sans Instructions » (texte brut uniquement, `100` lots 4-shot = `400` exemples)
En supprimant **100 % des préfixes d'instructions** de chaque prompt (il ne reste que le texte brut de Wikipédia, avis Yelp, questions Yahoo, dépêches AG News ou passages BoolQ) :
- **Routage aveugle *in-domain* (4-shot) :** **`69 / 80 = 86,25 %`** (`dbpedia 85 %`, `yelp 75 %`, `yahoo 95 %`, `ag_news 90 %` — sous le seuil de `90 %`, mais `3,45×` au-dessus du hasard `25 %`, prouvant que la géométrie capture bien la sémantique du contenu et non les seules chaînes d'instructions).
- **Rejet OOD `BoolQ` (sans instruction) :** **`20 / 20 = 100,0 %`**.

### 3.3 Géométrie Spectrale des Cartouches 7B (`Stiefel` vs `Kaiming`)
- **`Stiefel` :** rang effectif moyen `12,05–13,39` (sur rang max `16`), `mean |cos(B_i, B_j)| = 0,0457`.
- **`Kaiming` :** rang effectif moyen `12,08–13,54`, `mean |cos(B_i, B_j)| = 0,0423`.
→ Confirme l'orthogonalité naturelle quasi-identique à $d \gg r$ (`3584`–`18944`).

---

## 4. Exp #014D (`Q21`) — Falsification de *SPRM* (*Denoising Recursion*, `arXiv:2604.18839`) sur Lazarus v4 2-Hop OOD (3 Seeds)

| Perturbation d'état $\sigma$ (`Lazarus v4`, 49K params) | OOD AUC (`12` règles 2-Hop) | Exactitude Finale OOD | Robustesse sous bruit `0,25` |
| :--- | :---: | :---: | :---: |
| `sprm_sigma_0.00` (baseline) | **`41,53 % ± 0,27 %`** | `44,10 % ± 2,12 %` | **`44,74 %`** |
| `sprm_sigma_0.08` | `40,48 % ± 1,29 %` | `43,52 % ± 2,01 %` | `43,87 %` |
| `sprm_sigma_0.16` | `41,22 % ± 0,80 %` | **`44,85 % ± 0,87 %`** | `43,92 %` |
| `sprm_sigma_0.28` | `40,90 % ± 0,57 %` | `43,86 % ± 0,70 %` | `43,69 %` |

- **Verdict `Q21` (Falsifiée — négatif instructif) :** *SPRM* réduit la variance inter-seeds (`±2,12 → ±0,87` à `σ = 0,16`) mais **ne franchit pas le plafond `~44–45 %`** en *pointer-chasing* modulaire 2-Hop. Le bloc relationnel `v4` est déjà un attracteur stable sous bruit (`44,74 %`) ; la limite est la généralisation arithmétique/symbolique discrète en pur continu (d'où le rôle des primitives vérifiées Système 0).
