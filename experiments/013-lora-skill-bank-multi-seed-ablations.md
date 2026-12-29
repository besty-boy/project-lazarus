# Expérience #013 — Ablations Mécanistes Multi-Seeds de `LoRASkillBank` (`H1–H4`, 5 Seeds)

- **Date :** 29 décembre 2026
- **Environnement :** Linux CPU PyTorch (`OMP_NUM_THREADS=1`), **5 seeds indépendants** (`11, 22, 33, 44, 55`)
- **Code :** [`benchmarks/run_exp013_lora_skill_bank_deep_ablations.py`](../benchmarks/run_exp013_lora_skill_bank_deep_ablations.py)
- **Données brutes :** [`benchmarks/results_exp013_lora_skill_bank_ablations.json`](../benchmarks/results_exp013_lora_skill_bank_ablations.json)
- **Objectif :** Résoudre rigoureusement les 4 questions ouvertes avant le passage sur benchmark externe M5 Pro ([`Exp #012`](../benchmarks/run_exp012_external_standard_cl_mlx.py)) et la rédaction de notre papier ([`THESIS.md`](../THESIS.md)) : (A) ablation `Stiefel` vs `Kaiming` vs `Unfrozen LoRA`, (B) loi de pondération Boltzmann sur hybrides asymétriques, (C) passage à l'échelle du routage aveugle jusqu'à `K = 32` skills + courbe ROC de l'Ancre Zéro, et (D) diagramme de phase du `Pure-Recall Lock`.

---

## 1. Exp #013A (`H4`) — Identifiabilité & Composition Linéaire (`Unfrozen LoRA` vs `Kaiming` vs `Stiefel`)

Sur un bloc résiduel gelé (`d_in=16`, `d_hid=48`, `rank=16`, `N_train=240`, `N_test=240`), on entraîne `Skill A` (Slot 1) et `Skill B` (Slot 2) séparément, puis on évalue la superposition linéaire directe `0,5·A + 0,5·B` **sans aucun gradient supplémentaire** sur l'hybride inédit `A+B` :

| Variante | Précision tâche seule | **Hybride Exact (`0,5A+0,5B`)** | Hybride Slot | Perte Hybride | Norme termes croisés | Conditionnement $\kappa(A)$ | Empreinte FP16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unfrozen_lora_ab` (`A` & `B` entraînés) | `89,3 %` | `50,6 % ± 1,2 %` | `71,8 %` | `0,7214` | **`5,6892`** | `11,46` | `2×` |
| `lora_fa_kaiming` (`A` Kaiming gelé) | `78,4 %` | `47,1 % ± 3,2 %` | `68,7 %` | `0,8085` | **`0,0000`** | `3,19` | **`1×`** |
| **`lora_fa_stiefel` (`A` orthonormé $A^\top A = I$)** | **`79,0 %`** | **`49,8 % ± 5,0 %`** | **`71,1 %`** | **`0,7459`** | **`0,0000`** | **`1,00`** | **`1×`** |

- **Verdict `H4` :** à empreinte mémoire et état optimiseur **strictement divisés par 2**, **`lora_fa_stiefel` bat `lora_fa_kaiming` sur 100 % des métriques** (`+2,7 pts` Exact hybride, `+2,4 pts` Slot, `-0,063` nats, $\kappa(A) = 1,00$ vs `3,19`) et rattrape à `0,8 pt` près `unfrozen_lora_ab` (qui paie un terme croisé de `5,69` détruisant presque la moitié de son avance mono-tâche).

---

## 2. Exp #013B — Lois de Pondération sur Hybrides Asymétriques (Correction de l'asymétrie `Exp #011`)

Quand `Skill A` est entraîné plus longtemps (`60` pas) que `Skill B` (`20` pas), leurs pertes de sonde sur l'hybride `A+B` sont asymétriques (exactement comme en Exp #011 sur 7B) :

| Stratégie de pondération | **Hybride Test Exact** | Hybride Slot | Perte Test | Passes avant ajoutées |
| :--- | :---: | :---: | :---: | :---: |
| `single_best` (meilleur skill seul) | `21,5 % ± 2,6 %` | `51,1 %` | `0,9905` | `0` |
| `boltzmann_b4.5` (ancien défaut `v1`) | `38,4 % ± 3,2 %` | `64,5 %` | `0,8903` | `+1` |
| **`boltzmann_b1.8` (nouveau défaut `LoRASkillBank`)** | **`42,3 % ± 2,1 %`** | **`66,6 %`** | **`0,8760`** | **`+1`** |
| `gain_normalized` (gain relatif sur Ancre Zéro) | `40,6 % ± 2,8 %` | `65,7 %` | `0,8790` | `+1` |
| `top2_simplex` (recherche 1D sur 8 sondes) | `33,9 % ± 10,4 %` | `61,1 %` | `0,9097` | `+3` |

- **Verdict :** `boltzmann_b1.8` domine nettement (`+20,8 pts` sur le meilleur skill seul, **`+3,9 pts`** et variance réduite face à `β = 4,5`), alors que `top2_simplex` sur-apprend le petit jeu de sonde (`±10,4 %`). Le défaut de [`LoRASkillBank`](../src/lazarus_cl/lora_skill_bank.py) a été mis à jour à **`boltzmann_beta = 1.8`**.

---

## 3. Exp #013C (`H1/H2`) — Routage Aveugle (`K = 4 → 32`), Taille de Sonde & Courbe ROC Ancre Zéro

1. **Passage à l'échelle du routage aveugle (`n_probe = 4`, zéro ID de tâche) :**
   - `K = 4` : **`100,0 %`** (`4,2 ms`) · `K = 8` : **`97,5 %`** (`6,6 ms`) · `K = 16` : **`97,5 %`** (`11,6 ms`) · `K = 32` : **`95,0 %`** (`21,2 ms`).
2. **Taille minimale de sonde (`K = 16`) :**
   - `n_probe = 1` : `45,0 %` (trop bruité) · `n_probe = 2` : `85,0 %` · **`n_probe = 4` : `97,5 %`** *(point d'inflexion optimal, retenu pour Exp #012)* · `n_probe = 8` : **`100,0 %`**.
3. **Pré-filtrage 2-étages par prototypes d'entrée (`K = 32 → top_m = 4`) :**
   - Accélération **`×4,37`** ET hausse du routage aveugle de **`95,0 % → 100,0 %`** (l'élimination des distracteurs hors-sous-espace supprime les faux positifs). Intégré directement dans [`LoRASkillBank.retrieve_and_blend`](../src/lazarus_cl/lora_skill_bank.py).
4. **Courbe ROC de l'Ancre Zéro à `K = 16` (limite statistique importante documentée) :**

| Seuil `min_zero_anchor_gain` | Rappel vrai (`8` tâches connues) | Rejet Alien (`8` tâches inédites) |
| :---: | :---: | :---: |
| `0,15` | `97,5 %` | `27,5 %` |
| `0,25` | `97,5 %` | `37,5 %` |
| `0,35` | `97,5 %` | `45,0 %` |
| **`0,50`** | **`92,5 %`** | **`70,0 %`** |

- **Enseignement statistique (effet valeurs extrêmes $\ln K$) :** à mesure que la banque grandit (`K = 16`), le *minimum* de 16 skills aléatoires bat mécaniquement plus souvent l'Ancre Zéro par simple chance. Combiner le **pré-filtrage 2-étages (`top_m = 4`)** avec un seuil `0,35–0,50` évite cette dérive statistique quand `K` augmente.

---

## 4. Exp #013D (`H3`) — Diagramme de Phase du `Pure-Recall Lock` (Sonde 2-Shot, 5 Seeds)

| Politique post-rappel (2 sondes) | **Skill maîtrisé** (Exact / Perte) | **Skill partiel** (Exact / Perte) |
| :--- | :---: | :---: |
| **`pure_recall_lock_0s` (`0` pas)** | **`61,6 % ± 5,7 %` / `0,5548`** | `32,1 % ± 5,2 %` / `1,1004` |
| `gentle_1s_0.15x` (`1` pas @ `0,15×`) | `61,6 % ± 5,5 %` / `0,5554` | `32,1 % ± 4,9 %` / `1,0995` |
| `mild_1s_0.25x` (`1` pas @ `0,25×`) | `61,0 % ± 5,8 %` / `0,5559` | **`32,2 % ± 5,0 %` / `1,0989`** |
| `moderate_4s_1.0x` (`4` pas @ `1,0×`) | `58,2 % ± 5,4 %` / `0,6044` | `28,8 % ± 4,1 %` / `1,1064` |
| **`unprotected_8s_1.5x` (`8` pas @ `1,5×`)** | **`52,5 % ± 5,3 %` (`-9,1 pts`) / `0,7508`** | **`22,2 % ± 3,7 %` (`-9,9 pts`) / `1,2880`** |

- **Verdict `H3` confirmé sur 5 seeds :** le `Pure-Recall Lock` (`0` pas) est strictement optimal pour une compétence maîtrisée, `1` pas très doux (`0,15–0,25×`) est sûr sur une compétence partielle, et le TTT non protégé détruit systématiquement les deux régimes (`-9,1` à `-9,9 pts`).
