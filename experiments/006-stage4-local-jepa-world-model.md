# Expérience #006 — Modèle du Monde Local (JEPA) : Planification Latente & Adaptation aux Changements du Monde

- **Date :** 2026-12-27
- **Étape liée :** Étape 4 (*Modèle du Monde local — JEPA / planification au-delà du texte pur*)
- **Statut :** `Succès`

---

## 1. Hypothèse
Un petit **Modèle du Monde latent de type JEPA** (*Joint Embedding Predictive Architecture* : encodeur contexte + encodeur cible EMA + prédicteur latent conditionné par l'action + régularisation anti-collapse VICReg), co-résidant facilement à côté d'un SLM 7B–8B sous le plafond de 16 Go du M5 Pro, doit :
1. Apprendre des représentations latentes **sans effondrement** (*representation collapse*) et prédire des trajectoires multi-pas sans générer de texte ni reconstruire l'observation brute.
2. Planifier des **détours multi-étapes** autour d'obstacles purement dans l'espace latent (MPC par beam search avec *closed-set* latent) là où des politiques réactives/gloutonnes échouent à 0 %.
3. Détecter instantanément un **changement physique du monde** (déplacement d'un mur) par un **pic de surprise latente**, puis se ré-adapter en ligne en moins d'une seconde.

---

## 2. Protocole & Environnement
- **Machine :** MacBook Pro M5 Pro (24 Go RAM unifiée, PyTorch)
- **Module :** [`src/lazarus_cl/world_model_jepa.py`](../src/lazarus_cl/world_model_jepa.py) (`LatentWorldModelJEPA`, `GridWorldEnv`, `vicreg_regularization`)
- **Architecture :** `76 256` paramètres (`0,291 Mo` en FP32), `latent_dim=32`, `hidden_dim=128`, EMA `0,96`, entraînement par **rollout latent multi-pas (`H=5`)**.
- **Commande exécutée :**
  ```bash
  .venv/bin/python benchmarks/run_stage4_jepa_world_model.py
  .venv/bin/pytest -v
  ```
- **Données brutes :** [`benchmarks/results_exp006_stage4_jepa_world_model.json`](../benchmarks/results_exp006_stage4_jepa_world_model.json)

---

## 3. Résultats

### 3.1 Santé des Représentations (Anti-Collapse VICReg + EMA)
- **Temps d'entraînement Phase 1 (360 pas de rollout `H=5`) :** `1,28 s`
- **MSE de prédiction latente finale :** `0,0054`
- **Écart-type moyen par dimension latente :** `1,099` (min `1,0144` → `collapsed = false`)
- **Covariance hors-diagonale moyenne :** `0,33`

### 3.2 Planification avec Détour d'Obstacles (Phase 1 — 12 tâches transversales)

| Agent / Politique | Taux de succès (Phase 1) | Latence moyenne / épisode | Empreinte mémoire |
| :--- | :---: | :---: | :---: |
| Baseline Aléatoire | `0,0 %` (0/12) | — | — |
| Heuristique Gloutonne (Manhattan, sans modèle du monde) | `0,0 %` (0/12) | — | — |
| **`Lazarus-JEPA` (MPC Latent + Closed-Set)** | **`83,3 %` (10/12)** | **`14,58 ms`** | **`0,291 Mo`** |

### 3.3 Détection de Changement du Monde & Ré-adaptation en Ligne (Phase 2)
Déplacement de l'ouverture du mur de la ligne 4 vers la ligne 0 :
- **Surprise latente avant changement :** `0,00235`
- **Pic de surprise latente au changement :** **`1,20803`** (**×514** !)
- **Surprise latente après ré-adaptation (`0,92 s`) :** **`0,00491`** (`-99,6 %`)
- **Planification post-changement (6 tâches) :** Glouton **`0,0 %`** vs **`Lazarus-JEPA` `66,7 %` (4/6)**.

---

## 4. Analyse (Réussites, surprises et découvertes clés)
- **Découverte clé #1 — Rollout multi-pas obligatoire :** un prédicteur JEPA entraîné uniquement à 1 pas dérive hors-variété (*compounding error*) dès 5–6 pas d'imagination latente. Le passage à `train_rollout_step` (`H=5`, inspiré de TD-MPC2 / V-JEPA) a divisé l'erreur latente par 4 (`0,020 → 0,0054`) et rendu la planification stable.
- **Découverte clé #2 — *Closed-Set* latent dans le MPC :** sans déduplication des états latents déjà visités, le *beam search* oscille sur les cellules proches du mur. L'ajout d'un *closed-set* latent (distance MSE `< 0,04`) a fait bondir la réussite de `50 % → 83,3 %` tout en divisant la latence par 3,5 (`51,3 ms → 14,6 ms`).
- **Limite ouverte :** sur les plus longs détours (10–12 pas), une erreur résiduelle s'accumule encore au-delà de l'horizon d'entraînement (`H=5`), expliquant les `2/12` échecs restants. L'étape suivante naturelle consiste à coupler ce modèle du monde avec un SLM 7B/8B pour la décomposition hiérarchique en sous-objectifs (*SLM = sous-buts, JEPA = physique & sécurité*).

---

## 5. Conclusion
L'**Étape 4** de la feuille de route initiale est validée : Project Lazarus dispose désormais d'une brique fonctionnelle de **Modèle du Monde local JEPA** (< 0,3 Mo, planification latente en 15 ms, détection de dérive ×514, ré-adaptation en < 1 s), compatible avec la co-résidence aux côtés de Qwen 7B/8B sur MacBook Pro M5 Pro (≤ 16 Go RAM).
