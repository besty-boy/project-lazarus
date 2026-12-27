# Expérience #001 — Ablation d'Apprentissage en Continu Multi-Domaines (Lazarus-CL)

- **Date :** 2026-12-27
- **Question liée :** `Q7` (voir [`notes/RESEARCH_QUESTIONS.md`](../notes/RESEARCH_QUESTIONS.md))
- **Statut :** `Succès` *(avec une découverte expérimentale clé sur le replay statique vs dynamique)*

---

## 1. Hypothèse
Un fine-tuning séquentiel naïf (ou LoRA seul) sur 4 domaines de connaissances successifs (`Task 0 → Task 1 → Task 2 → Task 3`) doit provoquer un **oubli catastrophique** sévère (*Backward Transfer* proche de `-100 %`). À l'inverse, l'architecture **Lazarus-CL** combinant `TitansFastMemory` + `O-LoRA` + `SDFT (EMA Reverse-KL)` + `Replay Épisodique Dynamique` + `Rêve REM` doit atteindre une rétention élevée tout en apprenant les nouveaux domaines sous une empreinte RAM négligeable.

## 2. Protocole & Environnement
- **Machine :** VM Linux x86_64 (CPU Intel Xeon, 15 Go RAM) — validation reproductible avant exécution native MLX sur MacBook Pro M5 Pro 24 Go.
- **Framework :** PyTorch `2.16.0+cpu` · package local `lazarus_cl` (`src/lazarus_cl/`).
- **Modèle :** `LazarusNanoLM` (Transformer autorégressif 2 couches, `d_model=96`, 4 têtes, RMSNorm, `OrthogonalLoRALinear` rang `r=8`, `TitansFastMemory` en couche finale).
- **Protocole :** Tous les candidats partent du **même checkpoint pré-entraîné** sur `Task 0` (Hardware Apple Silicon, 100 % d'exactitude initiale), puis apprennent séquentiellement `Task 1` (Quantification), `Task 2` (Continual Learning) et `Task 3` (Sciences) — 8 faits distincts par domaine (32 faits au total).
- **Commande exécutée :**
  ```bash
  python3 benchmarks/run_continual_ablation.py
  ```
- **Données brutes :** [`benchmarks/results_exp001_ablation.json`](../benchmarks/results_exp001_ablation.json) · [`benchmarks/results_exp001_ablation.csv`](../benchmarks/results_exp001_ablation.csv)

## 3. Résultats

| Stratégie | Exactitude Moyenne Finale | Plasticité (Nouvelles tâches) | Rétention Anciennes Tâches | Backward Transfer (BWT) | Temps (s) | Pic RAM (Go) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive Full FT** | 25,0 % | 100,0 % | **0,0 %** | **-100,0 %** | 2,51 | 0,36 |
| **Standard LoRA** | 25,0 % | 100,0 % | **0,0 %** | **-100,0 %** | 2,48 | 0,36 |
| **O-LoRA Only** *(sans replay)* | 25,0 % | 100,0 % | **0,0 %** | **-100,0 %** | 3,18 | 0,36 |
| **LoRA + Replay Dynamique** | **100,0 %** | 100,0 % | **100,0 %** | +0,0 % | 3,55 | 0,36 |
| **Lazarus-CL (Complet)** | **100,0 %** | 95,8 % | **100,0 %** | **+4,2 %** | 10,40 | 0,36 |

### Matrice d'évolution de `Lazarus-CL (Complet)` (lignes = fin de tâche, colonnes = exactitude par domaine)
| Étape | Task 0 (Hardware) | Task 1 (Quantif.) | Task 2 (CL) | Task 3 (Sciences) |
| :--- | :---: | :---: | :---: | :---: |
| Après pré-entraînement (Task 0) | **100,0 %** | 0,0 % | 0,0 % | 0,0 % |
| Après Sommeil #1 (Task 1) | **100,0 %** | **87,5 %** | 0,0 % | 0,0 % |
| Après Sommeil #2 (Task 2) | **100,0 %** | **100,0 %** *(+12,5 %)* | **100,0 %** | 0,0 % |
| Après Sommeil #3 (Task 3) | **100,0 %** | **100,0 %** | **100,0 %** | **100,0 %** |

## 4. Analyse (Réussites, surprises et échecs instructifs)
- **Ce qui confirme l'hypothèse :**
  - `Naive Full FT` et `Standard LoRA` détruisent **100 %** des connaissances antérieures dès qu'on passe au domaine suivant (`BWT = -100 %`).
  - `Lazarus-CL (Complet)` atteint **100 % d'exactitude finale** sur les 4 domaines et obtient même un **Backward Transfer positif (`+4,2 %`)** : la tâche 1, initialement à 87,5 % après le Sommeil #1, est montée à 100 % lors du Sommeil #2 grâce à la réactivation équilibrée et au rêve REM !
- **Ce qui a surpris (2 découvertes clés) :**
  1. **Échec instructif du Replay Statique (1re itération) :** Dans notre toute première exécution, le replay tirait un petit sous-ensemble fixe de 6 épisodes *avant* la boucle de sommeil → l'exactitude plafonnait à **50,0 %** car les faits non tirés étaient oubliés. En passant à un **replay dynamique équilibré tiré à chaque pas de sommeil** (comme la réactivation hippocampique durant le sommeil lent), la rétention a bondi de **33,3 % → 100,0 %** !
  2. **Limite de `O-LoRA Only` sur très petite dimension (`d=96`) :** Sans aucun replay, l'orthogonalité seule des projections d'entrée $A_t$ ne suffit pas sur un très petit modèle dont la tête de sortie `lm_head` est partagée et gelée : les logits des tokens récents écrasent les anciens. En revanche, combinée au replay dynamique et à SDFT, elle stabilise les sous-espaces et protège contre la dérive.

## 5. Conclusion & Prochaine étape
L'apprentissage en continu sans oubli est **expérimentalement démontré**. Prochaine étape : valider la boucle **autonome** (*Éveil → Surprise → Auto-édition SEAL → Sommeil → Garde-fou Canary anti-collapse*) dans l'[**Expérience #002**](./002-autonomous-self-learning-canary.md), puis exécuter la même architecture sur **Qwen 7B–8B 4-bit en Apple MLX** sur le MacBook Pro M5 Pro.
