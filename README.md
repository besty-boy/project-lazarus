# Project Lazarus — Mémoire Procédurale Modulaire (`LoRASkillBank`) pour Petits Modèles Locaux (≤ 16 Go RAM)

> **Thèse centrale ([`THESIS.md`](./THESIS.md)) :** *Une mémoire procédurale modulaire de `1–3 Mo` par compétence (`LoRASkillBank` en LoRA-FA orthonormé, indexée par surprise avec Ancre Zéro et `Pure-Recall Lock`), permet à un petit modèle de langage local (`7B–8B` 4-bit, `≤ 16 Go` RAM unifiée) d'accumuler, rappeler sans label de tâche et composer des compétences sans oubli catastrophique ni dérive du modèle général — là où le fine-tuning continu échoue.*

---

## Pourquoi cet angle ?

Les modèles de langage actuels sont puissants mais **statiques après entraînement** : tout ce qui sort de la fenêtre de contexte est oublié, tandis qu'un fine-tuning continu naïf détruit les compétences antérieures (*oubli catastrophique*) et fait dériver le modèle général.

De plus, l'apprentissage continu par utilisateur s'oppose frontalement au modèle économique du cloud (qui repose sur le *batching* massif de poids figés partagés), alors qu'un appareil local (`MacBook Pro M5 Pro`, `batch = 1`, `307 Go/s` de mémoire unifiée dédiée) peut modifier et commuter des adaptateurs en temps réel sans pénaliser personne.

**Structure du programme de recherche :**
- **Axe principal (Thèse active — `Exp #011+`) :** validation à l'échelle **7B–8B en Apple Silicon MLX (`≤ 16 Go`)** de [`LoRASkillBank`](./src/lazarus_cl/lora_skill_bank.py) (base $A$ orthonormée *Stiefel*, archivage FP16 de $B$ seul, rappel 1-shot *forward-only*, *Zero-Delta Anchor* et `Pure-Recall Lock`), sur règles contrôlées puis sur **benchmarks externes standards** (`Exp #012`).
- **Travaux préparatoires & prototypes d'isolation (`Exp #001–#010`) :** ablations contrôlées (`49K–76K` params sur CPU) ayant permis d'isoler chaque mécanisme et loi empirique avant le passage à l'échelle 7B.

**Règle éditoriale du dépôt :** toutes les affirmations sont appuyées par des scripts reproductibles, des données brutes JSON dans [`benchmarks/`](./benchmarks/) et une suite automatisée `pytest` (`27` tests, vérifiée par CI). Les échecs diagnostiques et limites ouvertes sont documentés au même titre que les gains.

---

## Résultats Clés Reproductibles (Expériences #001 – #015)

| Exp. | Sujet & Architecture | Cible / Taille | Résultat mesuré principal | Rapport & Données |
| :---: | :--- | :---: | :--- | :--- |
| **#001** | Ablation apprentissage continu (4 domaines séquentiels) | NanoLM PyTorch | **`100 %`** exactitude moyenne, **`BWT = +4,2 %`** *(vs `-100 %` en LoRA standard)* | [Rapport](./experiments/001-continual-learning-ablation.md) |
| **#002** | Auto-édition SEAL, anti-hallucination & *Stability Canary* | NanoLM PyTorch | `-93,6 %` de surprise, **rollback automatique 100 %** sur lot empoisonné | [Rapport](./experiments/002-autonomous-self-learning-canary.md) |
| **#003** | Boucle autonome `Problème → ID → Apprentissage → Solution` + S2→S0 | `LazarusMind` | `0 % → 100 %` (21/21 règles inédites), accélération **`×37 596`** en Système 0 | [Rapport](./experiments/003-autonomous-cognitive-loop.md) |
| **#004 & #007** | Passage à l'échelle 7B–8B (Colab T4 vs MacBook Pro M5 Pro MLX) | `Qwen2.5-7B` & `Qwen3-8B` 4-bit | **`58,9 tok/s`** (`97 ms` TTFT, pic Sommeil **`6,17 Go`** ≤ 16 Go), **4/4** code Python en `< 8,4 s`, **`97,5 %`** rétention multi-cycles | [Exp #004](./experiments/004-stage2-7b-8b-colab-vs-m5-pro.md) · [Exp #007](./experiments/007-stress-tests-and-failure-mode-fixes.md) |
| **#005** | Domaines flous (sans `assert`) & révision de croyances | `MultiCriteriaJudge` & `BeliefRevision` | **`100 %`** (6/6) sur scénarios ouverts ; **`100 %`** croyances erronées désapprises, **`100 %`** ancres préservées | [Rapport](./experiments/005-stage3-fuzzy-learning-and-belief-revision.md) |
| **#006** | Modèle du monde latent local (`JEPA` + VICReg + MPC) | `76K` params (`0,29 Mo`) | **`100 %`** (12/12) contournement d'obstacles *(vs `0 %` glouton)*, pic surprise **`×514`** au changement de mur | [Rapport](./experiments/006-stage4-local-jepa-world-model.md) |
| **#008** | Petit moteur continu (`v2`) sur règles OOD changeantes + 60 shifts | `66,7K` params (`0,255 Mo`) | **`71,4 %`** OOD Phase 1 *(vs `34,4 %` RAG figé & `37,0 %` TTT naïf)*, **`79,8 %`** moy. sur **60 shifts** *(vs `-26,8 pts` SGD naïf)* | [Rapport](./experiments/008-small-continual-reasoning-engine.md) |
| **#009** | **Lazarus v3** : Sonde mécaniste + Active Probing + `FastWeightSkillBank` (`33,3 Ko`/skill) | `65,4K` params (`0,249 Mo`) | **`AUROC 0,725`** OOD *zero-shot*, **4/4 rappels 1-shot (`+32,3 pts` Tour 1 / `+21,0 pts` AUC)**, transfert hybride **`+11,1 pts`**, **`58,01 %`** AUC arène 4-phases *(+5,5 pts vs v2)* | [Rapport](./experiments/009-lazarus-v3-novel-continual-mechanisms.md) |
| **#010** | **Lazarus v4** : Attention relationnelle *Slot-to-Slot* (fast `Q/V/FFN`) + calibration v3.2 | `49,1K` params (`0,188 Mo`) | **`-24,8 %` paramètres** vs v3, gain **`K=4 > K=1`** (`+4,73 pts` AUC 2-Hop OOD), `+1,74 pt` 1-Hop OOD (`-29,9 %` étapes), perte Tour 1 `0,00 pt` sur règle étrangère (`seuil 0,35`), `-38,6 %` ECE actif | [Rapport](./experiments/010-lazarus-v4-relational-slot-attention.md) |
| **#011** | **`LoRASkillBank` (LoRA-FA) sur Apple Silicon M5 Pro MLX** (`v1` `qv` vs `v2` `qvod` full-batch) | `Qwen2.5-7B` & `Qwen3-8B` 4-bit (`1,0–3,25 Mo`/skill) | Pic **`4,63–4,86 Go`** (`≤ 16 Go`), rappel 1-shot Step 0 en **`484 ms`** (**`66,7 %`** Exact / **`83,3 %`** Slot, NLL `0,158` vs `4,26` Flush-12), mélange Boltzmann **3/3** > skills seuls, **Zero-Anchor** bloque `+13,05 nats` de transfert négatif (`Canary Δ = 0,0000`) | [Rapport](./experiments/011-m5-pro-mlx-lora-skill-bank.md) |
| **#013** | **Ablations mécanistes 5 seeds (`H1–H4`)** : Stiefel vs Kaiming, Boltzmann `β`, Routage `K=4..32`, `Pure-Recall Lock` | PyTorch CPU (5 seeds) | **Stiefel > Kaiming** en régime compact (`CrossTerm=0,0000`, $\kappa=1,00$, `+2,7 pts` hybride) ; **`β=1,8`** (`42,3 %`, `+20,8 pts` vs seul) ; routage aveugle **`100 %` (`K=4`), `97,5 %` (`K=16`), `100 %` (`K=32` avec pré-filtre `×4,37`)** ; `Pure-Recall Lock` sauve **`+9,1` à `+9,9 pts`** | [Rapport](./experiments/013-lora-skill-bank-multi-seed-ablations.md) |
| **#012** | **Benchmark externe Standard CL (3 ordres + Kaiming, M5 Pro MLX)** : `DBpedia-14`, `Yelp`, `Yahoo`, `AG News` + `BoolQ` | `Qwen2.5-7B-4bit` (`1 200` tests + `240` Canary) | Routage bayésien unifié **`91,7 %` (`11/12`, `100 %` O1–O2, `75 %` O3)** *(vs `33,3 %` NLL seul)*, `AA = 83,9 %` *(Zero-Shot `78,1 %`, SeqLoRA `84,3 %` sur tâches disjointes)*, **Canary `BoolQ` `Δ = 0,0000` (`4/4` en `360–401 ms`)**, pic **`5,56 Go`** ; `Stiefel ≈ Kaiming` à 7B (`84,25 %` vs `84,50 %`) | [Rapport](./experiments/012-external-standard-cl-m5-pro.md) |
| **#014** | **Frontières théoriques & contrôles** : EVT `K=4..64` (5 seeds), Régime I + `H4` 7B, 4 Canaries OOD, contrôle sans instructions & `Q21` SPRM | CPU 5 seeds + `Qwen2.5-7B-4bit` MLX | **`100 %` rappel / `98,8 %` rejet alien à `K=64` (`×23,1`)** en Régime II et **`6,2 % → 82,5 %`** en Régime I ; **`4/4` Canaries OOD (`Δ=0`)** ; contrôle sans instructions `86,25 %` (`100 %` `BoolQ`) ; **falsifications honnêtes :** `50/50` hybride 7B = `0 %` Slot (`"ON/SHUNT"`), `SPRM` ne bat pas le plafond 2-Hop (`44,85 %`) | [Rapport](./experiments/014-bayesian-evt-scaling-frontiers-and-sprm.md) |
| **#015** | **Apprentissage continu à schémas conflictuels (`Régime I + II` unifié)** : 3 protocoles conflictuels + `yelp_json` + 4 OOD | `Qwen2.5-7B-4bit` MLX (`5,44 Go`) | **`LoRASkillBank` : `47,9 %` Exact / `64,6 %` Slot, `BWT = +0,0 pts`, `4/4` routages aveugles, `4/4` OOD `Δ = 0,0000`** vs **`SeqLoRA` : `31,9 %` / `38,1 %`, `BWT = -44,4 / -55,6 pts` et explosion OOD (`Math ×7,4`, `Python ×4,1`)** | [Rapport](./experiments/015-conflicting-schema-cl-m5-pro.md) |

---

## Limites Ouvertes Documentées

Pour situer honnêtement l'état actuel de la recherche :
- **Méta-entraînement bi-niveau à grande échelle :** le TTT naïf sans méta-apprentissage échoue (`Exp #008A`). Sur 7B–8B en MLX (`Exp #011`), l'accumulation full-batch sur `qvod` atteint `66,7 %` d'Exact Match (`100 %` sur `SLOT2`), mais reste sensible aux IDs collés (`SLOT1`) et demande encore un méta-post-entraînement léger (Colab) ou plus d'époques.
- **Règles multi-sauts strictement OOD (*pointer-chasing* modulaire) :** même avec l'attention relationnelle `v4` (`Exp #010A`), un réseau `49K` purement continu plafonne autour de `44–45 %` en 36 plateaux — d'où l'intérêt de l'hybridation avec des primitives symboliques vérifiées (Système 0).
- **Intuition interne OOD sans vérificateur :** la sonde mécaniste passe de `AUROC 0,63` à `0,725` (`ECE 0,09`), ce qui reste en dessous d'une calibration humaine (`> 0,85`) sur des tâches ouvertes.
- **Linéarité poids $\neq$ composition sémantique sur 7B (`Exp #014B`) :** si le mélange linéaire `50/50` abaisse nettement la NLL (`3,58 → 1,033`) comme *warm-start*, il échoue en génération gloutonne (`0 %` Slot, `"ON / SHUNT"`) lorsque deux adaptateurs écrivent sur les mêmes sorties → requiert un routage par token ou par couche (`Q22`). De plus, à 7B ($r \ll d$), `Stiefel` et `Kaiming` sont équivalents (`84,25 %` vs `84,50 %`).
- **Tâches disjointes douces vs schémas conflictuels & tailles d'échantillon :** sur 4 tâches NLP disjointes à faible LR (`Exp #012`), `SeqLoRA` oublie peu (`84,3 %`) grâce à l'orthogonalité naturelle émergente (`|cos| ≈ 0,046`), tandis que l'avantage massif de `LoRASkillBank` apparaît sur **schémas conflictuels (`Exp #015` : `BWT 0,0` vs `-44,4/-55,6 pts`, OOD `Δ = 0` vs `Math ×7,4`)** — qui reste à répliquer sur `n_eval ≥ 50` multi-seeds et sur `Qwen3-8B-4bit`.

---

## Environnement Matériel Cible

| Ressource | Rôle | Contrainte |
| :--- | :--- | :--- |
| **MacBook Pro M5 Pro (24 Go RAM unifiée)** | Inférence locale Apple MLX (`307 Go/s`, GPU Neural Accelerators), Sommeil QLoRA + `LoRASkillBank` | **Plafond strict : 16 Go** de mémoire unifiée active |
| **Google Colab GPU (L4 / T4 / A100)** | Méta-post-entraînement, distillation, validation croisée CUDA vs Apple Silicon | Utilisé ponctuellement hors inférence locale |
| **Linux x86_64 CPU (CI & ablations)** | Reproductibilité déterministe (`OMP_NUM_THREADS=1`), suite `pytest` | Aucune dépendance GPU requise |

---

## Architecture du Dépôt

```text
.
├── README.md                                  # Vue d'ensemble, thèse, résultats clés et reproductibilité
├── THESIS.md                                  # Thèse centrale falsifiable (H1–H4) & positionnement SOTA 2023–2026
├── LOG.md                                     # Journal chronologique (hypothèses, mesures, bugs corrigés)
├── LICENSE                                    # Licence MIT
├── .github/workflows/ci.yml                   # CI GitHub Actions (pytest sur PyTorch CPU)
├── paper/
│   ├── DRAFT_PAPER_LAZARUS_SKILLBANK.md       # Manuscrit de travail (structure article + tables Exp #011/#013/#012)
│   └── references.bib                         # Bibliographie BibTeX vérifiée (2022–2026)
├── papers/
│   ├── READING_LIST.md                        # Bibliographie structurée (2022–2026, 9 sections)
│   └── summaries/                             # Fiches de lecture synthétiques (dont SOTA LoRA CL 2023–2026)
├── notes/
│   ├── CONTINUAL_LEARNING_ARCHITECTURE.md     # Architecture Lazarus-CL (Éveil / Sommeil, budget RAM M5 Pro)
│   ├── AUTONOMOUS_AGI_LOOP.md                 # Boucle cognitive autonome (métacognition, self-play, S2→S1/S0)
│   ├── SSI_SMALL_REASONING_ENGINE_ANALYSIS.md # Audit épistémique & rétro-ingénierie d'un petit moteur continu
│   ├── GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md # Panorama mondial 2024–2026 (8 écoles) & angles morts
│   ├── POST_TRANSFORMER_ON_DEVICE_ARCHITECTURES.md    # Architectures post-Transformer, hybrides 3:1 & Q&R (≤ 16 Go)
│   ├── MAC_M5_PRO_GUIDE.md                    # Guide pratique Apple MLX sur MacBook Pro M5 Pro
│   ├── RESEARCH_QUESTIONS.md                  # Hypothèses falsifiables & verdicts (Q1–Q21)
│   └── GLOSSARY.md                            # Lexique technique ML / Continual Learning
├── experiments/                               # Rapports chiffrés détaillés (#001 à #013)
├── research/
│   └── agi-landscape-2026/                    # Veille stratégique AGI/LLM, labos, scaling & étude de cas Anthropic (fin 2026)
├── benchmarks/                                # Scripts reproductibles & résultats bruts JSON
├── notebooks/
│   └── colab_lazarus_autonomous_7b.ipynb      # Notebook GPU Google Colab (Qwen 7B/8B → Mac M5 Pro)
├── src/lazarus_cl/                            # Package Python (PyTorch + Apple MLX)
└── tests/                                     # Suite de tests unitaires automatisés (24 tests pytest)
```

---

## Démarrage Rapide & Reproductibilité

```bash
# 1. Sur n'importe quelle machine (Linux / macOS / CI) — Installation + Tests + Expériences :
pip install -e ".[torch,dev]"
OMP_NUM_THREADS=1 pytest -v

# Reproduire les expériences clés :
python3 benchmarks/run_continual_ablation.py                     # Exp #001 (BWT +4,2 %)
python3 benchmarks/run_autonomous_loop_eval.py                   # Exp #003 (Boucle autonome)
OMP_NUM_THREADS=1 python3 benchmarks/run_exp008_shifting_rules_arena.py  # Exp #008 (Lazarus v2, 60 shifts)
OMP_NUM_THREADS=1 python3 benchmarks/run_exp009_lazarus_v3_inventions.py # Exp #009 (Lazarus v3, SkillBank)
OMP_NUM_THREADS=1 python3 benchmarks/run_exp010_lazarus_v4_relational.py # Exp #010 (Lazarus v4, Relationnel)

# 2. Sur MacBook Pro M5 Pro (Apple Silicon MLX, plafond strict 16 Go) :
pip install -e ".[mac]"
python3 benchmarks/run_exp011_m5_pro_lora_skill_bank.py          # Exp #011 (LoRASkillBank 7B/8B MLX)
python3 benchmarks/run_exp012_external_standard_cl_mlx.py --order 1  # Exp #012 (Standard CL externe, 400 tests + Canary BoolQ)
lazarus-cl --backend mlx --model mlx-community/Qwen2.5-7B-Instruct-4bit --max-ram-gb 16.0
```

---

## Feuille de Route

- [x] **Étape 0 — Veille & État de l'art (2022–2026) :** SLMs, quantification, KV-cache, speculative decoding, test-time compute, continual learning (Titans, MIRAS, ATLAS, SEAL, SDFT, O-LoRA, Sleep, Transformer², CTM/CMM, Cartridges, Engram, Coconut, LFM2.5, ARC-AGI-3) et autonomie (AZR, R-Zero, TTT-E2E, In-Place TTT, TRM, PoT).
- [x] **Étape 1 — Prototype Lazarus-CL & LazarusMind ([Exp #001–#003](./experiments/001-continual-learning-ablation.md)) :** Cycle Éveil/Sommeil, boucle cognitive autonome, bac à sable Python, backend Apple MLX et notebook Colab 7B/8B.
- [x] **Étape 2 — Passage à l'échelle 7B–8B ([Exp #004](./experiments/004-stage2-7b-8b-colab-vs-m5-pro.md) & [Exp #007](./experiments/007-stress-tests-and-failure-mode-fixes.md)) :** Qwen2.5-7B & Qwen3-8B 4-bit sur M5 Pro MLX (`55–59 tok/s`, pic `6,17 Go`), `4/4` code Python autonome, `97,5 %` de rétention multi-cycles.
- [x] **Étape 3 — Domaines flous & révision de croyances ([Exp #005](./experiments/005-stage3-fuzzy-learning-and-belief-revision.md)) :** `MultiCriteriaJudge`, `ActiveInferencePlanner` et `BeliefRevisionEngine`.
- [x] **Étape 4 — Modèle du monde latent JEPA ([Exp #006](./experiments/006-stage4-local-jepa-world-model.md)) :** `LatentWorldModelJEPA` (`0,29 Mo`, VICReg + MPC latent + détection de changement de physique `×514`).
- [x] **Étape 5 — Lazarus v2 : Petit moteur de raisonnement continu ([Exp #008](./experiments/008-small-continual-reasoning-engine.md)) :** *In-Place TTT* bi-niveau, hystérésis 2-coups, rollback RW-TTT et survie de plasticité sur 60 changements séquentiels.
- [x] **Étape 6 — Lazarus v3 : 3 mécanismes originaux ([Exp #009](./experiments/009-lazarus-v3-novel-continual-mechanisms.md)) :** `MechanisticValueProbe`, expérimentation épistémique active, `FastWeightSkillBank` (`33,3 Ko`/skill) et arrêt adaptatif $O(1)$.
- [x] **Étape 7 — Lazarus v4 : Cœur relationnel *Slot-to-Slot* & portage MLX ([Exp #010](./experiments/010-lazarus-v4-relational-slot-attention.md)) :** `RelationalSlotReasoningEngine` (`0,188 Mo`, fast `Q/V/FFN`), calibration v3.2 validée et [`LoRASkillBank`](./src/lazarus_cl/lora_skill_bank.py) branché dans [`MLXLazarusAgent`](./src/lazarus_cl/mlx_backend.py).
- [x] **Étape 8 — Benchmark M5 Pro MLX `LoRASkillBank` (7B/8B) ([Exp #011](./experiments/011-m5-pro-mlx-lora-skill-bank.md)) :** Validation réelle sur `Qwen2.5-7B` & `Qwen3-8B` 4-bit (`4,63–4,86 Go`, `1,0–3,25 Mo`/skill FP16, rappel 1-shot `< 500 ms`, `Pure-Recall Lock`, mélange Boltzmann `3/3` et *Zero-Delta Anchor* `Canary Δ = 0,0000`).
- [x] **Étape 9 — Validation Externe Standard CL, Théorie Bayésienne/EVT & Schémas Conflictuels ([Exp #012](./experiments/012-external-standard-cl-m5-pro.md), [#014](./experiments/014-bayesian-evt-scaling-frontiers-and-sprm.md), [#015](./experiments/015-conflicting-schema-cl-m5-pro.md)) :** `3` ordres `Exp #012 v3` (`91,7 %` routage aveugle vs `33,3 %` NLL seul, `BoolQ Δ = 0`), EVT résolu à `K = 64` (`99,4 %` BalAcc), preuve conflit de schéma (`BWT 0,0` vs `-44,4 pts` `SeqLoRA`, `4/4` OOD protégés), et falsifications lucides (`H4` 7B, `Q21` SPRM).
- [ ] **Étape 10 — Consolidation Pré-Soumission & `Q22` :** réplication multi-seeds (`n_eval ≥ 50`) de `Exp #015`, `Exp #012 v3` sur `Qwen3-8B-4bit`, hash de commit dans les JSON, et exploration du routage par token/couche (`Q22`) pour la composition sémantique *zero-shot*.

---

## Suivi

L'historique chronologique complet (avancées, diagnostics Avant/Après et échecs instructifs) est consigné dans [LOG.md](./LOG.md).
