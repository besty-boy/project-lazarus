# Project Lazarus — Laboratoire de recherche vers une AGI locale (SLM autonome)

> **Rechercher, tester expérimentalement et mettre en place les briques d'une possible AGI locale sur matériel grand public (MacBook Pro M5 Pro 24 Go, plafond 16 Go) : un petit modèle capable d'apprendre par lui-même en continu (`Problème → Identification → Apprentissage → Solution`), sans cloud ni ré-entraînement géant.**

---

## Vision & Objectifs

Project Lazarus est un **carnet de recherche ouvert, rigoureux et expérimental** visant à explorer jusqu'où un petit modèle local peut approcher un apprentissage autonome digne d'un cerveau humain :

1. **Apprentissage en continu sans oubli catastrophique :** cycle bio-inspiré **Éveil / Sommeil** (mémoire rapide *Titans*, hippocampe épisodique, consolidation *O-LoRA + SDFT + Replay dynamique* et garde-fou *Stability Canary*).
2. **Boucle cognitive autonome (`Problème → Identification → Apprentissage → Solution`) :** métacognition architecturale, auto-curriculum *self-play* (AZR / R-Zero), vérification en bac à sable Python, et cristallisation **Système 2 → Système 1 & Système 0**.
3. **Efficacité physique & frontière de Pareto (≤ 16 Go RAM) :** mesurer **qualité**, **vitesse** (TTFT, TPS), **mémoire** et **énergie** (Watts / Joules par token) sur Apple Silicon (MLX) avec Google Colab (A100/L4) en appui pour les « Grands Sommeils » et entraînements lourds.
4. **Rigueur scientifique totale sur GitHub :** aucune *hype* — chaque papier, déduction, réussite, échec instructif et limite ouverte vers une vraie AGI locale (modèles du monde JEPA, domaines non vérifiables, révision de croyances) est documenté et reproductible.

---

## Environnement Matériel & Contraintes

| Ressource | Rôle dans le labo | Contrainte |
| :--- | :--- | :--- |
| **MacBook Pro M5 Pro (24 Go RAM unifiée)** | Inférence locale (Apple MLX), benchmarks, profiling énergétique, LoRA léger | **Plafond strict : 16 Go** de mémoire unifiée active (pour préserver la stabilité de macOS) |
| **Smartphone (cible Edge)** | Référence pour la catégorie ultra-compacte (0.5B – 4B paramètres) | Enveloppe mémoire ~2 à 6 Go, forte contrainte thermique/batterie |
| **Google Cloud / Colab (Google AI Pro)** | Entraînement plus lourd, distillation, comparaison GPU CUDA vs Apple Silicon UMA | Utilisé ponctuellement hors inférence locale |

---

## Architecture du Dépôt

```text
.
├── README.md                    # Vue d'ensemble et feuille de route
├── LOG.md                       # Journal chronologique (questions, avancées, échecs)
├── papers/
│   ├── READING_LIST.md          # Bibliographie structurée (arXiv)
│   └── summaries/               # Fiches de lecture synthétiques
├── notes/
│   ├── CONTINUAL_LEARNING_ARCHITECTURE.md       # Déduction architecturale Lazarus-CL (3 niveaux Éveil/Sommeil)
│   ├── AUTONOMOUS_AGI_LOOP.md                   # Boucle cognitive autonome & bilan AGI locale
│   ├── SSI_SMALL_REASONING_ENGINE_ANALYSIS.md   # Rétro-ingénierie scientifique : petit moteur de raisonnement continu (SSI / SOTA 2024–2026)
│   ├── GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md # Panorama mondial 2024–2026 (8 écoles) & angles morts → Inventions Lazarus v3
│   ├── MAC_M5_PRO_GUIDE.md                      # Guide pratique Apple MLX sur MacBook Pro M5 Pro
│   ├── RESEARCH_QUESTIONS.md                    # Hypothèses et questions scientifiques ouvertes (Q1–Q17)
│   └── GLOSSARY.md                              # Lexique vivant des concepts & termes ML appris
├── experiments/
│   ├── TEMPLATE.md                                    # Modèle de rapport d'expérience
│   ├── 001-continual-learning-ablation.md             # Ablation 4 domaines (BWT +4.2%)
│   ├── 002-autonomous-self-learning-canary.md         # Boucle autonome & anti-collapse
│   ├── 003-autonomous-cognitive-loop.md               # Boucle Problème→ID→Apprentissage→Solution
│   ├── 004-stage2-7b-8b-colab-vs-m5-pro.md            # Passage à l'échelle 7B/8B Colab vs M5 Pro MLX
│   ├── 005-stage3-fuzzy-learning-and-belief-revision.md # Juge flou, inférence active & révision de croyances
│   ├── 006-stage4-local-jepa-world-model.md           # Modèle du monde local JEPA & planification latente
│   ├── 007-stress-tests-and-failure-mode-fixes.md     # Campagne de stress-tests & correctifs Avant/Après
│   ├── 008-small-continual-reasoning-engine.md        # Petit moteur continu v2 (TTT bi-niveau, règles changeantes, plasticité 60 shifts)
│   └── 009-lazarus-v3-novel-continual-mechanisms.md   # Lazarus v3 : 3 inventions originales (sonde mécaniste, SkillBank 33 Ko, arrêt adaptatif)
├── benchmarks/                            # Scripts et résultats bruts (CSV/JSON)
├── notebooks/
│   └── colab_lazarus_autonomous_7b.ipynb  # Notebook GPU Google Colab (Qwen 7B/8B → Mac M5 Pro)
├── src/
│   └── lazarus_cl/                        # Moteur Lazarus-CL, LazarusMind, Lazarus v2 & Lazarus v3 (PyTorch + Apple MLX)
├── tests/                                 # Suite de tests automatisés (21 tests pytest)
└── models/                                # Poids locaux & mémoire épisodique (ignorés par Git)
```

---

## Démarrage rapide — Lazarus-CL & LazarusMind (Apprentissage Autonome)

Consultez l'architecture continue ([`notes/CONTINUAL_LEARNING_ARCHITECTURE.md`](./notes/CONTINUAL_LEARNING_ARCHITECTURE.md)), la déduction vers l'apprentissage autonome ([`notes/AUTONOMOUS_AGI_LOOP.md`](./notes/AUTONOMOUS_AGI_LOOP.md)), l'analyse des petits moteurs de raisonnement continus ([`notes/SSI_SMALL_REASONING_ENGINE_ANALYSIS.md`](./notes/SSI_SMALL_REASONING_ENGINE_ANALYSIS.md)), le panorama mondial 2024–2026 ([`notes/GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md`](./notes/GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md)) et le guide Mac M5 Pro ([`notes/MAC_M5_PRO_GUIDE.md`](./notes/MAC_M5_PRO_GUIDE.md)) :

```bash
# Sur MacBook Pro M5 Pro (24 Go RAM, plafond strict 16 Go) avec Apple MLX :
pip install -e ".[mac]"
lazarus-cl --backend mlx --model mlx-community/Qwen2.5-7B-Instruct-4bit --max-ram-gb 16.0

# Sur n'importe quelle machine (ablations PyTorch CPU + Exp #008 Lazarus v2 + Exp #009 Lazarus v3) :
pip install -e ".[torch,dev]"
python3 benchmarks/run_continual_ablation.py
python3 benchmarks/run_autonomous_loop_eval.py
OMP_NUM_THREADS=1 python3 benchmarks/run_exp008_shifting_rules_arena.py
OMP_NUM_THREADS=1 python3 benchmarks/run_exp009_lazarus_v3_inventions.py
OMP_NUM_THREADS=1 pytest -v
```

---

## Feuille de route vers une AGI Locale

- [x] **Étape 0 — Fondations & État de l'art (2023–2026) :** SLMs, quantification, KV-cache, speculative decoding, test-time compute, continual learning (Titans, MIRAS, ATLAS, SEAL, SDFT, O-LoRA, Nested Learning, Sleep, Transformer², CTM/CMM, Cartridges, Engram, Coconut, LFM2.5, ARC-AGI-3) et autonomie (AZR, R-Zero, TTT, Mirror, S2→S1/S0).
- [x] **Étape 1 — Prototype Lazarus-CL & LazarusMind (Expériences #001, #002, #003) :** Moteur 3 niveaux Éveil/Sommeil, boucle autonome `Problème → Identification → Apprentissage → Solution`, bac à sable Python, backend Apple MLX (≤ 16 Go) et notebook Colab GPU 7B/8B.
- [x] **Étape 2 — Passage à l'échelle 7B–8B (Colab T4 + Mac M5 Pro MLX, [Expérience #004](./experiments/004-stage2-7b-8b-colab-vs-m5-pro.md)) :** Qwen2.5-7B-4bit (`58,9 tok/s`, TTFT `97 ms`, pic Sommeil `6,16 Go`, ~12× plus rapide que T4) & Qwen3-8B-4bit (`55,5 tok/s`, pic `6,00 Go`, `96,3 %` de rétention multi-cycles), rollback Canary vérifié en conditions réelles.
- [x] **Étape 3 — Apprendre dans le flou ([Expérience #005](./experiments/005-stage3-fuzzy-learning-and-belief-revision.md)) :** Juge multi-critères + inférence active (`MultiCriteriaJudge`, `ActiveInferencePlanner` : `100 %` sur 6 scénarios ouverts) et moteur de **révision de croyances** (`BeliefRevisionEngine` : `100 %` d'erreurs ancrées désapprises, `100 %` de vérités corrigées acquises, `100 %` de rétention des ancres).
- [x] **Étape 4 — Modèle du Monde local (JEPA, [Expérience #006](./experiments/006-stage4-local-jepa-world-model.md)) :** `LatentWorldModelJEPA` (`76K` params / `0,29 Mo`, VICReg anti-collapse + rollout multi-pas + MPC latent *closed-set* : `83,3 %` sur détours d'obstacles vs `0 %` glouton, détection de changement du monde `×514` et ré-adaptation en `0,92 s`).
- [x] **Étape 5 (Lazarus v2) — Petit Moteur de Raisonnement Continu ([Expérience #008](./experiments/008-small-continual-reasoning-engine.md)) :** `SmallContinualReasoningEngine` (`66,7K` params / `0,255 Mo`, *In-Place TTT* méta-appris bi-niveau + hystérésis de surprise + critique $V_\phi$ + rollback *RW-TTT* + hygiène CBP) : **`71,4 %`** OOD Phase 1 (vs `34,4 %` RAG figé & `37,0 %` TTT naïf), **`87,5 %`** de détection de shifts (pic **×9,7**), récup. post-shift `26,6 % → 45,1 %`, et **`79,8 %`** de moyenne sur **60 changements séquentiels** (vs `-26,8 pts` d'effondrement en SGD continu naïf).
- [x] **Étape 6 (Lazarus v3) — 3 Inventions Originales au-delà du SOTA ([Expérience #009](./experiments/009-lazarus-v3-novel-continual-mechanisms.md)) :** `LazarusV3Engine` (`65,4K` params / `0,249 Mo`) unifiant `MechanisticValueProbe` (`AUROC 0,7248` *zero-shot* OOD, `ECE 0,0904`) + **Expérimentation Épistémique Active** (`68,1 %` vs `61,7 %` hasard), **`FastWeightSkillBank`** (`33,27 Ko`/compétence : **4/4 rappels 1-shot `+32,3 pts` Tour 1 / `+21,0 pts` AUC**, transfert hybride `+11,1 pts` AUC, zéro transfert négatif), et `SpectralStepGatedCore` + **Arrêt Adaptatif** (`-30 %` à `-37 %` d'étapes récursives sans perte) → **`58,01 %` d'AUC global** en arène 4-phases (**`+5,49 pts`** sur Lazarus v2, **`+11,30 pts`** sur RAG figé).

---

## Suivi

Toutes les avancées, impasses et découvertes sont consignées dans [LOG.md](./LOG.md).
