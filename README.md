# Project Lazarus — Laboratoire de recherche sur les petits LLMs locaux

> **Explorer jusqu'où peuvent aller les petits modèles de langage (SLMs) sur matériel grand public (Apple Silicon & mobile) en termes d'intelligence, de vitesse, de mémoire et d'économie énergétique.**

---

## Vision & Objectifs

Project Lazarus n'a pas pour but de recréer un modèle cloud géant en local. C'est un **carnet de recherche ouvert et pédagogique** visant à :

1. **Mesurer scientifiquement** les limites réelles des petits LLMs (0.5B à ~20B paramètres) sur un ordinateur portable et, par extension, sur smartphone.
2. **Cartographier la frontière de Pareto** entre **qualité**, **vitesse** (TTFT, TPS), **empreinte mémoire** et **consommation énergétique** (Watts / Joules par token).
3. **Tester les techniques modernes** qui permettent à de petits modèles de dépasser leur catégorie de poids : quantification agressive, compression du KV-cache, *speculative decoding*, *test-time compute* et fine-tuning spécialisé (LoRA / distillation).
4. **Documenter tout le parcours sur GitHub** : lectures de papiers, questions ouvertes, réussites, échecs et résultats bruts reproductibles.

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
│   ├── RESEARCH_QUESTIONS.md    # Hypothèses et questions scientifiques ouvertes
│   └── GLOSSARY.md              # Lexique vivant des concepts & termes ML appris
├── experiments/
│   └── TEMPLATE.md              # Modèle de rapport d'expérience
├── benchmarks/                  # Scripts et résultats de benchmarks (CSV/JSON)
├── src/                         # Code minimaliste (MLX / Python)
└── models/                      # Poids locaux (ignorés par Git)
```

---

## Feuille de route

- [x] **Étape 0 — Recherche & Fondations :** État de l'art, bibliographie arXiv, formulation des questions de recherche et mise en place du carnet de labo GitHub.
- [ ] **Étape 1 — Physique de l'inférence (Baseline) :** Setup MLX, mesure du Prefill (TTFT), Decode (TPS), bande passante mémoire et KV-cache sur 3 gabarits (smartphone ~1–3B, laptop ~7–9B, plafond ~14–20B).
- [ ] **Étape 2 — Frontière Qualité / Vitesse / Énergie :** Quantification (8/4/3/2-bit), évaluation de qualité (perplexité + mini-evals) et mesures énergétiques (`powermetrics` → Joules/token).
- [ ] **Étape 3 — Faire mieux avec moins :** *Speculative decoding*, *test-time compute* (*best-of-N*), et spécialisation via LoRA / distillation (MLX & Colab).
- [ ] **Étape 4 — Sous le capot :** Implémentation en MLX pur des briques fondamentales (Attention, RoPE, KV-cache, quantification) pour maîtriser la théorie et les mathématiques.

---

## Suivi

Toutes les avancées, impasses et découvertes sont consignées dans [LOG.md](./LOG.md).
