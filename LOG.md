# Journal de Recherche — Project Lazarus

Suivi chronologique des lectures, questions, expériences, réussites et échecs.

---

## 2026-11-29 — Entrée #001 : Initialisation & Étape 0 (Recherche)

### Objectif
Poser les bases scientifiques et documentaires de **Project Lazarus** avant de lancer le moindre modèle, afin de partager un travail propre et reproductible sur GitHub.

### Ce qui a été fait
- Cadrage du projet : non pas remplacer les modèles cloud géants, mais étudier les limites réelles des petits LLMs locaux (performance, rapidité, mémoire, énergie) sur MacBook Pro M5 Pro (plafond 16 Go) et sur cible mobile (0.5B–4B), avec Colab (Google AI Pro) en appui pour les entraînements lourds.
- Mise en place de l'architecture du dépôt GitHub (`papers/`, `notes/`, `experiments/`, `benchmarks/`, `src/`, `models/`).
- Constitution de la première bibliographie arXiv dans [`papers/READING_LIST.md`](./papers/READING_LIST.md) couvrant 4 piliers : SLMs/Edge, Quantification & KV-Cache, *Speculative Decoding* & *Test-Time Compute*, Apple Silicon & énergie.
- Formulation des 6 premières questions de recherche dans [`notes/RESEARCH_QUESTIONS.md`](./notes/RESEARCH_QUESTIONS.md).

### Prochaines étapes
1. Lire et ficher les 2–3 premiers papiers clés (à commencer par **Lu et al. 2024** sur les SLMs et/ou **Leviathan et al.** sur le *speculative decoding*).
2. Pousser le dépôt initial sur GitHub.
3. Passer à l'**Étape 1** : setup MLX minimaliste et premier benchmark baseline.

---

## 2026-11-29 — Entrée #002 : Lecture #1 (SLM Survey) & Intuition Multi-Tokens

### Ce qui a été fait
- Création et publication du dépôt GitHub : `besty-boy/project-lazarus`.
- Étude du papier #1 : **Lu et al. (`arXiv:2409.15790`)** et rédaction de sa fiche dans [`papers/summaries/2409.15790-slm-survey.md`](./papers/summaries/2409.15790-slm-survey.md).

### Question clé soulevée pendant la lecture
- *« Puisque le decode ne génère qu'un token à la fois et sature la bande passante mémoire, pourrait-on générer plusieurs tokens à la fois ? »*
- Pistes identifiées : **Speculative Decoding** (draft + vérification parallèle), **Multi-Token Prediction (MTP / Medusa / EAGLE)**, et **LLMs à Diffusion**.

### Prochaine étape
- Étudier le papier #2 : **Leviathan et al. (`arXiv:2211.17192`) — *Fast Inference from Transformers via Speculative Decoding***.

---

## 2026-11-29 — Entrée #003 : Lecture #2 (Speculative Decoding)

### Ce qui a été fait
- Étude du papier #2 : **Leviathan et al. (`arXiv:2211.17192`)** et rédaction de sa fiche dans [`papers/summaries/2211.17192-speculative-decoding.md`](./papers/summaries/2211.17192-speculative-decoding.md).
- Compréhension du mécanisme d'acceptation/rejet garantissant zéro perte de qualité et de la formule d'accélération en fonction de $\alpha$ (taux d'acceptation) et $\gamma$ (longueur du brouillon).

### Prochaine étape
- Étudier le papier #3 : **Snell et al. (`arXiv:2408.03314`) — *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters***.

---

## 2026-11-29 — Entrée #004 : Lecture #3 (Test-Time Compute) & Fondations Pre-training / Post-training / RL

### Ce qui a été fait
- Étude du papier #3 : **Snell et al. (`arXiv:2408.03314`)** et rédaction de sa fiche dans [`papers/summaries/2408.03314-test-time-compute.md`](./papers/summaries/2408.03314-test-time-compute.md).
- Création du lexique vivant [`notes/GLOSSARY.md`](./notes/GLOSSARY.md) pour consigner chaque terme ML et chaque question éclaircie au fil de l'Étape 0.

### Question clé clarifiée pendant la séance
- *« Quelle est la différence entre pre-training, post-training et RL ? Le pre-training augmente-t-il le nombre de paramètres ? »*
- **Clarification retenue :** Le nombre de paramètres (ex. `3B` ou `100B`) est fixé dès l'architecture avant tout entraînement. Le **pre-training** remplit ces paramètres par compression statistique sur des milliards de tokens ; le **post-training (SFT + RL)** affine ensuite les poids existants pour guider le comportement et le raisonnement, sans changer la taille du modèle.

### Prochaine étape
- Poursuivre l'Étape 0 (prochain thème au choix : **Quantification** avec AWQ / BitNet 1.58-bit, ou **Apple Silicon & Énergie**).

---

## 2026-11-29 — Entrée #005 : Lecture #4 (AWQ) & Question « Quantifier + Post-trainer en boucle »

### Ce qui a été fait
- Étude du papier #4 : **Lin et al. (`arXiv:2306.00978`, AWQ)** et rédaction de sa fiche dans [`papers/summaries/2306.00978-awq.md`](./papers/summaries/2306.00978-awq.md).
- Ajout des nouveaux termes dans [`notes/GLOSSARY.md`](./notes/GLOSSARY.md) (*Activations*, *Jeu de calibration*, *PTQ vs QAT vs QLoRA*, *Oubli catastrophique*).

### Question clé explorée pendant la séance
- *« Et si on quantifie un modèle, qu'on lui refait un post-training, et ça en boucle ? »*
- **Ce qu'on retient :** Une seule passe (QAT ou QLoRA) fonctionne très bien pour récupérer la perte d'arrondi. En boucle répétée, on bute sur 3 murs : la limite physique de compression (théorie de l'information), l'impossibilité d'appliquer de petits pas de gradient directement sur des entiers `int4` (d'où les poids maîtres `FP16/32` en QAT), et le risque d'oubli catastrophique.

### Prochaine étape
- Étudier le papier #5 : **BitNet b1.58 (`arXiv:2402.17764`) — *The Era of 1-bit LLMs***.

---

## 2026-11-29 — Entrée #006 : Lecture #5 (BitNet b1.58)

### Ce qui a été fait
- Étude du papier #5 : **Ma et al. (`arXiv:2402.17764`, BitNet b1.58)** et rédaction de sa fiche dans [`papers/summaries/2402.17764-bitnet-158.md`](./papers/summaries/2402.17764-bitnet-158.md).
- Ajout de *Poids ternaires (1,58-bit)* et *Perplexité* dans [`notes/GLOSSARY.md`](./notes/GLOSSARY.md).

### Prochaine étape
- Étudier le papier #6 : **KIVI (`arXiv:2402.02750`) — *A Tuning-Free Asymmetric 2bit Quantization for KV Cache*** pour compléter la compréhension de la mémoire (poids + KV-cache).

---

## 2026-11-29 — Entrée #007 : Lecture #6 (KIVI — KV-Cache 2-bit)

### Ce qui a été fait
- Étude du papier #6 : **Liu et al. (`arXiv:2402.02750`, KIVI)** et rédaction de sa fiche dans [`papers/summaries/2402.02750-kivi.md`](./papers/summaries/2402.02750-kivi.md).
- Ajout de *Outliers* et *Batch Size* dans [`notes/GLOSSARY.md`](./notes/GLOSSARY.md).

### Prochaine étape
- Étudier le pilier **Apple Silicon, MLX & Énergie** : papier #7 (**Wayner Barrios, `arXiv:2601.19139`** — *Native LLM and MLLM Inference at Scale on Apple Silicon*).
