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

---

## 2026-12-27 — Entrée #008 : Recherche, Déduction & Implémentation d'un SLM à Apprentissage en Continu (`Lazarus-CL`)

### Objectif
Concevoir, justifier scientifiquement et implémenter un **petit modèle capable d'apprendre par lui-même en continu** tout en tournant confortablement sur **MacBook Pro M5 Pro 24 Go (plafond strict 16 Go)**.

### Ce qui a été fait
1. **Veille scientifique SOTA (2023–2026) & 5 nouvelles fiches de lecture** dans [`papers/summaries/`](./papers/summaries/) :
   - **O-LoRA (`arXiv:2310.14152`)** — apprentissage dans des sous-espaces bas-rang orthogonaux.
   - **Titans (`arXiv:2501.00663`)** — mémoire neuronale rapide mise à jour au *test-time* via surprise, momentum et oubli adaptatif.
   - **SEAL (`arXiv:2506.10943`)** — auto-édition (*self-edits*) permettant à un 7B de s'auto-enseigner mieux que des données GPT-4.1.
   - **SDFT (`arXiv:2601.19897`)** — auto-distillation *on-policy* (EMA Teacher + Reverse KL) qui élimine l'oubli catastrophique dès 7B paramètres.
   - **Nested Learning (`arXiv:2512.24695`) & Language Models Need Sleep (`arXiv:2606.03979`)** — mémoire multi-fréquence et cycle biologique **Éveil / Sommeil (NREM + Rêve REM)**.
   - Intégration des mesures officielles **Apple MLX sur M5** (307 Go/s sur M5 Pro, jusqu'à 4× d'accélération prefill/matmul via GPU Neural Accelerators).
2. **Déduction architecturale complète** dans [`notes/CONTINUAL_LEARNING_ARCHITECTURE.md`](./notes/CONTINUAL_LEARNING_ARCHITECTURE.md) :
   - Démonstration que **7B–8B 4-bit** (Qwen2.5-7B / Qwen3-8B) est le *sweet spot* exact sur M5 Pro 24 Go (~6,0 Go en Éveil, ~9,5 Go en Sommeil grâce à l'astuce **Base 4-bit gelée partagée** entre élève et enseignant EMA).
   - Ajout de `Q7` et `Q8` dans [`notes/RESEARCH_QUESTIONS.md`](./notes/RESEARCH_QUESTIONS.md) et du lexique Continual Learning dans [`notes/GLOSSARY.md`](./notes/GLOSSARY.md).
3. **Implémentation complète du moteur `src/lazarus_cl/` (double backend PyTorch + Apple MLX)** :
   - `TitansFastMemory`, `OrthogonalLoRALinear`, `EpisodicMemoryBuffer`, `SelfEditor` (SEAL + filtre d'ancrage), `SleepConsolidator` (O-LoRA + SDFT EMA + Replay dynamique + REM Dreaming + Stability Canary), `LazarusNanoLM`, `MLXLazarusAgent` (natif M5 Pro avec `MLXMemoryGuard` ≤ 16 Go), et CLI interactive `lazarus-cl`.
4. **Expériences chiffrées & reproductibles** :
   - [**Expérience #001**](./experiments/001-continual-learning-ablation.md) : sur 4 domaines séquentiels, `Naive Full FT` et `Standard LoRA` tombent à **25,0 %** (`BWT = -100 %`), tandis que **`Lazarus-CL` atteint 100,0 % d'exactitude moyenne finale avec un Backward Transfer positif (`+4,2 %`)** ! Découverte clé : le passage d'un replay statique à un **replay dynamique par pas de sommeil** a fait bondir la rétention de 33,3 % → 100,0 %.
   - [**Expérience #002**](./experiments/002-autonomous-self-learning-canary.md) : surprise `0,14` (connu) vs `9,53` (nouveau) → `-93,6 %` après Sommeil, **100 %** de rappel Q/R sans contexte, blocage d'une auto-édition hallucinée, et **rollback automatique** réussi face à un lot empoisonné (100 % de rétention préservée).
5. **Guide clé en main Mac M5 Pro** : [`notes/MAC_M5_PRO_GUIDE.md`](./notes/MAC_M5_PRO_GUIDE.md).

### Prochaine étape
- Lancer `lazarus-cl --backend mlx` directement sur le MacBook Pro M5 Pro 24 Go pour relever les métriques réelles (TPS, pic RAM MLX, Watts/Joules via `powermetrics`) sur Qwen2.5-7B-4bit / Qwen3-8B-4bit.

---

## 2026-12-27 — Entrée #009 : Vers l'Apprentissage Autonome (`Problème → Identification → Apprentissage → Solution` — `LazarusMind` v0.2)

### Objectif
Franchir l'étape suivante vers un apprentissage autonome proche du cerveau humain : permettre au petit modèle local non seulement d'absorber des faits donnés, mais d'**identifier lui-même ses lacunes** face à un problème inconnu, de **s'auto-enseigner** sans réponses humaines, puis de **cristalliser la solution** pour devenir instantanément plus compétent.

### Ce qui a été fait
1. **Nouvelle vague de veille scientifique (2024–2026) & 4 nouvelles fiches de lecture** :
   - **Absolute Zero (`arXiv:2505.03335`, NeurIPS 2025) & R-Zero (`arXiv:2508.05004`, ICLR 2026)** : auto-curriculum *self-play* sans aucune donnée humaine (un petit `Qwen3-4B` gagne `+6,49 pts` en maths seul).
   - **MIT Test-Time Training (`arXiv:2411.07279`) & TTT-Discover (`arXiv:2601.16175`, ICML 2026)** : un modèle **8B** atteint **53–61,9 % sur ARC** (niveau humain) en apprenant au moment du test.
   - **Mirror (`arXiv:2604.19809`), Limits of Metacognition (`arXiv:2609.34864`) & Active Inference (`arXiv:2608.19202`)** : preuve que la métacognition doit être **architecturale** (entropie + auto-cohérence + vérificateur), jamais purement verbale.
   - **Distilling System 2 → System 1 (`arXiv:2407.06023`), Program Distillation S2 → S0 (`arXiv:2611.19461`) & JevRSI (`arXiv:2611.22432`)** : *Think Once, Act Fast*.
2. **Déduction maître vers l'AGI locale** dans [`notes/AUTONOMOUS_AGI_LOOP.md`](./notes/AUTONOMOUS_AGI_LOOP.md) (analogie neuroscientifique cerveau humain ↔ `LazarusMind` + bilan lucide sur les verrous restants vers une vraie AGI, dont les modèles du monde JEPA).
3. **Implémentation des 3 nouveaux modules dans `src/lazarus_cl/`** :
   - [`metacognition.py`](./src/lazarus_cl/metacognition.py) (`MetacognitiveMonitor`, `GapDiagnosis`),
   - [`skill_library.py`](./src/lazarus_cl/skill_library.py) (`SkillLibrary` AST-sandboxée pour la cristallisation S2 → S0),
   - [`autonomous_mind.py`](./src/lazarus_cl/autonomous_mind.py) (`CurriculumProposer` + boucle complète `LazarusMind`).
4. **Validation chiffrée — [Expérience #003](./experiments/003-autonomous-cognitive-loop.md)** :
   - Baseline SLM statique : **0,0 %** (0/20) sur 4 familles de règles inconnues.
   - **`LazarusMind` :** **100,0 %** (21/21, dont un test rétroactif sans indice), `4/4` règles découvertes sans étiquettes de test, escalade Système 2 ramenée à **19 %** (1 seule fois par famille), accélération **×28 324** sur les instances suivantes (`442,6 ms` → `0,016 ms`), et **100 %** de rétention des ancres initiales !

### Prochaine étape
- Brancher la génération libre d'hypothèses Python par **Qwen3-8B-4bit / Qwen2.5-7B-4bit** en Apple MLX sur le MacBook Pro M5 Pro pour passer des règles arithmétiques à la découverte autonome de programmes et algorithmes réels.

---

## 2026-12-27 — Entrée #010 : Boucle Autonome Python Sandboxée + Notebook Google Colab 7B/8B (Duo Colab GPU ↔ Mac M5 Pro)

### Ce qui a été fait
1. **Exécuteur Python isolé & sécurisé (`src/lazarus_cl/python_sandbox.py`) :** validation AST (blocage des imports système, `open`/`exec`/`eval` et échappements dunder) + exécution dans un sous-processus isolé avec timeout strict.
2. **Résolveur Autonome de Code (`src/lazarus_cl/autonomous_coder.py`) :** boucle complète *Problème → Hypothèse → Test Sandbox → Lecture Traceback & Auto-Correction → Cristallisation `python_skills.json` (S0) + Capture `episodic_memory.json` (S1)*, branchée directement dans `MLXLazarusAgent` et la CLI (`/solve`).
3. **Notebook Google Colab clé en main (`notebooks/colab_lazarus_autonomous_7b.ipynb`) :** prêt pour les unités de calcul **Google AI Pro (GPU L4 / A100)** sur **Qwen2.5-7B-Instruct / Qwen3-8B** en 4-bit QLoRA, avec boucle autonome Python, Grand Sommeil **SDFT EMA + Replay + Stability Canary**, et export zip vers le MacBook Pro M5 Pro.
4. **Tests automatisés étendus (`12 passed`) :** sécurité sandbox, timeout boucle infinie, auto-correction multi-tentatives, cristallisation S0 et validation du notebook Colab.

---

## 2026-12-27 — Entrée #011 : Recadrage Officiel de Project Lazarus — Cap sur une AGI Locale

### Décision stratégique
Project Lazarus assume officiellement son étoile du Nord : **rechercher, tester expérimentalement et construire les briques d'une possible AGI locale** sur matériel grand public (MacBook Pro M5 Pro 24 Go, plafond 16 Go, avec Google Colab GPU en appui), en gardant une rigueur scientifique stricte sur les 4 verrous ouverts (apprentissage sans vérificateur formel, révision de croyances, efficacité en peu d'exemples, et modèle du monde latent type JEPA).

### Prochaine étape immédiate
- Commiter et pousser l'ensemble des recherches, expériences (#001–#003), moteur `lazarus_cl` et notebook Colab sur GitHub (`besty-boy/project-lazarus`), puis lancer l'**Étape 2** sur Google Colab (Qwen 7B/8B) et sur le MacBook Pro M5 Pro (MLX).

---

## 2026-12-27 — Entrée #012 : Premier passage à l'échelle 7B — Duel Google Colab (Tesla T4) vs MacBook Pro M5 Pro (Apple MLX)

### Objectif
Exécuter la boucle autonome complète (`Problème → Sandbox → Auto-Correction → Cristallisation S0 → Grand Sommeil 30 pas O-LoRA + SDFT EMA + Replay + Stability Canary`) sur un vrai **Qwen2.5-7B-Instruct 4-bit**, à la fois sur **Google Colab GPU** et en natif **Apple MLX** sur le **MacBook Pro M5 Pro (24 Go RAM, plafond strict 16 Go)**.

### Ce qui a été fait
1. **Re-validation locale M5 Pro** : suite `pytest` (`12/12 passed`), Expérience #001 (`Lazarus-CL Full = 100 %`, `BWT = +4,2 %`, `1,21 s`), Expérience #002 (`100 %` rappel & rollback Canary), Expérience #003 (`100 %` sur 21 problèmes, accélération `×37 596,8`).
2. **Run Google Colab GPU ([`colab_lazarus_autonomous_7b.ipynb`](./notebooks/colab_lazarus_autonomous_7b.ipynb))** sur **Tesla T4 (15 Go VRAM)** (fallback auto depuis A100), avec correctif `sys.path.insert(0, "/content/project-lazarus/src")` intégré au notebook :
   - **Boucle autonome (4 problèmes, `~126 s`) :** `3/4` réussis au 1er essai (`rle_encode` `12,6 s`, `merge_intervals` `18,4 s`, `longest_unique_substr` `11,2 s`), échec sur `eval_rpn` (`83,6 s`, 4 tentatives).
   - **Grand Sommeil 30 pas (`~120 s`) :** `ce 0,2438 → 0,0063`, `rev_kl 0,1536 → 0,0275`, **Canary `1,6808 → 1,2713` (`-0,4095`)** → consolidation acceptée, export `lazarus_m5_export.zip` (`37,68 Mo`).
3. **Run natif MacBook Pro M5 Pro Apple MLX ([`benchmarks/run_m5_pro_mlx_7b.py`](./benchmarks/run_m5_pro_mlx_7b.py), résultats dans [`benchmarks/results_exp004_m5_pro_mlx_7b.json`](./benchmarks/results_exp004_m5_pro_mlx_7b.json))** sur `mlx-community/Qwen2.5-7B-Instruct-4bit` :
   - **RAM unifiée Metal :** `3,99 Go` après chargement, `4,85 Go` pic en Éveil, **`6,10 Go` pic pendant le Sommeil** (plafond strict `16,0 Go` largement respecté).
   - **Éveil SEAL (`/teach`, `6,44 s`) :** surprise `4,2329`, ancrage `1,0` (`grounded = true`).
   - **Boucle autonome (4 problèmes, `48,35 s` — 2,6× plus rapide que T4) :** `3/4` réussis au 1er essai (`rle_encode` `6,86 s`, `merge_intervals` `6,89 s`, `longest_unique_substr` `6,83 s`), même échec sur `eval_rpn` (`27,77 s`, 4 tentatives).
   - **Grand Sommeil 30 pas (`9,88 s` — ~12× plus rapide que T4) :** `loss 5,1698 → 0,1339`, **Canary `1,9504 → 2,0375` (`+0,0871 < 0,25`)** → consolidation acceptée.

### Observation instructive (échec commun sur `eval_rpn`)
Sur les deux backends, `Qwen2.5-7B-Instruct` échoue de manière identique sur `eval_rpn` (`IndexError: pop from empty list` puis `ValueError` sur les essais 2–4) alors qu'il résout les 3 autres algorithmes du premier coup. C'est un cas d'école pour l'axe **auto-correction & métacognition** : lorsque le modèle s'enferme dans une mauvaise hypothèse de parsing (ex. nombres négatifs `'-11'`), le simple message d'exception ne suffit pas toujours à briser sa fixation — il faudra tester l'injection de l'entrée fautive exacte dans le feedback sandbox ou comparer avec `Qwen3-8B-4bit`.

---

## 2026-12-27 — Entrée #013 : Clôture Étape 2 (`Exp #004` : 7B vs 8B Multi-Cycles) & Réalisation Étape 3 (`Exp #005` : Flou & Révision de Croyances)

### Ce qui a été fait
1. **Clôture de l'Étape 2 ([Expérience #004](./experiments/004-stage2-7b-8b-colab-vs-m5-pro.md) & [`benchmarks/run_stage2_m5_pro_full.py`](./benchmarks/run_stage2_m5_pro_full.py)) :**
   - Amélioration du feedback de [`python_sandbox.py`](./src/lazarus_cl/python_sandbox.py) pour remonter l'assertion exacte qui échoue.
   - Benchmark Pareto + rétention sur **2 cycles Éveil/Sommeil** sur M5 Pro MLX :
     - **`Qwen2.5-7B-Instruct-4bit`** : TTFT `97,2 ms`, prefill `338,6 tok/s`, decode **`58,92 tok/s`**, pic RAM Sommeil `6,16 Go`. Rollback Canary automatique déclenché en réel au Cycle 2 (`1,38 → 2,00`), préservant **100 %** de la rétention du Cycle 1 (`3,895 → 3,895`).
     - **`Qwen3-8B-4bit`** : TTFT `590,1 ms`, decode **`55,48 tok/s`**, pic RAM Sommeil `6,00 Go`. Surprise Cycle 1 `-66,0 %` (`5,29 → 1,80`), **96,3 % du gain retenu** après le Sommeil 2 (`1,93`), Canary `2,28 → 1,06`. Découverte instructive : le mode `<think>` de Qwen3 sature `max_tokens=384` sur les tâches de code (`1/4` résolus).
2. **Réalisation & validation de l'Étape 3 ([Expérience #005](./experiments/005-stage3-fuzzy-learning-and-belief-revision.md) & [`benchmarks/run_stage3_fuzzy_and_belief_revision.py`](./benchmarks/run_stage3_fuzzy_and_belief_revision.py)) :**
   - Implémentation de [`fuzzy_judge.py`](./src/lazarus_cl/fuzzy_judge.py) (`MultiCriteriaJudge` 4 critères + `ActiveInferencePlanner` pour poser des questions ciblées face au flou) : **100 % (6/6)** de précision de décision.
   - Implémentation de [`belief_revision.py`](./src/lazarus_cl/belief_revision.py) (`BeliefRevisionEngine` : détection de contradictions, purge épisodique, désapprentissage contrastif borné par hinge + protection SDFT Reverse-KL sur ancres) : **100 %** des croyances erronées supprimées (`major planet` `0,18 → 2,51`, `8 gb` `0,19 → 5,04`), **100 %** des vérités corrigées acquises, **100 %** de rétention des ancres non liées, `0` épisode obsolète résiduel.
   - Suite de tests étendue à **14/14 tests verts** (`pytest -v`).

### Prochaine étape
- **Étape 4 — Modèle du Monde local (JEPA / multimodal léger)** : explorer le couplage d'un petit modèle du monde latent (~15M paramètres) avec le SLM 7B–8B pour planifier au-delà du texte pur.

---

## 2026-12-27 — Entrée #014 : Clôture Étape 4 (`Exp #006` — Modèle du Monde Local JEPA)

### Ce qui a été fait
1. **Implémentation du Modèle du Monde latent JEPA ([`src/lazarus_cl/world_model_jepa.py`](./src/lazarus_cl/world_model_jepa.py)) :**
   - Encodeur contexte + encodeur cible EMA + prédicteur latent résiduel conditionné par l'action + régularisation anti-collapse **VICReg** + entraînement par **rollout latent multi-pas** (`train_rollout_step`) + planification MPC par *beam search* avec *closed-set* latent (`plan_beam_mpc`).
   - Empreinte ultra-compacte : `76 256` paramètres (`0,291 Mo`), co-résidant sans effort avec Qwen 7B/8B sous le plafond de 16 Go du M5 Pro.
2. **Validation expérimentale ([Expérience #006](./experiments/006-stage4-local-jepa-world-model.md) & [`benchmarks/run_stage4_jepa_world_model.py`](./benchmarks/run_stage4_jepa_world_model.py)) :**
   - Anti-collapse validé (`mean_dim_std = 1,099`, `pred_mse = 0,0054`).
   - Planification avec contournement d'obstacles : **`83,3 %`** (10/12) en `14,58 ms`/épisode contre **`0,0 %`** pour les baselines aléatoire et gloutonne.
   - Changement de monde en cours de route (déplacement d'obstacle) : **pic de surprise latente ×514** (`0,00235 → 1,20803`), ré-adaptation en ligne en **`0,92 s`** (`-99,6 %` de surprise), récupération à **`66,7 %`** vs `0,0 %` glouton.
3. **Suite de tests complète :** **15/15 tests verts** (`pytest -v`).

### Bilan Feuille de Route v1
Les **5 étapes (Étapes 0 à 4)** de la feuille de route initiale de **Project Lazarus** sont désormais toutes implémentées, testées et documentées avec résultats reproductibles. La prochaine génération (v2) portera sur l'unification bout-en-bout **SLM 7B/8B MLX + Juge neuronal + Révision de croyances + Planificateur hiérarchique SLM↔JEPA** ainsi que le profiling énergétique `powermetrics`.

---

## 2026-12-27 — Entrée #015 : Campagne Chercheur de Stress-Tests & Correctifs Architecturaux (`Exp #007`)

### Objectif
Reproduire, diagnostiquer et corriger rigoureusement les 3 modes de défaillance identifiés en v1 (boucle CLI sans chat template + troncature `<think>` sur `Qwen3-8B`, fixation cognitive sur `eval_rpn`, dérive Canary au Cycle 2 sur `Qwen2.5-7B`, et horizon JEPA).

### Ce qui a été fait & mesuré ([Expérience #007](./experiments/007-stress-tests-and-failure-mode-fixes.md))
1. **Chat template natif + Anti-Fixation (`mlx_backend.py`, `cli.py`, `autonomous_coder.py`) :**
   - `Qwen2.5-7B-4bit` passe de `3/4` (`48,35 s`) à **`4/4` (100 %)** en **`8,35 s`** (**×5,8 plus rapide**).
   - `Qwen3-8B-4bit` passe de `1/4` (`119,8 s`) à **`4/4` (100 %)** en **`7,87 s`** (**×15,2 plus rapide**).
   - Chat CLI propre multi-tours + nouvelles commandes `/revise` et `/clear`.
2. **Replay équilibré 1:1 en Sommeil MLX (`lr=1e-4`, `sdft_lambda=0.35`) :**
   - `Qwen2.5-7B-4bit` passe d'un rollback Canary au Cycle 2 à une **consolidation acceptée** (`Canary 1,39 → 1,44`, `+0,049`) avec **97,5 %** de rétention du Cycle 1 (`6,17 Go` pic RAM).
   - `Qwen3-8B-4bit` montre une sensibilité LoRA supérieure au Cycle 2 (rollback protecteur conservant **100 %** du Cycle 1) → piste v2 : *lr* adaptatif décroissant par cycle.
3. **Ablation horizon JEPA (`H=5` vs `H=8`) :**
   - Détours Phase 1 : **`100,0 %` (12/12)** sur les deux horizons ; post-shift Phase 2 : **`83,3 %` (5/6)** ; `H=8` réduit encore `pred_mse` de **`-16,5 %`** (`0,00751 → 0,00627`).
4. **Documentation scientifique mise à jour :** [`notes/RESEARCH_QUESTIONS.md`](./notes/RESEARCH_QUESTIONS.md) enrichi avec les verdicts chiffrés de `Q1`, `Q7–Q10` et l'ajout de `Q11` et `Q12`. Suite de tests portée à **16/16 tests verts**.

---

## 2026-12-28 — Entrée #016 : Recherche Scientifique & Rétro-Ingénierie Hypothétique — Petit Moteur de Raisonnement Continu (Hypothèse SSI / État de l'Art 2024–2026)

### Objectif
Examiner avec rigueur scientifique (séparation stricte **faits vérifiés / rumeurs / mécanismes prouvés**) le narratif circulant autour d'un possible « petit moteur de raisonnement neural à apprentissage continu » attribué à **SSI / Ilya Sutskever** (notamment relayé par `@iruletheworldmo`), afin d'en extraire les **mécanismes mathématiques réels** issus de la littérature 2023–2026 et les briques concrètes à intégrer dans **Lazarus v2**.

### Ce qui a été fait
1. **Dossier de recherche complet dans [`notes/SSI_SMALL_REASONING_ENGINE_ANALYSIS.md`](./notes/SSI_SMALL_REASONING_ENGINE_ANALYSIS.md) :**
   - **Audit épistémique au 28 décembre 2026 :** distinction nette entre faits vérifiés (interview Dwarkesh nov. 2025 sur *Age of Research*, *jaggedness* et fonctions de valeur émotionnelles ; partenariat NVIDIA **Vera Rubin** du 27 juillet 2026 ; dépôts de marques USPTO de mai 2025 prolongés au 6 juillet 2027 sans produit public) et récits non vérifiés (`@iruletheworldmo`, historique *Strawberry*, rumeur d'août 2026 non advenue).
   - **Rétro-ingénierie mécaniste en 5 piliers :** (1) méta-apprentissage bi-niveau *End-to-End* (*inner/outer loop* TTT-E2E, *In-Place TTT*, hyperréseaux *Doc-to-LoRA*), (2) hiérarchie multi-échelles *Fast/Slow* + Sommeil, (3) **fonction de valeur interne** ($V_\phi$) & neuromodulation par surprise JEPA, (4) méta-curriculum procédural sur règles changeantes (*AdA / XLand* + *Policy of Thoughts* + profondeur récurrente *Huginn/TRM*), et (5) les **3 murs silencieux** (perte de plasticité à long terme, révision/empoisonnement des poids, dérive d'alignement sous poids mutables).
   - **Avantage système du *on-device* (`RW-TTT`, `arXiv:2605.28053`) :** explication physique de pourquoi les poids mutables par utilisateur brisent le *batched serving* cloud mais s'épanouissent naturellement en local (`batch = 1`), et résolution du paradoxe « petit modèle au déploiement vs gros calcul Vera Rubin au méta-entraînement ».
2. **3 nouvelles fiches de lecture SOTA (12 papiers 2023–2026) dans [`papers/summaries/`](./papers/summaries/) :**
   - [`2512.23675-ttt-e2e-inplace-ttt.md`](./papers/summaries/2512.23675-ttt-e2e-inplace-ttt.md) — **TTT-E2E (`2512.23675`)**, **In-Place TTT (`2604.06169`, ICLR 2026 Oral)**, **Doc-to-LoRA (`2602.15902`, Sakana AI)** & **RW-TTT (`2605.28053`)**.
   - [`2510.04871-trm-huginn-latent-reasoning.md`](./papers/summaries/2510.04871-trm-huginn-latent-reasoning.md) — **Huginn (`2502.05171`, 3,5B ≈ 50B)**, **HRM (`2506.21734`)**, **TRM (`2510.04871`, 7M → 45 % ARC-AGI-1)** & **Policy of Thoughts (`2601.20379`, 4B battant GPT-4o / Claude-Opus-4)**.
   - [`2606.24752-plasticity-loss-fast-slow.md`](./papers/summaries/2606.24752-plasticity-loss-fast-slow.md) — **Loss of Plasticity (*Nature* 2024 & `2606.24752`)**, **Learning, Fast and Slow (`2605.12484`, 3× *sample efficiency*, -70 % KL)** & **Adaptive Agent AdA (`2301.07608`)**.
3. **Mise à jour de la bibliographie, des hypothèses et du lexique :**
   - Section 7 ajoutée dans [`papers/READING_LIST.md`](./papers/READING_LIST.md).
   - Nouvelles questions de recherche **`Q13`** (adaptation en ligne sur jeu à règles changeantes) et **`Q14`** (perte de plasticité > 50 cycles & fonction de valeur interne $V_\phi$) ajoutées dans [`notes/RESEARCH_QUESTIONS.md`](./notes/RESEARCH_QUESTIONS.md).
   - 7 nouveaux concepts ajoutés dans [`notes/GLOSSARY.md`](./notes/GLOSSARY.md).

### Prochaine étape (Lazarus v2 — Expérience #008 proposée)
- Concevoir et exécuter **`Shifting-Rules OOD Arena` (Expérience #008)** : banc de test local de règles procédurales inédites qui mutent brusquement en plein épisode, afin de comparer empiriquement *In-Context seul* vs *TTT In-Place / LoRA transitoire* vs *Lazarus v2 (Surprise JEPA + TTT + Révision de croyances + Continual Backpropagation)*.

---

## 2026-12-28 — Entrée #017 : Implémentation & Validation du Petit Moteur de Raisonnement Continu (`Exp #008` — `Shifting-Rules OOD Arena`)

### Objectif
Passer de la théorie (Entrée #016) à la preuve expérimentale directe : implémenter un **petit moteur de raisonnement continu** qui apprend en temps réel, détecte des changements de règles non annoncés en plein jeu, se protège contre l'empoisonnement, et maintient sa plasticité sur 60 changements séquentiels — puis mesurer sans complaisance ce qui fonctionne vraiment et ce qui résiste encore.

### Ce qui a été implémenté & mesuré ([Expérience #008](./experiments/008-small-continual-reasoning-engine.md))
1. **Nouveau module [`src/lazarus_cl/continual_reasoning_engine.py`](./src/lazarus_cl/continual_reasoning_engine.py) (`66 729` params / `0,255 Mo` FP32) :**
   - `SmallContinualReasoningEngine` unifiant cœur récurrent latent ($K$ boucles, style Huginn/TRM), `InPlaceTTTLinear` (*fast weights* versionnés *RW-TTT* avec rollback atomique), `bilevel_meta_train_step` (méta-entraînement TTT-E2E de 2e ordre), porte de surprise à **hystérésis 2-coups**, critique de valeur interne $V_\phi(z)$ calibré en ligne, et `apply_plasticity_hygiene` (*Continual Backpropagation* + *Shrink-and-Perturb*).
   - Environnement procédural `ShiftingRulesArena` (160 règles d'entraînement, 12 règles OOD strictement retenues dont 6 familles totalement inédites) + `InContextFrozenBaseline` (contrôle Piège #1).
2. **Campagne complète [`benchmarks/run_exp008_shifting_rules_arena.py`](./benchmarks/run_exp008_shifting_rules_arena.py) ([résultats JSON](./benchmarks/results_exp008_shifting_rules_arena.json)) :**
   - **Exp 8A (Arène OOD à changements de règles non annoncés) :** `Static_Frozen` (`24,1 %`), `InContext_RAG_Frozen` (`39,2 %`), `StdPretrain_NaiveTTT` (`33,5 %` — prouve que le TTT sans méta-apprentissage échoue !) vs **`Lazarus_v2_K1_Hysteresis`** (**`71,4 %`** OOD Phase 1, **`66,7 %`** final global, **`57,3 %`** AUC, **`87,5 %`** de détection de shifts sur pic **×9,7**, récupération rapide 8 tours **`26,6 % → 45,1 %`**, `11,1 ms/tour` CPU).
   - **Exp 8B (Profondeur récurrente `K=1/2/4` à paramètres égaux) :** nuance honnête — `K=4` (2e ordre) double la latence (`22,8 ms`) et sur-conditionne les règles peu profondes (`60,2 %`), tandis que `K=1` (`66,7 %`, `11,9 ms`) et `K=4_FOMAML` (`66,7 %`, meilleure récup. post-shift `46,8 %`) dominent.
   - **Exp 8C (Critique de valeur interne $V_\phi$) :** la calibration en ligne découplée divise l'`ECE` par **2,6** (`0,289 → 0,110`) et monte l'`AUROC` à **`0,631`** (`2 304` prédictions OOD), tout en confirmant la difficulté d'une intuition OOD niveau humain (`> 0,85`).
   - **Exp 8D (Empoisonnement + Rollback RW-TTT sur 4 règles OOD) :** 12 plateaux inversés font chuter la précision de `53,3 % → 20,4 %` ; le Canary (`Δ = +2,17`) déclenche le rollback atomique et sauve **`+27,5 pts`** (`47,9 %`).
   - **Exp 8E (Stress-test de plasticité sur 60 changements séquentiels, `Q14`) :** reproduction directe de la *Loss of Plasticity* (*Nature* 2024) en SGD naïf (**`-26,8 pts`** : `75,3 % → 48,5 %`), contre **`79,8 %`** de moyenne (`80,0 % → 76,0 %`, **6,7× moins de chute**, rang effectif stable à 99,5 %) pour **`Lazarus v2` (Cœur lent protégé + *Fast Weights* + hygiène CBP douce)**.
3. **Tests & documentation mis à jour :** suite `pytest` portée à **`18/18` tests verts** (`18,3 s`), verdicts de `Q13` et `Q14` consignés dans [`notes/RESEARCH_QUESTIONS.md`](./notes/RESEARCH_QUESTIONS.md), et synthèse mise à jour dans [`notes/SSI_SMALL_REASONING_ENGINE_ANALYSIS.md`](./notes/SSI_SMALL_REASONING_ENGINE_ANALYSIS.md) et [`README.md`](./README.md).

### Prochaine étape
- Porter la porte de surprise à hystérésis 2-coups et le TTT *In-Place* / LoRA transitoire sur les SLMs **Qwen2.5-7B / Qwen3-8B en Apple MLX** (MacBook Pro M5 Pro ≤ 16 Go) et évaluer sur un jeu textuel/symbolique multi-tours à règles mutantes.

---

## 2026-12-28 — Entrée #018 : Panorama Mondial de la Recherche (2024–2026) — 8 Écoles Scientifiques & Identification des Angles Morts

### Objectif
Cartographier de façon exhaustive ce qui a déjà été accompli par les équipes scientifiques dans le monde entier (Google Research, Sakana AI, Stanford, MIT, Meta FAIR, DeepSeek, Liquid AI, Univ. Alberta / R. Sutton, ARC Prize…) vers un **petit moteur de raisonnement continu *on-device***, afin de repérer précisément **ce qui n'a PAS encore été fait** et concevoir les mécanismes originaux de **Lazarus v3**.

### Ce qui a été ajouté au dépôt
1. **Synthèse mondiale complète [`notes/GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md`](./notes/GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md) :**
   - Couverture des **8 écoles mondiales (2024–2026)** : (1) Google Research *Titans / ATLAS / MIRAS / HOPE / Sleep*, (2) Sakana AI *Transformer² (SVF) / CTM / CMM / Doc-to-LoRA*, (3) *TTT-E2E / In-Place TTT / PoT / SEAL / SDFT / RW-TTT*, (4) Stanford *Cartridges / ACCORDION / Still*, (5) *Coconut / Huginn / HRM / TRM / Early Exit*, (6) *DeepSeek Engram / Liquid LFM2.5 / BitNet*, (7) *Loss of Plasticity / CBP / Fast-and-Slow / ARC-AGI-3*, et (8) *Banques d'adaptateurs modulaires*.
   - **Matrice comparative & angles morts :** identifie 3 verrous non unifiés dans la littérature (auto-évaluation OOD sans surapprentissage + expérimentation active ; amnésie/écrasement des poids rapides au changement de régime ; paradoxe Profondeur–Conditionnement entre récursion latente et TTT).
2. **2 nouvelles fiches de lecture approfondies dans [`papers/summaries/`](./papers/summaries/) :**
   - [`2501.06252-sakana-transformer2-ctm-cmm.md`](./papers/summaries/2501.06252-sakana-transformer2-ctm-cmm.md) (*Transformer² SVF, Continuous Thought Machines & Continuous Memory Machines*).
   - [`2506.06266-cartridges-engram-coconut-lfm-arc3.md`](./papers/summaries/2506.06266-cartridges-engram-coconut-lfm-arc3.md) (*Cartridges / ACCORDION, DeepSeek Engram, Meta Coconut, Liquid LFM2.5 & ARC-AGI-3*).
3. **Bibliographie & Lexique mis à jour :** Section 8 ajoutée dans [`papers/READING_LIST.md`](./papers/READING_LIST.md) et 10 nouveaux concepts ajoutés dans [`notes/GLOSSARY.md`](./notes/GLOSSARY.md).

---

## 2026-12-28 — Entrée #019 : Invention, Implémentation & Validation de **Lazarus v3** (`Exp #009` — 3 Mécanismes Originaux)

### Objectif
Passer de la veille scientifique à l'**invention expérimentale** : implémenter et falsifier rigoureusement les **3 mécanismes originaux de Lazarus v3** ciblant les angles morts identifiés en Entrée #018 et Exp #008, en mesurant aussi bien les percées que les limites réelles.

### Ce qui a été inventé, implémenté & mesuré ([Expérience #009](./experiments/009-lazarus-v3-novel-continual-mechanisms.md))
1. **Nouveau moteur [`src/lazarus_cl/lazarus_v3_engine.py`](./src/lazarus_cl/lazarus_v3_engine.py) (`65 385` params / `0,249 Mo` FP32 — encore plus compact que v2 !) :**
   - **Invention #1 (`MechanisticValueProbe` `601` params + Expérimentation Épistémique Active) :** remplace le MLP sur $z$ brut par 11 signatures géométriques invariantes au domaine et pilote le choix actif des plateaux à tester.
   - **Invention #2 (`FastWeightSkillBank` `33,27 Ko`/compétence + Détection Bayésienne de Retour + Mélange de Boltzmann + Ancre vierge $\Delta W_0 = 0$ + Protection Post-Rappel) :** cristallise les poids rapides maîtrisés et les rappelle/compose sans aucun label de tâche.
   - **Invention #3 (`SpectralStepGatedCore` + `ValueGuidedAdaptiveHalting` $O(1)$ + `DeepTwoHopRuleArena`) :** amortissement $1/\sqrt{K}$, cap de Frobenius, portes $\gamma_k$ méta-apprises par étape, arrêt anticipé adaptatif et arène de règles profondes à 2 sauts (routage indirect de pointeurs).
2. **Campagne [`benchmarks/run_exp009_lazarus_v3_inventions.py`](./benchmarks/run_exp009_lazarus_v3_inventions.py) ([résultats JSON](./benchmarks/results_exp009_lazarus_v3_inventions.json)) :**
   - **Découverte clé Run 1 → Run 2 :** diagnostic d'un filtre gelant $\gamma_k$ (`"fast_" not in n`) et d'un écrasement post-rappel par 8 pas SGD boostés sur 2 plateaux (`46,9 % → 42,7 %`) ; l'ajout de la **protection post-rappel** (`1` pas doux `0,25× lr`) et de la **détection bayésienne de retour** a transformé les résultats.
   - **Exp 9A (Sonde Mécaniste + Expérimentation Active) :** **`AUROC = 0,7248`** *zero-shot* OOD (`+4,0 pts` vs `v2 V_phi`), **`ECE = 0,0904`** calibré (`-27,2 %`). En expérimentation active sur 12 règles OOD, **`Lazarus_v3_Active_Epistemic`** atteint **`58,11 %` d'AUC** et **`68,10 %`** final (**`+6,38 pts`** vs hasard `61,72 %`, tandis que l'entropie softmax naïve échoue sous le hasard à `54,03 %` d'AUC).
   - **Exp 9B (`FastWeightSkillBank`, `33,27 Ko`/skill) :** **4/4 (100 %) de rappels 1-shot** sur retour `A` (**`+32,29 pts` dès le Tour 1**, **`+21,04 pts` d'AUC** `42,3 % → 63,3 %`), **`+14,59 pts` Tour 1 / `+11,07 pts` d'AUC** sur règle mutée hybride `A'` jamais vue, et **`+2,35 pts` d'AUC** (zéro transfert négatif net) sur règle orthogonale `D`.
   - **Exp 9C (Profondeur 1-Hop vs Deep 2-Hop) :** portes méta-apprises différenciées (`[0,448..0,792]` 1-Hop vs `[0,401..0,765]` 2-Hop), arrêt adaptatif économisant **`-30,1 %` d'étapes sur 1-Hop** (`2,796`) et **`-23,9 %` sur 2-Hop** (`3,043`) sans perte de précision. *Limite ouverte lucide :* plafond `~42,4 %` pour tous les moteurs MLP-récurrents `65K` sur 2-Hop strictement OOD → nécessite une attention relationnelle inter-emplacements en v4.
   - **Exp 9D (Arène Unifiée 4-Phases `A → B → A → A'`) :** **`Lazarus_v3_Full`** atteint **`58,01 %` d'AUC global** (**`+5,49 pts`** sur `Lazarus_v2_Full` `52,52 %`, **`+11,30 pts`** sur `InContext_RAG_Frozen` `46,71 %`), **`62,50 %`** sur le retour Phase 3 (`+19,01 pts` vs v2), et **`2,515` étapes moyennes** (`-37,1 %` vs $K=4$) avec `4` compétences archivées (`133 Ko`).
3. **Tests & documentation complets :** suite `pytest` portée à **`21/21` tests verts** (`20,4 s`), verdicts `Q15`, `Q16`, `Q17` consignés dans [`notes/RESEARCH_QUESTIONS.md`](./notes/RESEARCH_QUESTIONS.md) et [`README.md`](./README.md) mis à jour.

### Prochaine étape (Lazarus v4 / Apple MLX M5 Pro)
- Porter **`FastWeightSkillBank`** (banque de LoRA transitoires ~4–8 Mo/compétence + sélection bayésienne/Boltzmann + protection post-rappel) directement sur **Qwen2.5-7B-4bit / Qwen3-8B-4bit en Apple MLX** (MacBook Pro M5 Pro ≤ 16 Go), et explorer l'attention relationnelle (*slot-to-slot*) pour franchir le plafond 2-Hop OOD.

---

## 2026-12-29 — Entrée #020 : Audit Public du Dépôt, **Lazarus v4** (Attention Relationnelle *Slot-to-Slot*, `Exp #010`) & `LoRASkillBank` prêt pour Mac M5 Pro

### Objectif
1. Auditer et nettoyer le dépôt public pour un partage crédible (chercheurs de labo, écoles tech, ingénieurs) : supprimer toute trace locale, ajouter licence et CI, et adopter une présentation sobre orientée preuves.
2. Implémenter et évaluer **Lazarus v4** ([`lazarus_v4_relational.py`](./src/lazarus_cl/lazarus_v4_relational.py)) sur le plafond 2-Hop OOD identifié en Exp #009C, valider les 2 correctifs de calibration v3.2, et brancher [`LoRASkillBank`](./src/lazarus_cl/lora_skill_bank.py) dans le backend Apple MLX en attendant les tests sur MacBook Pro M5 Pro.

### Ce qui a été fait & mesuré
1. **Audit & mise au propre du dépôt public :**
   - Suppression du lien local `file:///...` qui subsistait dans [`2611.19461-system2-to-system1-0.md`](./papers/summaries/2611.19461-system2-to-system1-0.md) → **`0` lien cassé** sur l'ensemble du dépôt.
   - Ajout de [`LICENSE`](./LICENSE) (MIT), passage de [`pyproject.toml`](./pyproject.toml) en `v0.4.0`, création de la **CI GitHub Actions** ([`.github/workflows/ci.yml`](./.github/workflows/ci.yml)) exécutant `pytest -v` à chaque push, ton assagi dans [`009-lazarus-v3-novel-continual-mechanisms.md`](./experiments/009-lazarus-v3-novel-continual-mechanisms.md), et refonte complète du [`README.md`](./README.md) (titre scientifique sobre sans *hype*, tableau synthétique `#001–#010` lisible en 20 s, section explicite *Limites ouvertes*).
2. **Lazarus v4 (`RelationalSlotReasoningEngine`, `49 145` params = `0,188 Mo` FP32 — `-24,8 %` vs v3) & [Expérience #010](./experiments/010-lazarus-v4-relational-slot-attention.md) :**
   - **Exp 10A (Deep 2-Hop OOD, 12 règles inédites) :** à `-24,8 %` de paramètres, `v4` dépasse `v3 MLP` en AUC (**`40,20 %`** vs `38,52 %`, `+1,68 pt`) et démontre un gain net de profondeur **`K=4 > K=1`** (**`+4,73 pts`** d'AUC en FOMAML ; **`+6,77 pts`** en 2e ordre : `38,72 % → 45,49 %`), tout en documentant honnêtement le plafond `~44–45 %` en *pointer-chasing* modulaire purement neuronal.
   - **Exp 10B (1-Hop OOD) :** `v4 + AdaptiveHalting` atteint **`62,50 %`** (`+1,74 pt` vs `v3` `60,76 %`) avec **`-29,9 %` d'étapes récursives** (`2,804`).
   - **Exp 10C.1 (Seuil d'ancre vierge `0,35` vs `0,08`) :** élimine totalement la perte Tour 1 sur règle orthogonale `alien_D` (`0,00 pt` / `+1,15 pt` AUC) tout en améliorant `return_A` (`+13,65 pts` AUC) et `hybrid_A'` (`+18,49 pts` AUC).
   - **Exp 10C.2 (Calibration en ligne en mode actif unifié) :** réduit l'`ECE` OOD de **`-38,6 %`** (`0,2936 → 0,1802`) et fait progresser le retour Phase 3 de `+3,90 pts` (`46,17 % → 50,07 %`).
3. **Préparation Apple Silicon M5 Pro (`LoRASkillBank`) :**
   - Création de [`src/lazarus_cl/lora_skill_bank.py`](./src/lazarus_cl/lora_skill_bank.py) (mélange de Boltzmann, ancre vierge `0,35`, détection bayésienne de shift, protection post-rappel et sauvegarde FP16 `.npz`) et intégration dans [`MLXLazarusAgent`](./src/lazarus_cl/mlx_backend.py) (`crystallize_lora_skill` / `recall_lora_skill`).
   - Suite de tests portée à **`23/23` tests `pytest` verts**, et question `Q18` consignée dans [`notes/RESEARCH_QUESTIONS.md`](./notes/RESEARCH_QUESTIONS.md).

### Prochaine étape (dès réception du MacBook Pro M5 Pro)
- Exécuter le premier benchmark réel de **`LoRASkillBank`** sur `Qwen2.5-7B-4bit` / `Qwen3-8B-4bit` en Apple MLX (`≤ 16 Go`) et profiler la consommation énergétique (`powermetrics`).

---

## 2026-12-29 — Entrée #021 : Premier Benchmark Réel Apple Silicon M5 Pro de `LoRASkillBank` (`Exp #011` — `Qwen2.5-7B` & `Qwen3-8B` 4-bit)

### Objectif
Valider sur matériel réel (MacBook Pro M5 Pro 24 Go, Apple MLX, plafond strict `≤ 16 Go`) le portage de `LoRASkillBank` en **LoRA-FA** (`lora_a` gelée, `lora_b` seul entraîné et archivé en FP16) sur 5 régimes symboliques cachés partageant le même prompt neutre (`alpha`, `beta`, `gamma`, hybride `A+B`, alien `cobalt`).

### Ce qui a été implémenté, mesuré & corrigé ([Expérience #011](./experiments/011-m5-pro-mlx-lora-skill-bank.md))
1. **Back-end MLX LoRA-FA (`mlx_backend.py`) & script reproductible (`benchmarks/run_exp011_m5_pro_lora_skill_bank.py`) :**
   - Ajout de `compute_completion_surprise` (NLL masquée sur la complétion uniquement), `reset_active_lora(keep_a_basis=True)`, `fast_ttt_adapt` (accumulation de gradient full-batch, décroissance cosinus, early stopping), et `target_modules` configurable (`q_proj`, `v_proj`, `o_proj`, `mlp.down_proj`).
2. **Campagne réelle M5 Pro (3 runs JSON complets sur `main`) :**
   - **`v1` (`Qwen2.5-7B`, `qv`, `27×1` séquentiel, `54 s`, `4,558 Go`, `1,00 Mo`/skill) :** démontre le rappel 1-shot (`0,3359` vs `3,6283` Flush-12 en `441 ms`), la protection post-rappel (`16,7 % → 33,3 %` vs `0,0 %` non protégé), le mélange Boltzmann (`2,252` < Alpha/Beta) et le *Zero-Delta Anchor* (`Canary Δ = 0,0000`), tout en diagnostiquant un biais de récence dû à l'ordre non mélangé `batch=1`.
   - **`v2` (`Qwen2.5-7B` & `Qwen3-8B`, `qvod`, `18` époques full-batch, `1m30–1m32`, `4,627–4,859 Go`, `2,75–3,25 Mo`/skill) :** l'Exact Match de `protocol_alpha` (7B) quadruple (**`16,7 % → 66,7 %`**, `Slot 83,3 %`, `SLOT2 = 100 %`, NLL `0,1578`), rappelé au Step 0 en `484 ms` (vs `4,262` Flush-12). Le mélange linéaire Boltzmann bat `Alpha` et `Beta` seuls dès le Step 0 sur **3/3 runs**, et le *Zero-Delta Anchor* bloque `+13,05 nats` de transfert négatif sur `alien_cobalt` avec `Canary Δ = 0,0000`.
3. **Découverte empirique & correctif intégré (`Pure-Recall Lock`) :**
   - En `qvod` (`lr=2e-3`), le TTT 2-shot non protégé fait dégénérer le modèle (`"VORTEXTEXTEXT..."` sur 7B, `"/ / / / / /"` sur 8B), et même 1 pas à `0,25×` abîme un skill déjà maîtrisé (`selected_loss = 0,0777`). Mise à jour de `post_recall_schedule` dans [`lora_skill_bank.py`](./src/lazarus_cl/lora_skill_bank.py) : **`0` pas (`Pure-Recall Lock`)** si `selected_loss < 0,25`, `1` pas @ `0,15×` entre `0,25` et `0,70`.
4. **Documentation & tests :** rédaction de [`experiments/011-m5-pro-mlx-lora-skill-bank.md`](./experiments/011-m5-pro-mlx-lora-skill-bank.md), ajout de `Q19` dans [`notes/RESEARCH_QUESTIONS.md`](./notes/RESEARCH_QUESTIONS.md), mise à jour de [`README.md`](./README.md) et tests unitaires vérifiés (`23/23` verts).

### Prochaine étape (au retour)
- Optionnel : run de confirmation `--epochs 30` sur `Qwen2.5-7B` avec le nouveau `Pure-Recall Lock`, température Boltzmann adaptative sur `hybrid_ab`, et profiling énergétique `powermetrics` sur M5 Pro.

---

## 2026-12-29 — Entrée #022 : Veille & Questions-Réponses — Architectures Post-Transformer & Poids Rapides Natifs *On-Device*

### Objectif
Évaluer scientifiquement (au-delà du bruit viral sur la « fin du scaling ») les architectures **non-Transformer et hybrides 2025–2026** compatibles avec un budget local `≤ 16 Go` sur Apple Silicon, et structurer un jeu de **questions-réponses sourcées** pour arbitrer la suite (`Exp #012`).

### Ce qui a été ajouté au dépôt
1. **Nouvelle note de recherche & Q&R [`notes/POST_TRANSFORMER_ON_DEVICE_ARCHITECTURES.md`](./notes/POST_TRANSFORMER_ON_DEVICE_ARCHITECTURES.md) :**
   - Audit épistémique à fin déc. 2026 + matrice comparative de 5 familles architecturales sous contrainte Apple MLX `≤ 16 Go`.
   - Analyse des 4 percées vérifiées : **Gated DeltaNet / hybrides `3:1` à `7:1`** (`2412.06464`, `2502.10297`, `2507.16577`, `2504.03624`, `Qwen3-Next`, avec noyau Metal natif `mlx.core.fast.gated_delta_update`), **Fast Weight Attention & LaCT / Elastic TTT** (`2505.23884`, `2604.07350`, `2608.27763`, `2610.05484`), **Denoising Recursion Models (`DRM/SPRM`)** (`2604.18839`) et **LeWorldModel JEPA `15M`** (`2603.19312`).
   - **8 Questions-Réponses sourcées (`Q-A1` à `Q-A8`)** débouchant sur **3 candidats falsifiables pour `Exp #012`** (`#012A` couche *Gated Delta-Rule* native vs `v4`, `#012B` *SPRM* sur le plafond 2-Hop OOD, `#012C` benchmark M5 Pro MLX d'un backbone hybride *Gated DeltaNet* + `LoRASkillBank`).
2. **Bibliographie & hypothèses mises à jour :** Section 9 ajoutée dans [`papers/READING_LIST.md`](./papers/READING_LIST.md), nouvelles questions **`Q20`** et **`Q21`** dans [`notes/RESEARCH_QUESTIONS.md`](./notes/RESEARCH_QUESTIONS.md), et arborescence mise à jour dans [`README.md`](./README.md).

---

## 2026-12-29 (Nuit) — Entrée #023 : Recentrage sur `THESIS.md`, Ablations 5 Seeds (`Exp #013`), Préparation Externe (`Exp #012`) & Brouillon d'Article (`paper/`)

### Objectif
Suite à un retour critique externe exigeant, transformer Project Lazarus en programme de recherche resserré autour d'une **unique thèse falsifiable (`THESIS.md`, `H1–H4`)**, préparer le benchmark externe standard multi-ordres pour le MacBook Pro M5 Pro (`Exp #012`), exécuter les ablations mécanistes multi-seeds sur CPU (`Exp #013`) pour trancher les choix algorithmiques, et rédiger la structure complète de notre propre article scientifique (`paper/`).

### Ce qui a été produit & validé
1. **Thèse falsifiable & Positionnement SOTA 2023–2026 :**
   - Création de [`THESIS.md`](./THESIS.md) (`H1–H4` pré-enregistrées avant `Exp #012`), fiche SOTA [`2026-lora-continual-learning-sota-positioning.md`](./papers/summaries/2026-lora-continual-learning-sota-positioning.md) et bibliographie vérifiée [`paper/references.bib`](./paper/references.bib) (*LoRA-FA*, *O-LoRA*, *TRACE*, *LoRAHub*, *PHATGOOSE*, *Arrow*, *SLAO ICLR 2026*, *SLoRA ACL 2026*, *CoDe-LoRA EMNLP 2026*, *SOAR Oct. 2026*, *Elastic TTT*, *RePro*, *RW-TTT*).
2. **Ablations Mécanistes 5 Seeds ([`Exp #013`](./experiments/013-lora-skill-bank-multi-seed-ablations.md), [`results_exp013_lora_skill_bank_ablations.json`](./benchmarks/results_exp013_lora_skill_bank_ablations.json)) :**
   - **Exp #013A (`H4`) :** `lora_fa_stiefel` ($A^\top A = I_r$, $\kappa = 1,00$, `CrossTerm = 0,0000`) bat `lora_fa_kaiming` sur 100 % des métriques (`+2,7 pts` Exact hybride `49,8 %` vs `47,1 %`, perte `0,746` vs `0,809`) et égale presque `unfrozen_lora_ab` (`50,6 %`, `CrossTerm = 5,69`) à **moitié RAM/stockage**.
   - **Exp #013B (Pondération hybride asymétrique) :** `boltzmann_b1.8` gagne nettement (`42,3 % ± 2,1 %`, `+20,8 pts` vs seul, `+3,9 pts` vs `β=4,5`) → nouveau défaut de [`LoRASkillBank`](./src/lazarus_cl/lora_skill_bank.py).
   - **Exp #013C (`H1/H2` Passage à l'échelle `K=4..32`) :** routage aveugle `100 %` (`K=4`), `97,5 %` (`K=8,16`), `95,0 %` (`K=32`) avec `n_probe=4` ; ajout du **pré-filtrage 2-étages par prototypes (`top_m=4`)** donnant **`100 %` à `K=32`** et **`×4,37`** d'accélération (intégré dans `LoRASkillBank` + test unitaire #24). Documente aussi l'effet valeurs extrêmes ($\ln K$) de l'Ancre Zéro à grand `K`.
   - **Exp #013D (`H3` `Pure-Recall Lock`) :** `0` pas optimal sur compétence maîtrisée (`61,6 %`), tandis que le TTT 2-shot non protégé perd **`-9,1 pts`** (maîtrisée) à **`-9,9 pts`** (partielle).
3. **Protocole Externe M5 Pro (`Exp #012`) & Brouillon d'Article (`paper/`) :**
   - Ajout de [`init_orthonormal_lora_a`](./src/lazarus_cl/mlx_backend.py) (Stiefel QR) et création de [`run_exp012_external_standard_cl_mlx.py`](./benchmarks/run_exp012_external_standard_cl_mlx.py) (`DBpedia-14`, `Yelp`, `Yahoo Answers`, `AG News`, `N_test=100`/tâche + Canary externe `BoolQ`, 3 ordres + `--basis stiefel|kaiming`).
   - Rédaction du brouillon structuré [`paper/DRAFT_PAPER_LAZARUS_SKILLBANK.md`](./paper/DRAFT_PAPER_LAZARUS_SKILLBANK.md) prêt à recevoir le tableau `Exp #012` dès exécution sur le MacBook Pro M5 Pro.

---

## 2027-01-02 — Entrée #024 : Campagne Externe Complète M5 Pro (`Exp #012 v2/v3`, `Exp #014A–D`, `Exp #015`), Théorie Bayésienne Unifiée & Falsifications Honnêtes

### Objectif
Exécuter la campagne externe pré-enregistrée (`Exp #012`) sur MacBook Pro M5 Pro (`Qwen2.5-7B-Instruct-4bit`), diagnostiquer rigoureusement tout échec mécaniste, formaliser et valider les lois théoriques manquantes (`Exp #014A–D`), trancher le régime conflictuel face à `SeqLoRA` (`Exp #015`), et mettre à jour `THESIS.md` et `paper/` sans aucune sur-généralisation.

### Ce qui a été découvert, implémenté & mesuré
1. **Diagnostic forensique `Exp #012 v2 → v3` ([Rapport #012](./experiments/012-external-standard-cl-m5-pro.md)) :**
   - Le premier run `v2` (`lr = 1,5e-3`, NLL seul) a échoué (`AA = 67,0 %`, `Routing = 25,0 %`) à cause de deux phénomènes diagnostiqués : (a) **explosion AdamW Step-1 en *cold-start* sur `qvod`** (`yelp_polarity` : perte `0,548 → 2,97 → 11,65`, test `59 %` vs `95–98 %` à `lr = 1,5e-4..3e-4`), et (b) **effondrement du routage NLL-seul** sur tâches à forte base *Zero-Shot* (`dbpedia_14` `zero_loss = 0,0003`) + biais de levier *in-sample* en dimension $d = 3584$.
   - Implémentation dans [`lora_skill_bank.py`](./src/lazarus_cl/lora_skill_bank.py) & [`mlx_backend.py`](./src/lazarus_cl/mlx_backend.py) du **routage bayésien factorisé** ($P(m \mid x,y) \propto P(x \mid m) P(y \mid x,m)$) avec prototypes d'états cachés gelés $h_0(x)$ calibrés en **Leave-One-Out (LOO)**, porte OOD vMF en $O(1)$, pré-filtrage adaptatif par variance (`spread ≥ 0,08`) et calibrage EVT $\sqrt{\ln K}$ (`27/27` tests `pytest` verts).
   - **Résultats `Exp #012 v3` (3 ordres, 1 200 requêtes de test + 240 `BoolQ`, pic `5,47–5,56 Go`) :**
     - Routage aveugle : **`91,7 %` (`11/12` : `100 %` O1, `100 %` O2, `75 %` O3 ; `12/12` top-1 ID)** contre **`33,3 %` (`4/12`, `0 %` en O3)** pour `NLL-Only`.
     - Moyenne 3 ordres : `Zero-Shot 78,1 %` · `SeqLoRA 84,3 % (BWT +0,2)` · **`LoRASkillBank 83,9 % (BWT -0,8 ; +0,0 sur O1/O2)`**.
     - **Preuve directe du piège *Format vs Sémantique* (Order 2 `BoolQ`) :** `NLL-Only` a adopté à tort une compétence hors-domaine (`nll_only_adopted=True`), tandis que la porte OOD vMF l'a bloqué en **`360 ms` (`z = -12,62σ`, `Δ = 0,0000`)**.
2. **Preuve décisive sur schémas conflictuels ([Rapport #015](./experiments/015-conflicting-schema-cl-m5-pro.md)) :**
   - Sur 4 tâches mêlant Régime I conflictuel (`protocol_alpha → beta → gamma`) et Régime II externe (`yelp_json`) + 4 Canaries OOD (`BoolQ`, `Math`, `Python`, `QA`) : **`SeqLoRA` s'effondre (`Exact AA 31,9 % / BWT -44,4 pts` ; `Slot AA 38,1 % / BWT -55,6 pts`) et dégrade les 4 Canaries OOD (`Math ×7,4`, `Python ×4,1`)**, tandis que **`LoRASkillBank` atteint `47,9 %` Exact / `64,6 %` Slot, `BWT = +0,0 pts`, `4/4` routages aveugles (`453–1234 ms`) et `Δ = 0,0000` sur les 4 Canaries OOD** (`5,44 Go` RAM).
3. **Frontières théoriques, contrôles adversariaux & falsifications honnêtes ([Rapport #014](./experiments/014-bayesian-evt-scaling-frontiers-and-sprm.md) & [`BAYESIAN_SKILL_BANK_THEORY.md`](./notes/BAYESIAN_SKILL_BANK_THEORY.md)) :**
   - **`Exp #014A` (EVT `K = 4..64`, 5 seeds) :** confirme la dérive en $\sqrt{\ln K}$ (`AlienRej` fixe chute à `36,2 %` en Régime II et `6,2 %` en Régime I) ; notre routeur unifié atteint **`100 %` rappel / `98,8 %` rejet alien (`2,9` appels, `×23,1`)** en Régime II et remonte le Régime I de **`6,2 % → 82,5 %`**.
   - **`Exp #014C` (Contrôles 7B) :** `4/4` Canaries OOD rejetés en `150–361 ms` (`Δ = 0,0000`) ; contrôle **sans instructions** = `86,25 %` (`69/80`) *in-domain* et `100 %` (`20/20`) rejet `BoolQ`.
   - **Falsifications partielles documentées (`H4` & `Q21`) :** (a) sur 7B ($r=16 \ll d$), `Stiefel` (`84,25 %`) ≈ `Kaiming` (`84,50 %`) par concentration de Marchenko–Pastur ; (b) en `Exp #014B` (`hybrid_ab`), le mélange `50/50` abaisse la NLL (`3,58 → 1,033`) **mais échoue en décodage glouton (`0,0 %` Slot, `"ON / SHUNT"`)** → ouvre `Q22` (routage par token/couche) ; (c) `Exp #014D` (`Q21` *SPRM*, 3 seeds) ne franchit pas le plafond `~44–45 %` en 2-Hop OOD (`44,85 %` vs `44,10 %`).
   - Archive intégrale des 22 logs console et 10 JSON conservée dans [`benchmarks/logs/2027-01-02/MANIFEST.txt`](./benchmarks/logs/2027-01-02/MANIFEST.txt).

### Prochaines étapes (pré-soumission)
- Consolider la puissance statistique de `Exp #015` / `Exp #014B` (`n_eval ≥ 50` par protocole, multi-seeds) et répliquer `Exp #012 v3` sur `Qwen3-8B-4bit` avec empreintes de commit immuables dans chaque JSON.
- Explorer `Q22` : routage dynamique par token/couche pour débloquer la composition sémantique *zero-shot* sur hybrides à sorties chevauchantes.


