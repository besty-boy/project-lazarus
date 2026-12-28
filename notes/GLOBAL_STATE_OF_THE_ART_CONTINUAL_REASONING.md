# Panorama Mondial de la Recherche (2024–2026) — Vers le « Petit Moteur de Raisonnement Continu » & Analyse des Angles Morts

> **Objectif de ce document :** Cartographier rigoureusement **ce qui a déjà été accompli par les scientifiques dans le monde entier (2024–2026)** pour approcher un petit modèle local capable de raisonner profondément et d'apprendre en continu en temps réel — puis **identifier précisément ce qui n'a PAS encore été fait** afin d'orienter les inventions originales de **Project Lazarus (v3)**.

---

## 1. Les 8 Grandes Écoles Scientifiques Mondiales (État au 28 décembre 2026)

La course vers un « petit moteur de raisonnement continu » ne vient pas d'un seul laboratoire : **8 écoles de recherche distinctes** attaquent chacune une facette du problème.

### École 1 — Mémoire Associative & Optimisation Multi-Fréquence *(Google Research — A. Behrouz, M. Razaviyayn, V. Mirrokni)*
- **Travaux majeurs :**
  - **Titans (`arXiv:2501.00663`, NeurIPS 2025) :** mémoire neuronale profonde (MLP) mise à jour au *test-time* via surprise, momentum et oubli adaptatif.
  - **ATLAS (`arXiv:2505.23735`, ICML 2026) :** règle d'apprentissage *Omega* optimisant la mémoire associative sur une fenêtre glissante de tokens passés (meilleure mémoire long-terme sans dérive immédiate).
  - **MIRAS (Déc. 2025) :** cadre théorique unifié démontrant que Transformers, RNNs linéaires, DeltaNet, TTT et Titans sont tous des instances de **mémoire associative** définies par 4 axes : *(1) architecture mémoire, (2) biais attentionnel / perte interne, (3) porte de rétention (= régularisateur), (4) algorithme d'optimisation*.
  - **Nested Learning / HOPE (`arXiv:2512.24695`, NeurIPS 2025) & Memory Caching (`arXiv:2602.24281`, Fév. 2026) :** *Continuum Memory System (CMS)* multi-fréquences.
  - **Language Models Need Sleep (`arXiv:2606.03979`, Juin 2026) :** remplacement de la frontière *train/test* par un cycle biologique **Éveil / Sommeil (NREM Knowledge Seeding + Rêve REM)**.
- **Force :** Cadre mathématique le plus cohérent sur la hiérarchie mémoire/fréquences.
- **Angle mort :** Pas de bibliothèque réutilisable/composable de compétences de poids rapides lors de retours sur d'anciennes règles, pas de fonction de valeur interne OOD ni d'expérimentation active.

### École 2 — Dynamique Neuronale, Synchronisation & Auto-Adaptation *(Sakana AI, Tokyo — D. Ha, L. Jones, S. Risi, E. Cetin, R. T. Lange)*
- **Travaux majeurs :**
  - **Transformer² (`arXiv:2501.06252`, Jan. 2025) :** décomposition SVD des matrices de poids + apprentissage par RL de vecteurs experts sur les **valeurs singulières (SVF)**. En 2 passes à l'inférence (identification de tâche → mélange d'experts SVF), le modèle se reconfigure en millisecondes avec moins de paramètres que LoRA.
  - **Continuous Thought Machines — CTM (`arXiv:2505.05522`, NeurIPS 2025) :** réintroduit le **temps interne** et des modèles par neurone (*NLMs*) ; la représentation de sortie n'est plus l'activation brute mais la **synchronisation temporelle** entre paires de neurones, offrant un temps de calcul adaptatif natif.
  - **Continuous Memory Machines — CMM & Plastic CTM (`arXiv:2610.07907`, Nov. 2026) :** étend CTM avec des mémoires matricielles court/long terme séparées et des *fast weights* pilotés par la synchronisation neuronale.
  - **Doc-to-LoRA (`arXiv:2602.15902`, Fév. 2026) :** hyperréseau méta-entraîné qui compile un document en adaptateur LoRA **en une seule passe avant** (< 1 s, précision quasi-parfaite à > 4× la fenêtre native).
- **Force :** Créativité architecturale bio-inspirée hors des sentiers battus (SVF, synchronisation, hyperréseaux).
- **Angle mort :** Les experts SVF de Transformer² sont **pré-entraînés hors-ligne** sur des domaines connus (ils ne s'auto-forgent pas sur une règle inédite en direct) ; les hyperréseaux restent spécialisés dans l'ingestion factuelle plutôt que le raisonnement algorithmique adaptatif.

### École 3 — Test-Time Training Bi-Niveau, *In-Place* & Évolution de Politique *(Stanford, MIT, ByteDance Seed, Peking Univ., ETH Zurich)*
- **Travaux majeurs :**
  - **MIT TTT Few-Shot (`arXiv:2411.07279`) :** un 8B atteint `53–61,9 %` sur ARC par quelques pas de gradient au test.
  - **TTT-E2E (`arXiv:2512.23675`, Yu Sun et al., Déc. 2025) :** méta-apprentissage bi-niveau *End-to-End* de l'initialisation $\theta_0$ pour optimiser la perte *après* TTT sur *Next-Token Prediction* → scaling identique à l'attention complète sur 128K, mais latence constante $O(1)$ (`2,7×` plus rapide).
  - **TTT-Discover (`arXiv:2601.16175`, ICML 2026) & Policy of Thoughts (`arXiv:2601.20379`, Jan. 2026) :** RL/GRPO au moment du test sur LoRA transitoire → un **4B** (`64,02 %` sur 5 benchmarks de code) bat GPT-4o et Claude-Opus-4.
  - **In-Place TTT (`arXiv:2604.06169`, ICLR 2026 Oral, Feng et al.) :** réutilise les *down-projections* MLP existantes comme *fast weights* sans ajouter aucune couche.
  - **RW-TTT (`arXiv:2605.28053`, Mai 2026) :** prouve que les poids mutables par requête compliquent le *batched serving* cloud (avantage structurel majeur à l'exécution locale *on-device* `batch = 1`).
  - **SEAL (`arXiv:2506.10943`, MIT) & SDFT (`arXiv:2601.19897`, MIT / ETH Zurich) :** auto-édition et auto-distillation *on-policy* (EMA Teacher + Reverse KL).
- **Force :** Prouve empiriquement qu'un modèle 3B–8B avec TTT bat des géants 50× plus gros.
- **Angle mort :** L'adaptateur TTT est généralement **jeté ou écrasé** après chaque instance/changement de régime (amnésie entre sessions/retours de règles), et son couplage avec la **profondeur récurrente latente** provoque des instabilités de conditionnement (confirmées dans notre Exp #008B !).

### École 4 — Compaction Continue du Contexte en « Cartouches » *(Stanford HazyResearch — Eyuboglu et al. & ICLR 2026)*
- **Travaux majeurs :**
  - **Cartridges (`arXiv:2506.06266`, ICLR 2026) :** entraîne de minuscules KV-caches (*Cartridges*) par *self-study* (conversations synthétiques + distillation de contexte) : **`38,6×` moins de RAM**, **`26,4×` plus de débit**, contexte effectif `128K → 484K`, et **composition de plusieurs Cartridges sans ré-entraînement**.
  - **Continual Cartridges / ACCORDION (Oct. 2026) :** compaction itérative multi-jours avec *ridge-regularized Attention Matching* et contextes distracteurs : `Qwen3.5-9B` compresse 176 histoires sur 11 cycles mieux que le résumé ICL ; `Qwen3-32B` égale l'ICL d'Opus 4.7 et Gemini 3.1 Pro !
  - **Still (`arXiv:2606.07878`, Juin 2026) :** compaction KV amortie en une seule passe avant.
- **Force :** Compatibilité parfaite avec les serveurs d'inférence existants et modularité par cartouche.
- **Angle mort :** Excellent pour la **mémoire de corpus/faits**, mais un KV-cache préfixe reste plus limité que des poids dynamiques pour réécrire une *procédure de raisonnement* ou détecter un changement brutal de règles.

### École 5 — Raisonnement Latent Continu & Profondeur Récurrente *(Meta FAIR, Univ. Maryland, Samsung SAIL, Sapient)*
- **Travaux majeurs :**
  - **Coconut (`arXiv:2412.06769`, Meta FAIR, COLM 2025) :** *Chain of Continuous Thought* — réinjecte le dernier état caché directement comme vecteur de pensée continu, permettant une recherche en largeur (BFS) latente plutôt qu'une chaîne textuelle linéaire.
  - **Huginn (`arXiv:2502.05171`, Geiping et al.) :** Transformer récurrent **3,5B** atteignant le calcul effectif d'un **50B**.
  - **HRM (`arXiv:2506.21734`, 27M) & TRM (`arXiv:2510.04871`, Alexia Jolicoeur-Martineau, 7M / 2 couches) :** **45 % sur ARC-AGI-1** et **8 % sur ARC-AGI-2**, battant des LLMs géants avec `< 0,01 %` des paramètres.
  - **Adaptive Computation / Early Exit 2026 :** *Entropy-Gated Latent Recursion* (`arXiv:2606.16620`, Nov. 2026), *Adaptive Looped Transformers* (`arXiv:2609.35748`), *Universal Transformers Need Memory* (`arXiv:2604.21999`), et l'étude critique *When Continuous Latent Reasoning Fails* (`arXiv:2612.06444`, Déc. 2026) qui montre précisément les limites de la pensée latente non ancrée.
- **Force :** Démontre qu'on peut troquer la **taille en paramètres** contre la **profondeur de calcul récursive**.
- **Angle mort :** Quasi aucun de ces modèles récursifs n'intègre d'apprentissage continu en ligne ; pire, notre **Exp #008B** montre qu'ajouter naïvement du TTT sur un bloc récurrent partagé crée une instabilité de courbure ($\sim (\Delta W)^K$).

### École 6 — Séparation Mémoire Statique / Raisonnement & Architectures *On-Device* *(DeepSeek, Liquid AI, Microsoft Research)*
- **Travaux majeurs :**
  - **DeepSeek Engram (`arXiv:2601.07372`, Jan. 2026 ; `DeepSeek-V4.1-Flash`, `arXiv:2609.19969`, Sept. 2026) :** module de **mémoire conditionnelle en lookup $O(1)$** qui découple physiquement le stockage statique de motifs/faits du calcul dynamique de raisonnement — permettant même de décharger la mémoire sur disque/RAM hôte pour les appareils contraints !
  - **Liquid AI — LFM2 / LFM2.5 / LFM3 (`arXiv:2511.23404`, 2025–2026) :** architectures hybrides (convolutions double-porte + GQA) conçues nativement *on-device* (`LFM2.5-1.2B-Thinking` tient sous **900 Mo sur smartphone** ; `LFM2.5-8B-A1B` MoE sur edge ; ~2× plus rapide sur CPU que Qwen3).
  - **BitNet b1.58 (`arXiv:2402.17764`) :** poids ternaires `{-1, 0, +1}` réduisant radicalement RAM et Joules/token.
- **Force :** Rend le « petit modèle local rapide et sobre » industriellement réel dès 2026.
- **Angle mort :** Poids fondamentalement statiques après déploiement (pas de plasticité en ligne).

### École 7 — Plasticité Biologique, Meta-RL & Benchmarks d'Efficacité d'Apprentissage *(Univ. Alberta / R. Sutton, DeepMind, UC Berkeley / Mila, ARC Prize)*
- **Travaux majeurs :**
  - **Continual Backpropagation (*Nature* 2024, Dohare & Sutton) & Plasticity Loss in LLMs (`arXiv:2606.24752`, Juin 2026) :** prouve que les réseaux profonds et les LLMs perdent irréversiblement leur plasticité même sur données stationnaires ; la taille seule ne résout pas le problème.
  - **Learning, Fast and Slow (`arXiv:2605.12484`, UC Berkeley / Mila, Mai 2026) :** coupler poids rapides + poids lents donne `3×` de *sample efficiency* et `-70 %` de dérive KL.
  - **AdA / XLand 2.0 (`arXiv:2301.07608`, DeepMind), Absolute Zero (`2505.03335`) & R-Zero (`2508.05004`).**
  - **ARC Prize 2025 (`arXiv:2601.10904`) & ARC-AGI-3 (Avril 2026) :** tournant majeur vers **des centaines de jeux interactifs totalement inédits** mesurant l'**efficacité d'apprentissage (action efficiency)** humain vs IA — exactement l'arène du petit moteur continu !

### École 8 — Banques d'Adaptateurs & Routage Modulaire *(2025–2026)*
- **Travaux majeurs :** *Incremental Mixture of Rank-1 Associative Adapters* (`arXiv:2506.21035`, Mai 2026), *Latent-LoRA Gradient-Free Routing* (`arXiv:2607.23837`, Juil. 2026), *SOAR Orthogonal Alignment* (`arXiv:2610.16664`, Oct. 2026), *Modulating Merging Strengths via Joint Loss* (`arXiv:2611.04931`, Nov. 2026).
- **Force :** Évite les interférences entre tâches par isolation ou mélange d'adaptateurs bas-rang.
- **Angle mort :** Souvent pensé pour l'apprentissage incrémental *hors-ligne* (tâches étiquetées connues), rarement couplé à une détection automatique de rupture de régime en temps réel et au TTT bi-niveau.

---

## 2. Matrice Comparative & Angles Morts : Ce qui n'a PAS encore été unifié

| Approche mondiale (2024–2026) | Petit / *On-Device* | Poids mutables en direct (TTT) | Profondeur récurrente adaptative | Valeur interne OOD + Expérimentation active | Rappel 1-shot & composition de compétences apprises | Survie plasticité (> 50 shifts) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Titans / MIRAS / Sleep** *(Google)* | Partiel | Oui | Non | Non | Partiel (CMS) | Partiel |
| **Transformer² / CTM / CMM** *(Sakana)* | Oui | Partiel (CMM) | Oui (CTM) | Non | Experts pré-entraînés (SVF) | Partiel |
| **TTT-E2E / In-Place TTT / PoT** | Oui (3B–8B) | **Oui** | Non | Non | Non *(jeté/écrasé)* | Non testé |
| **Cartridges / ACCORDION** *(Stanford)* | Oui (9B) | KV-cache | Non | Non | Composition KV | Moyen |
| **Huginn / TRM / Coconut** | **Oui** (7M–3,5B) | Non | **Oui** | Non | Non | N/A (figé) |
| **DeepSeek Engram / Liquid LFM2.5** | **Oui** (1B–8B) | Non | Non | Non | Lookup statique | N/A (figé) |
| **Lazarus v2 (Exp #008)** | **Oui** (`0,255 Mo`) | **Oui** *(bi-niveau)* | Fixe ($K=1$ vs $4$) | $V_\phi$ simple (`AUROC 0,63`) | Non *(flush seul)* | **Oui** (`79,8 %` / 60 shifts) |
| **Lazarus v3 ([Exp #009](../experiments/009-lazarus-v3-novel-continual-mechanisms.md))** | **Oui** (`0,249 Mo`) | **Oui** *(spectral-borné)* | **Oui** *(halting `-30 à -37 %`)* | **Oui** *(`AUROC 0,725`, active `+6,4 pts`)* | **Oui** *(`33,3 Ko`/skill, 4/4 rappels `+32,3 pts`)* | **Oui** |

---

## 3. Les 3 Inventions Originales de Project Lazarus v3 (Validées en [Expérience #009](../experiments/009-lazarus-v3-novel-continual-mechanisms.md))

Face aux angles morts exacts identifiés dans la littérature mondiale **et** dans nos propres mesures d'Expérience #008, **Lazarus v3** ([`src/lazarus_cl/lazarus_v3_engine.py`](../src/lazarus_cl/lazarus_v3_engine.py)) introduit et valide expérimentalement **3 mécanismes originaux** réunis dans **`65 385` paramètres (`0,249 Mo`)** :

1. **Invention #1 — Sonde de Valeur Mécaniste OOD (`MechanisticValueProbe`) + Expérimentation Épistémique Active :**
   - *Problème ciblé :* un critique MLP classique $V_\phi(z)$ surapprend la géométrie d'entraînement hors distribution (`AUROC = 0,631–0,685`).
   - *Idée neuve & résultat :* extraire **11 signatures géométriques invariantes au domaine** (sans aucune coordonnée $z$ brute) pour estimer la fiabilité **zéro-shot en OOD** (**`AUROC 0,7248`**, **`ECE 0,0904`** calibré), puis piloter le choix actif des plateaux à tester (**`68,10 %`** final vs `61,72 %` hasard et `54,03 %` AUC pour l'entropie softmax naïve).

2. **Invention #2 — Banque de Compétences en Poids Rapides Indexée par Surprise (`FastWeightSkillBank` — `33,27 Ko`/compétence) + Détection Bayésienne & Protection Post-Rappel :**
   - *Problème ciblé :* le TTT classique détruit les compétences apprises dès que les règles changent (`A → B → C → A` oblige à réapprendre `A` de zéro).
   - *Idée neuve & résultat :* cristalliser automatiquement chaque $\Delta W_{\text{fast}}$ maîtrisé ; sur un changement de régime, sonder les skills archivés + l'ancre vierge $\Delta W_0 = 0$ avec mélange compositionnel de Boltzmann et **protection post-rappel** (1 pas doux `0,25× lr`) → **4/4 rappels 1-shot (`+32,29 pts` Tour 1, `+21,04 pts` AUC)**, transfert hybride **`+11,07 pts` AUC** sur règles mutées inédites, et **zéro transfert négatif** (`+2,35 pts` AUC) sur règles orthogonales.

3. **Invention #3 — Récursion Latente à Bornage Spectral & Portes par Étape + Arrêt Adaptatif $O(1)$ (`SpectralStepGatedCore` + `ValueGuidedAdaptiveHalting`) :**
   - *Problème ciblé :* le **paradoxe Profondeur–Conditionnement** découvert en Exp #008B (`K=4` non borné dégradait l'OOD).
   - *Idée neuve & résultat :* amortissement $1/\sqrt{K}$, cap de Frobenius, portes $\gamma_k$ méta-apprises différemment selon la profondeur (`[0,448..0,792]` 1-Hop vs `[0,401..0,765]` 2-Hop) et arrêt anticipé $O(1)$ économisant **`-30,1 %` à `-37,1 %` d'étapes récursives** sans aucune perte de précision — portant l'arène unifiée 4-phases à **`58,01 %` d'AUC** (**`+5,49 pts`** sur Lazarus v2, **`+11,30 pts`** sur RAG figé).

