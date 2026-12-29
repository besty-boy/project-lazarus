# Bibliographie de Recherche — Project Lazarus

Liste évolutive des articles fondateurs et récents (arXiv) guidant les expériences du projet.  
Chaque papier lu donne lieu à une fiche courte dans [`papers/summaries/`](./summaries/).

---

## 1. Petits Modèles de Langage (SLMs) & Déploiement Edge / Mobile

| Lu | Papier | Référence | Pourquoi il compte pour Lazarus |
| :---: | :--- | :--- | :--- |
| [x] | **Small Language Models: Survey, Measurements, and Insights** *(Lu et al.)* | [arXiv:2409.15790](https://arxiv.org/abs/2409.15790) · [Fiche](./summaries/2409.15790-slm-survey.md) | Évalue 70 SLMs (100M–5B) sur architecture, latence réelle et empreinte mémoire sur matériel grand public. |
| [ ] | **MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases** *(Meta)* | [arXiv:2402.14905](https://arxiv.org/abs/2402.14905) | Montre pourquoi la profondeur (*deep & thin*), le *embedding sharing* et le GQA comptent pour les modèles smartphone (<1B). |
| [ ] | **Small Language Models (SLMs) Can Still Pack a Punch: A Survey** *(Gupta et al.)* | [arXiv:2501.05465](https://arxiv.org/abs/2501.05465) | Synthèse de ~160 articles sur les modèles 1B–8B et comment ils rivalisent avec de plus gros modèles à coût réduit. |
| [ ] | **Edge-First Language Model Inference: Models, Metrics, and Tradeoffs** | [arXiv:2505.16508](https://arxiv.org/abs/2505.16508) | Cadre de métriques pour décider quand l'inférence locale suffit vs quand le cloud reste nécessaire. |
| [ ] | **Edge Deployment of Small Language Models: CPU, GPU and NPU Backends** | [arXiv:2511.22334](https://arxiv.org/abs/2511.22334) | Compare CPU, GPU et NPU en débit et en *Energy-Delay Product* (EDP) sur appareils contraints. |

---

## 2. Quantification & Compression du KV-Cache

| Lu | Papier | Référence | Pourquoi il compte pour Lazarus |
| :---: | :--- | :--- | :--- |
| [x] | **AWQ: Activation-aware Weight Quantization** *(Lin et al., MIT)* | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978) · [Fiche](./summaries/2306.00978-awq.md) | Explique pourquoi ~1 % des poids (liés aux grandes activations) sont critiques en 4-bit et comment les protéger. |
| [x] | **The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits** *(BitNet b1.58, Microsoft)* | [arXiv:2402.17764](https://arxiv.org/abs/2402.17764) · [Fiche](./summaries/2402.17764-bitnet-158.md) | Poids ternaires `{-1, 0, 1}` : remplace la majorité des multiplications par des additions → énorme levier mémoire & énergie. |
| [ ] | **BitNet a4.8: 4-bit Activations for 1-bit LLMs** | [arXiv:2411.04965](https://arxiv.org/abs/2411.04965) | Étend la quantification extrême aux activations et au KV-cache. |
| [x] | **KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache** | [arXiv:2402.02750](https://arxiv.org/abs/2402.02750) · [Fiche](./summaries/2402.02750-kivi.md) | Comment compresser le KV-cache en 2-bit sans ré-entraînement pour tenir de longs contextes sous nos 16 Go de RAM. |

---

## 3. Vitesse d'Inférence & Test-Time Compute

| Lu | Papier | Référence | Pourquoi il compte pour Lazarus |
| :---: | :--- | :--- | :--- |
| [x] | **Fast Inference from Transformers via Speculative Decoding** *(Leviathan et al., Google)* | [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) · [Fiche](./summaries/2211.17192-speculative-decoding.md) | Le papier fondateur : utiliser un petit modèle « brouillon » pour accélérer un plus gros modèle **sans aucune perte mathématique de qualité**. |
| [x] | **Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters** *(Snell et al.)* | [arXiv:2408.03314](https://arxiv.org/abs/2408.03314) · [Fiche](./summaries/2408.03314-test-time-compute.md) | Montre qu'un petit modèle qui « réfléchit » mieux au moment de l'inférence peut battre un modèle beaucoup plus gros en un seul passage. |
| [ ] | **Scaling Up, Speeding Up: A Benchmark of Speculative Decoding for Efficient LLM Test-Time Scaling** | [arXiv:2509.04474](https://arxiv.org/abs/2509.04474) | Combine *speculative decoding* et *test-time compute* pour garder des temps de réponse acceptables. |

---

## 4. Apple Silicon, MLX & Efficacité Énergétique

| Lu | Papier | Référence | Pourquoi il compte pour Lazarus |
| :---: | :--- | :--- | :--- |
| [ ] | **Native LLM and MLLM Inference at Scale on Apple Silicon** *(Wayner Barrios)* | [arXiv:2601.19139](https://arxiv.org/abs/2601.19139) | Présente `vllm-mlx` et analyse l'exploitation de la bande passante mémoire unifiée d'Apple Silicon face à `llama.cpp`. |
| [ ] | **Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon** *(NeurIPS Workshop)* | [arXiv:2610.31479](https://arxiv.org/abs/2610.31479) | Vérifie quelles optimisations « serveur » (pruning KV, speculative decoding, PTQ) fonctionnent réellement sur mémoire unifiée en batch=1. |
| [x] | **Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU** *(Apple ML Research, Nov 2025)* | [Apple ML Research](https://machinelearning.apple.com/research/exploring-llms-mlx-m5) | Mesures officielles M5 + MLX : jusqu'à 4× d'accélération en prefill (Neural Accelerators GPU), 307 Go/s sur M5 Pro (24 Go). |

---

## 5. Apprentissage en Continu & Auto-Adaptation (*Continual Learning*)

| Lu | Papier | Référence | Pourquoi il compte pour Lazarus |
| :---: | :--- | :--- | :--- |
| [x] | **O-LoRA: Orthogonal Subspace Learning for Language Model Continual Learning** *(Wang et al.)* | [arXiv:2310.14152](https://arxiv.org/abs/2310.14152) · [Fiche](./summaries/2310.14152-olora.md) | Isole chaque nouvelle tâche dans un sous-espace LoRA orthogonal pour bloquer l'oubli catastrophique à coût RAM minimal. |
| [x] | **Titans: Learning to Memorize at Test Time** *(Behrouz et al., Google Research, NeurIPS 2025)* | [arXiv:2501.00663](https://arxiv.org/abs/2501.00663) · [Fiche](./summaries/2501.00663-titans.md) | Mémoire neuronale profonde mise à jour *au moment de l'inférence* via surprise, momentum et porte d'oubli adaptative. |
| [x] | **SEAL: Self-Adapting Language Models** *(Zweiger, Pari et al., MIT, 2025)* | [arXiv:2506.10943](https://arxiv.org/abs/2506.10943) · [Fiche](./summaries/2506.10943-seal.md) | Le modèle rédige ses propres *self-edits* (faits atomiques / Q&A) et met à jour ses poids par LoRA — un 7B bat GPT-4.1 synthétique. |
| [x] | **Nested Learning: The Illusion of Deep Learning Architectures** *(Behrouz et al., Google Research, NeurIPS 2025)* | [arXiv:2512.24695](https://arxiv.org/abs/2512.24695) · [Fiche](./summaries/2606.03979-lm-need-sleep.md) | Unifie mémoire et optimisation en boucles imbriquées multi-fréquences (*Continuum Memory System* / HOPE). |
| [x] | **SDFT: Self-Distillation Enables Continual Learning** *(Shenfeld et al., MIT & ETH Zurich, Jan 2026)* | [arXiv:2601.19897](https://arxiv.org/abs/2601.19897) · [Fiche](./summaries/2601.19897-sdft.md) | Auto-distillation *on-policy* (EMA Teacher + Reverse KL) qui élimine l'oubli catastrophique dès 7B paramètres. |
| [x] | **Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories** *(Behrouz et al., Google Research, Juin 2026)* | [arXiv:2606.03979](https://arxiv.org/abs/2606.03979) · [Fiche](./summaries/2606.03979-lm-need-sleep.md) | Cycle biologique **Éveil / Sommeil** : consolidation NREM (mémoire rapide → lente) + Rêve REM (auto-entraînement synthétique). |

---

## 6. Vers l'Apprentissage Autonome : Métacognition, Self-Play & Système 2 → 1/0

| Lu | Papier | Référence | Pourquoi il compte pour Lazarus |
| :---: | :--- | :--- | :--- |
| [x] | **Absolute Zero: Reinforced Self-play Reasoning with Zero Data** *(Zhao et al., NeurIPS 2025)* | [arXiv:2505.03335](https://arxiv.org/abs/2505.03335) · [Fiche](./summaries/2505.03335-absolute-zero-rzero.md) | Un seul modèle propose et résout ses propres problèmes vérifiés par un exécuteur Python, avec **zéro donnée humaine**. |
| [x] | **R-Zero: Self-Evolving Reasoning LLM from Zero Data** *(Huang et al., ICLR 2026)* | [arXiv:2508.05004](https://arxiv.org/abs/2508.05004) · [Fiche](./summaries/2505.03335-absolute-zero-rzero.md) | Prouve qu'un petit **Qwen3-4B** gagne **+6,49 pts** en maths en 3 itérations d'auto-évolution pure guidée par l'incertitude. |
| [x] | **The Surprising Effectiveness of Test-Time Training for Few-Shot Learning** *(Akyürek et al., MIT)* | [arXiv:2411.07279](https://arxiv.org/abs/2411.07279) · [Fiche](./summaries/2411.07279-ttt-fewshot-discover.md) | Un modèle **8B** atteint **53 %–61,9 % sur ARC** (niveau humain) par quelques pas de gradient *au moment du test*. |
| [x] | **Learning to Discover at Test Time (TTT-Discover)** *(ICML 2026)* | [arXiv:2601.16175](https://arxiv.org/abs/2601.16175) · [Fiche](./summaries/2411.07279-ttt-fewshot-discover.md) | Entraînement *test-time* sur un seul problème difficile → découvre des algorithmes surpassant l'état de l'art humain. |
| [x] | **Mirror: Hierarchical Benchmark for Metacognitive Calibration** & **Active Inference** *(2026)* | [arXiv:2604.19809](https://arxiv.org/abs/2604.19809) · [arXiv:2608.19202](https://arxiv.org/abs/2608.19202) · [Fiche](./summaries/2604.19809-metacognition-active-inference.md) | Montre pourquoi la métacognition doit être **architecturale** (entropie + vérificateur) et guidée par le gain d'information. |
| [x] | **Distilling System 2 into System 1** & **Program Distillation (S2 → S0)** *(2024 / Nov 2026)* | [arXiv:2407.06023](https://arxiv.org/abs/2407.06023) · [arXiv:2611.19461](https://arxiv.org/abs/2611.19461) · [Fiche](./summaries/2611.19461-system2-to-system1-0.md) | Amortit le raisonnement lent (Système 2) en réflexes rapides (Système 1) et en compétences exécutables (Système 0). |

---

## 7. Petits Moteurs de Raisonnement Continu, Méta-Apprentissage & Plasticité (Étude SSI / 2023–2026)

> **Synthèse associée :** [`notes/SSI_SMALL_REASONING_ENGINE_ANALYSIS.md`](../notes/SSI_SMALL_REASONING_ENGINE_ANALYSIS.md) — rétro-ingénierie scientifique et audit épistémique de l'hypothèse d'un « petit moteur de raisonnement neural à apprentissage continu ».

| Lu | Papier | Référence | Pourquoi il compte pour Lazarus |
| :---: | :--- | :--- | :--- |
| [x] | **End-to-End Test-Time Training for Long Context (TTT-E2E)** *(Tandon, Dalal, Yu Sun et al., Déc 2025)* | [arXiv:2512.23675](https://arxiv.org/abs/2512.23675) · [Fiche](./summaries/2512.23675-ttt-e2e-inplace-ttt.md) | Méta-apprend l'initialisation (bi-niveau) pour optimiser la descente de gradient au *test-time* → scaling égal à l'attention complète mais latence constante $O(1)$ (`2,7×` plus rapide à 128K). |
| [x] | **In-Place Test-Time Training** *(Feng et al., ICLR 2026 Oral)* | [arXiv:2604.06169](https://arxiv.org/abs/2604.06169) · [Fiche](./summaries/2512.23675-ttt-e2e-inplace-ttt.md) | Réutilise les *down-projections* MLP existantes comme *fast weights* (zéro couche ajoutée), greffable sur Qwen3-4B / Llama-3.1-8B / Qwen3-14B. |
| [x] | **Doc-to-LoRA: Learning to Instantly Internalize Contexts** *(Charakorn, Cetin, Lange et al., Sakana AI, Fév 2026)* | [arXiv:2602.15902](https://arxiv.org/abs/2602.15902) · [Fiche](./summaries/2512.23675-ttt-e2e-inplace-ttt.md) | Hyperréseau qui compile un contexte/document en adaptateur LoRA en **1 seule passe avant** (< 1 s), dépassant 4× la fenêtre de contexte native. |
| [x] | **RW-TTT: Batched Serving for Request-Owned Test-Time Training** *(Mai 2026)* | [arXiv:2605.28053](https://arxiv.org/abs/2605.28053) · [Fiche](./summaries/2512.23675-ttt-e2e-inplace-ttt.md) | Explique pourquoi les poids mutables brisent le *batched serving* cloud — et donne un avantage structurel massif à l'exécution locale *on-device* (`batch = 1`). |
| [x] | **Scaling up Test-Time Compute with Latent Reasoning (Huginn)** *(Geiping et al., Fév 2025)* | [arXiv:2502.05171](https://arxiv.org/abs/2502.05171) · [Fiche](./summaries/2510.04871-trm-huginn-latent-reasoning.md) | Un modèle de **3,5B** à profondeur récurrente latente atteint un calcul effectif équivalent à un **50B** sans allonger le texte CoT. |
| [x] | **Hierarchical Reasoning Model (HRM)** & **Tiny Recursive Model (TRM)** *(Wang et al. / Jolicoeur-Martineau, 2025)* | [arXiv:2506.21734](https://arxiv.org/abs/2506.21734) · [arXiv:2510.04871](https://arxiv.org/abs/2510.04871) · [Fiche](./summaries/2510.04871-trm-huginn-latent-reasoning.md) | Un réseau récursif de **7M paramètres (2 couches)** atteint **45 % sur ARC-AGI-1** et **8 % sur ARC-AGI-2**, battant des LLMs géants avec `< 0,01 %` des paramètres. |
| [x] | **Policy of Thoughts: Online Policy Evolution** *(Jan 2026)* | [arXiv:2601.20379](https://arxiv.org/abs/2601.20379) · [Fiche](./summaries/2510.04871-trm-huginn-latent-reasoning.md) | Un **4B** avec MCTS + GRPO sur LoRA transitoire atteint **64,02 %** sur 5 benchmarks de code, battant GPT-4o, Claude-Opus-4 et Gemini-2.5-Flash. |
| [x] | **Loss of Plasticity in Deep Continual Learning** & **Plasticity Loss in LLMs** *(Dohare & Sutton, Nature 2024 / Hernandez-Garcia et al., Juin 2026)* | [Nature 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/) · [arXiv:2606.24752](https://arxiv.org/abs/2606.24752) · [Fiche](./summaries/2606.24752-plasticity-loss-fast-slow.md) | Prouve que les Transformers perdent aussi leur plasticité à long terme (la taille seule ne suffit pas) → nécessité de *Continual Backpropagation* / *Shrink-and-Perturb*. |
| [x] | **Learning, Fast and Slow: Towards LLMs That Adapt Continually** *(UC Berkeley / Mila, Mai 2026)* | [arXiv:2605.12484](https://arxiv.org/abs/2605.12484) · [Fiche](./summaries/2606.24752-plasticity-loss-fast-slow.md) | Coupler adaptation rapide + poids lents donne `3×` de *sample efficiency*, `-70 %` de dérive KL et maintient la plasticité quand les domaines changent en vol. |
| [x] | **Human-Timescale Adaptation in an Open-Ended Task Space (AdA)** *(Google DeepMind, 2023)* | [arXiv:2301.07608](https://arxiv.org/abs/2301.07608) · [Fiche](./summaries/2606.24752-plasticity-loss-fast-slow.md) | Précédent fondateur du méta-curriculum procédural (XLand 2.0) permettant l'adaptation en quelques minutes à des jeux inédits à échelle humaine. |

---

## 8. Panorama Mondial des Architectures Alternatives & Compétences Modulaires (2024–2026)

> **Synthèse associée :** [`notes/GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md`](../notes/GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md) — cartographie des 8 écoles mondiales et des angles morts ciblés par **Lazarus v3**.

| Lu | Papier | Référence | Pourquoi il compte pour Lazarus |
| :---: | :--- | :--- | :--- |
| [x] | **Transformer-Squared: Self-Adaptive LLMs (SVF)** *(Sun, Cetin, Tang — Sakana AI, Jan 2025)* | [arXiv:2501.06252](https://arxiv.org/abs/2501.06252) · [Fiche](./summaries/2501.06252-sakana-transformer2-ctm-cmm.md) | Adapte les valeurs singulières (SVD) en temps réel via mélange dynamique d'experts en 2 passes — inspire notre `FastWeightSkillBank` *en ligne*. |
| [x] | **Continuous Thought Machines (CTM)** & **Continuous Memory Machines (CMM)** *(Sakana AI, NeurIPS 2025 & Nov 2026)* | [arXiv:2505.05522](https://arxiv.org/abs/2505.05522) · [arXiv:2610.07907](https://arxiv.org/abs/2610.07907) · [Fiche](./summaries/2501.06252-sakana-transformer2-ctm-cmm.md) | Dynamique temporelle neuronale, calcul adaptatif natif et *fast weights* pilotés par synchronisation (*Plastic CTM*). |
| [x] | **ATLAS: Learning to Optimally Memorize the Context at Test Time** & **MIRAS** *(Behrouz et al., Google Research, ICML 2026)* | [arXiv:2505.23735](https://arxiv.org/abs/2505.23735) · [Google Blog](https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/) | Unifie Transformers, RNNs et Titans comme mémoires associatives (architecture + objectif + porte de rétention + optimiseur) avec règle *Omega*. |
| [x] | **Cartridges & Continual Cartridges (ACCORDION)** *(Eyuboglu et al., Stanford, ICLR 2026 & Oct 2026)* | [arXiv:2506.06266](https://arxiv.org/abs/2506.06266) · [Fiche](./summaries/2506.06266-cartridges-engram-coconut-lfm-arc3.md) | Compresse des corpus en mini KV-caches composables (`38,6×` moins de RAM, `26,4×` débit) ; compaction continue multi-jours sur Qwen3.5-9B. |
| [x] | **Conditional Memory via Scalable Lookup (Engram)** *(DeepSeek-AI, Jan 2026)* | [arXiv:2601.07372](https://arxiv.org/abs/2601.07372) · [Fiche](./summaries/2506.06266-cartridges-engram-coconut-lfm-arc3.md) | Sépare physiquement stockage statique ($O(1)$ lookup, déchargeable sur RAM/disque) et calcul dynamique de raisonnement. |
| [x] | **Coconut: Chain of Continuous Thought** *(Hao et al., Meta FAIR, COLM 2025)* | [arXiv:2412.06769](https://arxiv.org/abs/2412.06769) · [Fiche](./summaries/2506.06266-cartridges-engram-coconut-lfm-arc3.md) | Raisonnement dans l'espace latent continu (recherche BFS latente) au lieu du texte séquentiel. |
| [x] | **LFM2 / LFM2.5 Technical Report (Liquid Foundation Models)** *(Liquid AI, 2025–2026)* | [arXiv:2511.23404](https://arxiv.org/abs/2511.23404) · [Fiche](./summaries/2506.06266-cartridges-engram-coconut-lfm-arc3.md) | Hybrides convolutions double-porte + GQA natifs *on-device* (`LFM2.5-1.2B-Thinking` sous 900 Mo, 2× plus rapide CPU que Qwen3). |
| [x] | **ARC Prize 2025 Technical Report & ARC-AGI-3** *(Chollet et al., 2026)* | [arXiv:2601.10904](https://arxiv.org/abs/2601.10904) · [Fiche](./summaries/2506.06266-cartridges-engram-coconut-lfm-arc3.md) | Confirme la domination du TTT sur ARC-AGI-2 et lance ARC-AGI-3 : jeux interactifs inédits mesurant l'efficacité d'apprentissage humain vs IA. |

---

## 9. Architectures Post-Transformer, Hybrides `3:1` & Poids Rapides Natifs *On-Device* (2025–2026)

> **Synthèse & Q&R associées :** [`notes/POST_TRANSFORMER_ON_DEVICE_ARCHITECTURES.md`](../notes/POST_TRANSFORMER_ON_DEVICE_ARCHITECTURES.md) — analyse comparative sous plafond `≤ 16 Go` Apple MLX et candidats `Exp #012`.

| Lu | Papier | Référence | Pourquoi il compte pour Lazarus |
| :---: | :--- | :--- | :--- |
| [x] | **Gated Delta Networks: Improving Mamba2 with Delta Rule** & **DeltaProduct** *(Yang et al., ICLR 2025 / 2025)* | [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) · [arXiv:2502.10297](https://arxiv.org/abs/2502.10297) | Règle delta amortie avec mémoire matricielle en temps linéaire $O(1)$ ; accélérée nativement sur Apple Silicon via `mlx.core.fast.gated_delta_update`. |
| [x] | **Scaling Linear Attention with Sparse State Expansion (`SSE-H`)** & **Nemotron-H** *(ICLR 2026 / NVIDIA 2025)* | [arXiv:2507.16577](https://arxiv.org/abs/2507.16577) · [arXiv:2504.03624](https://arxiv.org/abs/2504.03624) | Preuve qu'un hybride `2B` (`SSE-H`, ratio `5:1`) bat les Transformers denses (`64,7` AIME24, `51,3` AIME25) ; `Qwen3-Next` (`3:1` GDN+Attention) à `9,3 %` du coût de `Qwen3-32B`. |
| [x] | **Rethinking the Role of Efficient Attention in Hybrid Architectures** & **HyTRec** *(EMNLP 2026 / Fév 2026)* | [arXiv:2606.15378](https://arxiv.org/abs/2606.15378) · [arXiv:2602.18283](https://arxiv.org/abs/2602.18283) | Explique le *state-capacity bottleneck* des couches linéaires pures et pourquoi 15–25 % de Full Attention (NoPE / RoPE partiel) restent indispensables aux *retrieval heads*. |
| [x] | **Test-Time Training Done Right (`LaCT`)** & **Elastic Test-Time Training** *(Zhang et al., ICLR 2026 / Avr 2026)* | [arXiv:2505.23884](https://arxiv.org/abs/2505.23884) · [arXiv:2604.07350](https://arxiv.org/abs/2604.07350) | TTT *in-forward* par gros *chunks* ; *Elastic TTT* documente l'oubli catastrophique à l'inférence et introduit une consolidation type EWC (écho direct à notre `Pure-Recall Lock`). |
| [x] | **Fast Weight Attention for Continual Learning (`Falcon`)** & **Universal TTT** *(Août & Oct 2026)* | [arXiv:2608.27763](https://arxiv.org/abs/2608.27763) · [arXiv:2610.05484](https://arxiv.org/abs/2610.05484) | Formalise l'état récurrent comme mémoire rapide entraînée *in-forward* avec plasticité $\beta_t$, oubli $\lambda_t$ et pas normalisé garantissant la descente locale. |
| [x] | **One Step Forward and K Steps Back: Denoising Recursion Models (`DRM` / `SPRM`)** *(Avr 2026)* | [arXiv:2604.18839](https://arxiv.org/abs/2604.18839) | Combine diffusion et *Looped Transformers* (perturbation d'état récursif `SPRM`) et bat `TRM` sur ARC-AGI — piste directe pour notre plafond `2-Hop OOD` (`Exp #010`). |
| [x] | **LeWorldModel: Stable End-to-End JEPA from Pixels** *(LeCun, Balestriero et al., NeurIPS 2026)* | [arXiv:2603.19312](https://arxiv.org/abs/2603.19312) | Premier JEPA bout-en-bout stable depuis pixels avec 2 pertes (`~15M` params, 1 seul GPU, planification `48×` plus rapide) — conforte la brique JEPA de Lazarus. |
| [x] | **LoRA-FA** *(Zhang et al., `2308.03303`)*, **TRACE** *(Wang et al., `2310.06762`)*, **Arrow** *(Ostapenko et al., `2405.11157`)* & **PHATGOOSE** *(ICML 2024, `2402.05859`)* | [Fiche SOTA LoRA CL](./summaries/2026-lora-continual-learning-sota-positioning.md) · [`paper/references.bib`](../paper/references.bib) | Fondations de l'adaptation LoRA à $A$ gelé, du `General Ability Delta` (TRACE) et du routage modulaire de bibliothèques LoRA sans label. |
| [x] | **SLAO** *(ICLR 2026, `2512.23017`)*, **SLoRA** *(ACL 2026)*, **CoDe-LoRA** *(EMNLP 2026, `2610.08312`)*, **SOAR** *(`2610.16664`)* & **RePro** *(`2606.20961`)* | [Fiche SOTA LoRA CL](./summaries/2026-lora-continual-learning-sota-positioning.md) · [`paper/references.bib`](../paper/references.bib) | État de l'art 2026 du CL par LoRA : *Orthogonality Dilemma*, identifiabilité sur variété de Stiefel ($A^\top A = I_r$), et pré-filtrage léger par prototypes. |

---

## Ordre de lecture recommandé pour démarrer (Top 3)

Si on ne lit que 3 papiers avant de lancer l'Étape 1 :
1. **Lu et al. (`2409.15790`)** — pour la carte globale des SLMs (100M–5B) et les métriques matérielles.
2. **Leviathan et al. (`2211.17192`)** — court, élégant, mathématiquement limpide pour comprendre le goulot d'étranglement du décodage.
3. **Snell et al. (`2408.03314`)** — pour comprendre comment un petit modèle peut battre un gros modèle en réfléchissant différemment.
