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
| [ ] | **GreenBench: Benchmarking Energy Efficiency and Carbon Footprint of Open-Source LLM Inference on Apple Silicon** *(2026)* | *À vérifier (arXiv Août 2026)* | Méthodologie de mesure énergétique via `powermetrics` sur macOS (tokens/Joule) comparée aux GPUs datacenter. |

---

## Ordre de lecture recommandé pour démarrer (Top 3)

Si on ne lit que 3 papiers avant de lancer l'Étape 1 :
1. **Lu et al. (`2409.15790`)** — pour la carte globale des SLMs (100M–5B) et les métriques matérielles.
2. **Leviathan et al. (`2211.17192`)** — court, élégant, mathématiquement limpide pour comprendre le goulot d'étranglement du décodage.
3. **Snell et al. (`2408.03314`)** — pour comprendre comment un petit modèle peut battre un gros modèle en réfléchissant différemment.
