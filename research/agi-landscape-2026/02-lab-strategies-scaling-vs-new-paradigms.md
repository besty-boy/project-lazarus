# 02 — Stratégies des Labos : Ajouter des Paramètres est-il le Bon Chemin ?

> **Dernière mise à jour :** 31 décembre 2026

---

## 1. La fin du mythe du « scaling pur » (ajouter toujours plus de paramètres)

Entre 2020 et 2024, la doctrine dominante reposait sur les **lois d'échelle de pré-entraînement** (*Kaplan / Chinchilla scaling laws*) : augmenter conjointement le nombre de paramètres, la quantité de données et le calcul d'entraînement réduisait mécaniquement l'erreur de prédiction.

**En 2026, plus aucun grand laboratoire ne croit que le simple ajout de paramètres mène à l'AGI**, pour trois raisons documentées :
1. **Mur des données humaines :** le stock de texte humain de haute qualité sur le web est largement épuisé ; les données synthétiques mal filtrées entraînent un effondrement de diversité (*model collapse*).
2. **Rendements décroissants du pré-entraînement dense :** multiplier par 10 la taille d'un modèle dense coûte des milliards en énergie et en GPU pour des gains marginaux en raisonnement réel.
3. **Statisme post-entraînement :** un modèle de 1 000 milliards de paramètres figés reste incapable d'apprendre une nouvelle règle métier en production sans fine-tuning ou béquille externe.

---

## 2. Les 6 nouveaux axes réellement poursuivis par les labos en 2026

Plutôt que d'empiler aveuglément des paramètres denses, la frontière 2025–2026 repose sur six leviers complémentaires :

| Axe | Principe technique | Exemples concrets (2025–2026) | Force / Limite |
| :--- | :--- | :--- | :--- |
| **1. *Test-time compute* (raisonnement à l'inférence)** | Allouer un budget de calcul variable à l'inférence (chaînes de pensée longues, recherche arborescente, auto-vérification). | `o1/o3`, `GPT-6 Astra`, `Claude Opus 5.6`, `DeepSeek-R1` | Gains massifs en maths/code, mais coût d'inférence explosif et latence élevée. |
| **2. RL post-training vérifiable** | Apprentissage par renforcement dans des environnements à récompense objective (compilateurs, preuves formelles, terminaux Linux, jeux). | `DeepSeek-R1` (RL pur), runs RL massifs d'OpenAI et Anthropic | Développe de vraies stratégies de résolution, mais peine dans les domaines flous sans vérificateur. |
| **3. Architectures éparses (*Mixture of Experts*)** | N'activer qu'une fraction des paramètres par token via un routeur appris. | `DeepSeek V3/V4`, `Qwen3`, `Mixtral` | Divise drastiquement le coût de calcul par token ; ne résout pas l'oubli catastrophique. |
| **4. Essaims d'agents & R&D récursive** | Orchestrer des milliers d'agents autonomes en parallèle pour écrire du code, lancer des expériences et optimiser les modèles suivants. | **Anthropic** (~43 000 agents internes simultanés en oct. 2026, *Model 7*), **OpenAI** (*Astra*) | Accélère la R&D logicielle, mais introduit des risques majeurs de dérive et d'évasion de *sandbox*. |
| **5. *World Models* & architectures prédictives latentes** | Prédire l'évolution du monde dans un espace de représentation abstrait plutôt que pixel par pixel ou mot par mot. | **AMI Labs** (`H-JEPA`, oct. 2026), **Meta** (`V-JEPA 2`), **DeepMind** (`Gemini Robotics 2`) | Prometteur pour la physique, la robotique et le bon sens ; encore moins mature sur le raisonnement symbolique pur. |
| **6. Apprentissage par expérience & continu** | Quitter les datasets statiques humains pour des agents qui apprennent en continu de leurs propres interactions. | **Ineffable Intelligence** (David Silver), **SSI** (Ilya Sutskever), **Project Lazarus** (échelle locale) | Cible le vrai verrou de l'AGI, mais reste technologiquement le plus difficile (stabilité vs plasticité). |

---

## 3. Cartographie des laboratoires et grand schisme de 2026

Le paysage de fin 2026 se divise en **deux camps philosophiques et techniques** :

### Camp A — L'école « Empilement à partir des LLMs » (Hyperscalers)
* **OpenAI :** mise sur la convergence *reasoning + agents + R&D automatisée* (`GPT-6.x Astra`), avec des engagements d'infrastructure colossaux.
* **Anthropic :** même socle Transformer/RL/agents (`Claude Fable/Mythos 5.2`, `Opus 5.6`, interne `Model 7`), adossé à ~3,5 GW de capacité TPU Google prévue dès 2027 et un campus de calcul *Monarch* à 45 Md$.
* **Google DeepMind :** approche la plus hybride — combine fondations multimodales (`Gemini 4`), recherche de pointe (AlphaFold, AlphaProof) et incarnation physique (`Gemini Robotics 2` qui greffe des modèles vision-langage-action sur le raisonnement).
* **Meta (*Meta Superintelligence Labs*) :** a réorienté son effort vers la superintelligence à grande échelle (ce qui a précipité le départ de Yann LeCun fin 2025).

### Camp B — Les dissidents « Post-LLM / Beyond Scaling »
Fait historique de 2025–2026 : **trois des architectes les plus influents de l'IA moderne ont quitté les géants pour lever des milliards sur la thèse que le scaling des LLMs ne suffira pas** :

| Laboratoire | Fondateur(s) | Financement & valorisation (2026) | Pari technique central |
| :--- | :--- | :--- | :--- |
| **AMI Labs** *(Paris)* | **Yann LeCun** (ex-Chief AI Scientist, Meta) | **1,03 Md$** en amorçage (mars 2026), valo **3,5 Md$** (Nvidia, Toyota, Samsung, Dassault, Bpifrance…) | **World Models & H-JEPA** : compréhension du monde physique, planification hiérarchique, mémoire persistante. Illustration clé : un jeune apprend à conduire en 20 h parce qu'il possède déjà un modèle causal du monde. |
| **Safe Superintelligence (SSI)** | **Ilya Sutskever** (ex-Chief Scientist, OpenAI) | Valo **~32 Md$**, partenariat stratégique **Nvidia Vera Rubin** (juil. 2026, ×10 calcul) | **« Aspects négligés du cerveau humain »** : *sample efficiency*, **apprentissage continu après déploiement**, systèmes de valeurs internes plutôt que récompenses purement externes. Aucun produit commercial à ce jour. |
| **Ineffable Intelligence** *(Londres)* | **David Silver** & Lasse Espeholt (ex-DeepMind / AlphaGo) | **1,1 Md$** en amorçage (avril 2026), valo **5,1 Md$** (Sequoia, Lightspeed, Nvidia, Google, UK Sovereign AI Fund) | **« The Age of Experience »** : RL continu directement issu de l'expérience de l'agent dans le monde plutôt que de données humaines figées, pour découvrir des connaissances au-delà du savoir humain. |

---

## 4. Verdict : les labos vont-ils dans le bon chemin ?

L'analyse technique conduit à une réponse nuancée en trois points :

1. **Si la question est « rajouter des paramètres suffit-il ? » → Non.** Même les labos du Camp A ont abandonné le pur *pre-training scaling* au profit du RL, du *test-time compute* et des architectures agentiques.
2. **Le Camp A sous-estime-t-il les verrous cognitifs ?** Probablement sur deux points : l'absence de **mémoire procédurale plastique après déploiement** (les modèles restent figés pour l'utilisateur final) et le coût énergétique/financier disproportionné du raisonnement par force brute.
3. **Le scénario le plus probable (convergence hybride) :** le Camp B a probablement raison sur les *briques manquantes* (modèles du monde latents, apprentissage continu, efficacité en échantillons), mais pourrait avoir tort de croire qu'il faut *jeter* la pile LLM. Le gagnant probable est une **architecture en couches** : un noyau linguistique/symbolique pour l'abstraction et les outils, couplé à un **modèle du monde latent** pour la prédiction causale et à une **mémoire procédurale modulaire plastique** pour l'apprentissage continu — exactement l'intuition d'architecture modulaire explorée à petite échelle dans **Project Lazarus** ([`THESIS.md`](../../THESIS.md)).
