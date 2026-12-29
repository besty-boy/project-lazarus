# Architectures Post-Transformer & Poids Rapides Natifs pour l'Apprentissage Continu *On-Device* (≤ 16 Go RAM)

- **Date :** 29 décembre 2026
- **Objectif :** Examiner scientifiquement la thèse selon laquelle les **Transformers denses géants à poids figés** constituent un optimum local coûteux, cartographier les architectures alternatives réellement validées en 2025–2026 (*Gated DeltaNet*, hybrides `3:1`, *Fast Weight Attention*, *LaCT / Elastic TTT*, *Denoising Recursion Models*, *LeWorldModel JEPA*), et en tirer un **jeu de questions-réponses sourcées** pour décider des prochaines expériences de Project Lazarus.

---

## 1. Mise au point épistémique (fin décembre 2026)

La fin 2026 est marquée par un débat de fond — alimenté autant par des chercheurs de premier plan (Ilya Sutskever, Yann LeCun, Richard Sutton) que par des récits viraux sur X — autour d'une idée centrale : **l'ère du simple *scaling* de pré-entraînement sur Transformers denses plafonne**, et le prochain saut d'efficience viendrait d'architectures capables d'apprendre en continu à faible coût, éventuellement *on-device*.

Pour rester rigoureux dans ce dépôt, il faut distinguer deux plans :
1. **Ce qui n'est PAS vérifié :** au 29 décembre 2026, Safe Superintelligence (SSI) n'a publié aucun modèle ni benchmark ; la vague de spéculations de fin décembre provient de dépôts de marques commerciaux (US/UK/UE, *CTech* 24 déc. 2026). De plus, le partenariat stratégique NVIDIA–SSI de juillet 2026 (investissement de 5 milliards \$) montre que même si un modèle *déployé* peut être compact, la phase de recherche/méta-entraînement reste gourmande en calcul.
2. **Ce qui EST scientifiquement vérifié en 2025–2026 :** plusieurs équipes indépendantes ont publié des architectures **non-Transformer ou hybrides** qui réduisent drastiquement le coût d'inférence, la mémoire KV-cache et la taille de modèle nécessaire au raisonnement et à la planification — et **plusieurs tournent déjà nativement sur Apple Silicon MLX**.

---

## 2. Matrice Comparative sous Contrainte *On-Device* (M5 Pro ≤ 16 Go)

| Famille architecturale | Exemples 2025–2026 | Mémoire de contexte | Plasticité *test-time* | Forces prouvées | Limite structurelle documentée | Compatibilité Apple MLX (`≤ 16 Go`) |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **Transformer dense classique** | `Qwen2.5-7B`, `Qwen3-8B` | KV-cache $O(L)$ | Externe (LoRA / TTT) | Rappel exact parfait sur toute la fenêtre ; écosystème mûr | Coût quadratique $O(L^2)$, oubli hors fenêtre, poids figés | **Excellente** (`4,5–4,9 Go` en 4-bit, `Exp #004/#011`) |
| **Hybride Linéaire + Softmax (`3:1` à `7:1`)** | `Qwen3-Next` (GDN), `Nemotron-H` (`2504.03624`), `SSE-H` (`2507.16577`) | État fixe $O(1)$ sur 75 % des couches + KV réduit | État matriciel Delta-Rule mis à jour à chaque token | `4×–10×` plus rapide en long contexte ; `SSE-H 2B` bat des Transformers denses (`64,7` AIME24) ; `Qwen3-Next` à `9,3 %` du coût de `Qwen3-32B` | Les couches linéaires pures saturent en rappel exact (*state-capacity bottleneck*) → nécessitent 15–25 % de Full Attention | **Native** : noyau Metal `mx.core.fast.gated_delta_update` dans MLX (`0.32+`) |
| **Couches *Fast Weight* / TTT Natif** | *Falcon FWA* (`2608.27763`), *LaCT* (`2505.23884`), *Elastic TTT* (`2604.07350`), *Universal TTT* (`2610.05484`) | Poids rapides mis à jour *in-forward* | **Native à la couche** (règle de descente locale) | Adaptation continue sans boucle AdamW externe ; `LaCT` exploite le matériel par gros *chunks* | **Dérive non contrôlée** (*catastrophic forgetting at inference time*, `2604.07350`) sans consolidation élastique | **Forte** (idéal `batch = 1` en mémoire unifiée) |
| **Récursion & Débruitage Latent** | *DRM / SPRM* (`2604.18839`), *TRM* (`2510.04871`), *Huginn* (`2502.05171`) | État latent fixe raffiné en $K$ passes | Profondeur adaptative au moment du test | Multiplie la profondeur effective sans augmenter le nombre de paramètres ; *DRM* bat *TRM* sur ARC-AGI | Coût mémoire à l'entraînement (dépliage sur $K$ pas) ; moins adapté à la génération de texte libre long | **Très forte** (`< 1 Go` pour des cœurs récursifs spécialisés) |
| **Modèle du Monde Latent (`JEPA`)** | *LeWorldModel* (`2603.19312`, NeurIPS 2026), *V-JEPA 2.1* | Espace latent abstrait (non-autorégressif) | Planification MPC en espace latent | **`~15M` paramètres** entraînable sur 1 seul GPU, planification **`48×` plus rapide** que des modèles fondation | Ne génère pas de langage naturel ; dédié à la dynamique physique / états structurés | **Triviale** (`~30 Mo` FP16, tourne même sur CPU) |

---

## 3. Les 4 Percées Architecturales Majeures (2025–2026)

### 3.1 Règle Delta avec porte d'oubli (*Gated DeltaNet*) & Hybrides `3:1`
- **Papiers :** *Gated Delta Networks* ([`arXiv:2412.06464`](https://arxiv.org/abs/2412.06464), ICLR 2025), *DeltaProduct* ([`arXiv:2502.10297`](https://arxiv.org/abs/2502.10297)), *Scaling Linear Attention with Sparse State Expansion (`SSE-H`)* ([`arXiv:2507.16577`](https://arxiv.org/abs/2507.16577), ICLR 2026), *Nemotron-H* ([`arXiv:2504.03624`](https://arxiv.org/abs/2504.03624)), et *Qwen3-Next* (sept. 2025).
- **Mécanisme :** au lieu de stocker tous les couples $(k_t, v_t)$ dans un KV-cache croissant, chaque couche *Gated DeltaNet* maintient une matrice de poids rapides $S_t \in \mathbb{R}^{d_v \times d_k}$ mise à jour à chaque token par une règle delta amortie :
  $$S_t = \alpha_t \, S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top$$
  où $\alpha_t \in (0, 1)$ contrôle l'oubli (hérité de Mamba-2) et $\beta_t$ contrôle l'écriture ciblée (correction d'erreur associative, sans écraser les clés orthogonales). *DeltaProduct* généralise cette mise à jour à $n_h$ réflexions de Householder par token pour améliorer le suivi d'état (*state tracking*).
- **Verdict industriel 2025–2026 :** les architectures **100 % linéaires** échouent sur le rappel exact à très longue portée (capacité finie de $S_t$). En revanche, un **ratio hybride `3:1` à `7:1`** (ex. `Qwen3-Next` : 75 % *Gated DeltaNet* + 25 % attention softmax complète avec *output gating* et RoPE partiel ; `SSE-H 2B` : 1 couche softmax toutes les 5 couches linéaires, obtenant `64,7` sur AIME24 et `51,3` sur AIME25) **surpasse systématiquement** les architectures monolithiques.
- **Intérêt direct pour Lazarus (M5 Pro) :** Apple MLX intègre désormais le noyau Metal natif **`mlx.core.fast.gated_delta_update`** (utilisé par `mlx-lm` pour `Qwen3-Next` et `Kimi Linear`).

### 3.2 *Fast Weight Attention* & *Large Chunk / Elastic TTT*
- **Papiers :** *Test-Time Training Done Right (`LaCT`)* ([`arXiv:2505.23884`](https://arxiv.org/abs/2505.23884), ICLR 2026), *Elastic Test-Time Training* ([`arXiv:2604.07350`](https://arxiv.org/abs/2604.07350)), *Fast Weight Attention for Continual Learning (`Falcon`)* ([`arXiv:2608.27763`](https://arxiv.org/abs/2608.27763), août 2026), *Universal TTT* ([`arXiv:2610.05484`](https://arxiv.org/abs/2610.05484), oct. 2026).
- **Mécanisme :** `Falcon` formalise l'état récurrent comme une mémoire rapide entraînée *pendant la passe avant* : chaque token fournit une paire locale $(x_t, y_t)$ avec plasticité $\beta_t$, oubli $\lambda_t$ et pas normalisé $\eta_t$ garantissant une descente locale stable. `LaCT` regroupe les mises à jour par gros blocs (*chunks* de 2K–4K tokens) pour saturer les unités matricielles matérielles, couplés à une attention à fenêtre glissante locale.
- **Alerte majeure (`2604.07350`) :** *Elastic TTT* montre qu'en flux continu dynamique, des mises à jour `LaCT` purement plastiques souffrent d'une **dérive incontrôlée des poids rapides** (*« catastrophic forgetting at inference time »*) — exactement le phénomène que nous avons observé empiriquement en [Exp #011](./../experiments/011-m5-pro-mlx-lora-skill-bank.md) lors du TTT 2-shot non protégé ! Leur solution (consolidation élastique type EWC après chaque mise à jour) converge directement avec notre **`Pure-Recall Lock`** et notre **`LoRASkillBank`**.

### 3.3 Récursion par Débruitage (*Denoising Recursion Models — DRM & SPRM*)
- **Papier :** *One Step Forward and K Steps Back: Better Reasoning with Denoising Recursion Models* ([`arXiv:2604.18839`](https://arxiv.org/abs/2604.18839), avr. 2026).
- **Mécanisme :** les *Looped Transformers* (`TRM`, `Huginn`) augmentent la profondeur de calcul sans ajouter de paramètres, mais sont difficiles à entraîner sur de longues chaînes de raffinement sans supervision intermédiaire. Les **DRM** corrompent la cible avec un bruit d'intensité $\tau$ puis entraînent le bloc partagé à **débruiter sur $k$ pas récursifs** (alignant entraînement et inférence). La variante **SPRM** (*State Perturbation Recursion Models*) perturbe l'état courant du modèle lui-même à chaque étape, renforçant la robustesse *out-of-distribution* — et **surpasse TRM sur ARC-AGI**.

### 3.4 Modèles du Monde Latents ultra-compacts (*LeWorldModel*)
- **Papier :** *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels* ([`arXiv:2603.19312`](https://arxiv.org/abs/2603.19312), NeurIPS 2026 — Yann LeCun, Randall Balestriero, Mila/NYU/AMI Labs).
- **Mécanisme :** stabilise l'entraînement bout-en-bout d'un JEPA directement depuis les pixels avec seulement **2 termes de perte** (prédiction latente + anti-collapse), pour seulement **`~15 millions` de paramètres** entraînables sur un seul GPU en quelques heures, avec une planification jusqu'à **`48×` plus rapide** que les modèles fondation géants. Cela valide notre choix d'avoir gardé une brique JEPA dédiée ([Exp #006](../experiments/006-stage4-local-jepa-world-model.md)) plutôt que de tout demander à un LLM autorégressif.

---

## 4. Questions de Recherche & Réponses Basées sur la Littérature (Q&R)

### Q-A1 : Le Transformer est-il vraiment « mort », ou doit-il être hybridé ?
- **Réponse sourcée :** **Non, il n'est pas remplacé par du 100 % linéaire — il est hybridé.** Les études mécanistes de 2026 (*Rethinking the Role of Efficient Attention in Hybrid Architectures*, [`arXiv:2606.15378`](https://arxiv.org/abs/2606.15378), EMNLP 2026 ; *HyTRec*, [`arXiv:2602.18283`](https://arxiv.org/abs/2602.18283) ; *Qwen3-Next*) prouvent toutes la même chose : une mémoire linéaire à état fixe finit par saturer sur la récupération exacte (*state-capacity bottleneck*), tandis que les *retrieval heads* émergent dans les couches d'attention softmax complète. Le consensus 2026 est le **ratio `3:1` à `7:1`** (75–85 % de couches linéaires/DeltaNet pour la vitesse et la mémoire en ligne + 15–25 % de Full Attention — idéalement avec *NoPE* ou *partial RoPE* — pour le rappel exact).
- **Conséquence pour Lazarus :** ne pas jeter l'attention softmax, mais évaluer des backbones **hybrides `Gated DeltaNet + GQA`** (natifs en Apple MLX) face aux Transformers denses (`Qwen2.5-7B` / `Qwen3-8B`).

### Q-A2 : Une couche à poids rapides natifs (*Gated DeltaNet* / *Falcon FWA*) remplace-t-elle notre `LoRASkillBank` ?
- **Réponse sourcée :** **Non, les deux opèrent à des échelles de temps complémentaires.** Une couche *Gated DeltaNet* ou *Falcon FWA* (`2608.27763`) stocke une **mémoire de travail rapide intra-session** ($S_t$, taille fixe $O(d^2)$, qui oublie progressivement via $\alpha_t$ et dérive si on pousse trop loin — cf. *Elastic TTT* `2604.07350`). À l'inverse, notre [`LoRASkillBank`](../src/lazarus_cl/lora_skill_bank.py) offre une **mémoire procédurale modulaire persistante sur disque** (`1–3,25 Mo` FP16/compétence, rappel exact `< 500 ms`, isolation stricte par Ancre Zéro `Canary Δ = 0,0000`).
- **Conséquence pour Lazarus :** la vraie synergie est à **2 étages** : *Gated DeltaNet / Fast-Weight layer* pour l'adaptation fluide en temps réel **au sein de la passe avant**, + `LoRASkillBank` pour archiver, composer et rappeler des compétences stables d'une journée ou d'un projet à l'autre.

### Q-A3 : Pourquoi le *on-device* (Mac M5 Pro / mobile) pourrait-il battre le cloud sur l'apprentissage continu ?
- **Réponse sourcée :** Pour une raison purement physique de *serving* (documentée par *RW-TTT* `2605.28053` et les travaux *SketchSSM* `2609.33051` / *On-Device Intelligence* NeurIPS 2026) : les data centers cloud rentabilisent leurs GPU en servant des centaines d'utilisateurs **en parallèle dans le même batch avec des poids identiques figés**. Dès que chaque utilisateur possède ses propres poids rapides évolutifs (ou son propre état récurrent massif), le *batching* GPU devient coûteux en bande passante mémoire. Sur un MacBook Pro M5 Pro (`batch = 1`, `307 Go/s` de mémoire unifiée dédiée), modifier des poids locaux en temps réel ne pénalise personne d'autre et garde 100 % des données privées.

### Q-A4 : Peut-on vraiment atteindre un niveau « expert » avec un petit modèle (`< 10B`) sans milliards de dollars de pré-entraînement ?
- **Réponse sourcée :** **Uniquement sur des domaines ciblés et grâce à trois leviers combinés, pas par magie.**
  1. **Profondeur au moment du test** (*DRM/SPRM* `2604.18839`, *TRM* `2510.04871`, *SSE-H 2B* `2507.16577` qui atteint `64,7` sur AIME24).
  2. **Séparation savoir statique / raisonnement** (*DeepSeek Engram* `2601.07372`, *Cartridges* `2506.06266`, notre `LoRASkillBank` `Exp #011`) : un petit modèle n'a pas besoin de mémoriser tout Wikipédia dans ses poids denses.
  3. **Modèles du monde compacts spécialisés** (*LeWorldModel* `2603.19312` : `15M` params suffisent pour planifier `48×` plus vite sur la physique).
  - *Limite honnête :* sur la culture générale ouverte et le raisonnement multi-domaines sans outil, un 7B–8B local ne remplace pas encore un modèle frontière cloud, mais il peut devenir **spécialisé et adaptatif sur l'environnement de son utilisateur**.

### Q-A5 : Pourquoi l'entraînement récursif (*DRM/SPRM*) est-il pertinent pour notre plafond `2-Hop OOD` d'Exp #010 ?
- **Réponse sourcée :** En [Exp #010](../experiments/010-lazarus-v4-relational-slot-attention.md), notre cœur relationnel `v4` (`49K` params) a bien prouvé un gain de profondeur (`K=4 > K=1` : `+4,73 pts` d'AUC), mais plafonnait à `~45 %` sur des règles 2-sauts strictement OOD parce que le réseau n'avait aucune supervision sur ses états intermédiaires. Les *Denoising Recursion Models* (`2604.18839`) et *SPRM* montrent précisément qu'entraîner un bloc récursif à **récupérer depuis des états intermédiaires perturbés** crée un curriculum implicite qui débloque la généralisation OOD sur ARC-AGI.

### Q-A6 : Quels sont les pièges connus des architectures *Gated DeltaNet* en fine-tuning / TTT sur Apple MLX ?
- **Réponse sourcée :** Deux points très concrets issus des *issues* réelles de `mlx-lm` (fin 2025 – oct. 2026) :
  1. Le temps par pas d'entraînement augmente linéairement avec le nombre de couches *GatedDeltaNet* entraînées (`mlx-lm #1956`), ce qui favorise des adaptateurs ciblés sur un sous-ensemble de couches (exactement comme notre `target_layers=8`).
  2. La gestion de l'état `cache` / `state` entre passe d'inférence et passe de gradient doit être initialisée proprement (pas de réutilisation silencieuse d'un état obsolète d'un régime précédent).

### Q-A7 : Comment éviter la dérive en apprentissage continu *in-forward* (*Elastic TTT* vs *Pure-Recall Lock*) ?
- **Réponse sourcée :** *Elastic TTT* (`2604.07350`) et notre [Exp #011](../experiments/011-m5-pro-mlx-lora-skill-bank.md) convergent vers la même loi : **la plasticité permanente sans frein détruit les représentations maîtrisées**. Deux garde-fous complémentaires s'imposent :
  - **En adaptation continue courte :** une pénalité de rappel élastique vers l'ancre (type EWC / *ridge shrinkage* $\lambda_t$ dans *Falcon FWA*).
  - **Au retour sur une compétence connue :** un verrou strict (`Pure-Recall Lock`, `0` pas si la perte sonde est `< 0,25` nats) pour ne jamais écraser un adaptateur déjà convergé avec un micro-batch de 2 exemples.

### Q-A8 : Quelle est l'architecture cible la plus réaliste pour un « petit moteur continu local `≤ 16 Go` » en 2027 ?
- **Réponse de synthèse :** Ce n'est **ni** un Transformer géant monolithique, **ni** un RNN linéaire pur : c'est une **architecture hybride modulaire à 3 vitesses** :
  1. **Backbone hybride `3:1` (3B–9B 4-bit)** : ~75 % couches *Gated DeltaNet* (mémoire de travail rapide $O(1)$ native sur MLX) + ~25 % *Full Attention* (rappel exact et *retrieval heads*).
  2. **Banque de compétences persistantes (`LoRASkillBank` FP16, `1–3 Mo`/skill)** : mémoire procédurale modulaire avec *Zero-Delta Anchor* (`Canary Δ = 0,0000`), composition linéaire et `Pure-Recall Lock`.
  3. **Modules spécialisés ultra-compacts (`< 50 Mo`)** : cœur récursif type *Lazarus v4 + SPRM* pour le raisonnement structuré, et modèle du monde latent type *JEPA / LeWorldModel* pour la planification hors-texte.

---

## 5. Candidats Concrets pour l'Étape Suivante (`Exp #012` — à arbitrer)

À partir de ces réponses, 3 expériences falsifiables se détachent naturellement pour la suite du projet :
1. **Exp #012A — Couche *Gated Delta-Rule* native vs Attention `v4` (CPU / PyTorch, rapide) :** comparer notre moteur `Lazarus v4` (`49K` params) à une variante intégrant une **couche à poids rapides *Delta-Rule* en passe avant** (sans boucle AdamW externe) sur l'arène à règles changeantes (`Exp #008/#010`), pour mesurer si la plasticité native bat, complète ou plafonne face au TTT bi-niveau.
2. **Exp #012B — *SPRM* (perturbation d'état récursif) sur le plafond `2-Hop OOD` :** tester si l'entraînement par perturbation d'état inspiré de `arXiv:2604.18839` fait franchir à `Lazarus v4` son plafond actuel de `~45 %` en 2-Hop OOD.
3. **Exp #012C — Benchmark M5 Pro MLX d'un backbone hybride *Gated DeltaNet* + `LoRASkillBank` :** comparer sur ton MacBook Pro M5 Pro (`≤ 16 Go`) un modèle hybride natif MLX (utilisant `mx.core.fast.gated_delta_update`) contre `Qwen2.5-7B-4bit` / `Qwen3-8B-4bit` en vitesse, RAM et capacité d'adaptation en continu.
