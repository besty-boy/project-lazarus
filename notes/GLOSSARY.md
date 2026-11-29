# Lexique & Concepts ML — Project Lazarus

Ce fichier rassemble **tous les termes et mécanismes ML** décortiqués au fil de nos lectures et questions, expliqués simplement et avec rigueur.

---

## Cycle de vie d'un LLM

### Paramètres (poids)
Les milliards de nombres décimaux (ex. `3B` = 3 milliards, `100B` = 100 milliards) stockés dans le réseau de neurones. Leur nombre est **fixé dès la conception de l'architecture**, avant tout entraînement.

### Token
L'unité de base lue et produite par un LLM (un mot, un morceau de mot, un chiffre ou un signe de ponctuation). En français/anglais, 1 token ≈ 3 à 4 caractères en moyenne. Un **tokenizer** convertit le texte en identifiants numériques de tokens.

### Pre-training (Pré-entraînement)
La première grande phase d'entraînement (~90–99 % du coût total). Elle **n'augmente pas** le nombre de paramètres : elle part de poids aléatoires et les ajuste en faisant prédire le prochain token sur des milliers de milliards de tokens (web, livres, code, maths). Le modèle réalise ainsi une **compression statistique** de la langue et des connaissances → on obtient un **modèle de base (*base model*)**.

### Post-training (SFT + RL)
La phase qui transforme un modèle de base en assistant utile, **sans ajouter de paramètres** (un modèle 3B reste un 3B) :
- **SFT (*Supervised Fine-Tuning*) :** on lui montre des exemples de bonnes conversations / résolutions pour lui apprendre le format attendu.
- **RL (*Reinforcement Learning* — RLHF, DPO, GRPO…) :** le modèle essaie de répondre seul et reçoit une récompense (+1 si juste, -1 si faux), ce qui affine ses poids pour mieux raisonner et suivre les instructions.

### LoRA (*Low-Rank Adaptation*)
Technique de fine-tuning légère qui entraîne de minuscules matrices additionnelles (~0,5–2 % de paramètres en plus) au lieu de modifier tout le modèle. Une fois entraînées, on peut les fusionner dans les poids d'origine : la taille finale du modèle ne change pas.

### Inférence
L'utilisation du modèle une fois entraîné : ses poids sont **figés**, il ne fait que calculer des réponses à partir de nos prompts.

---

## Physique de l'inférence & Architecture

### Autorégression
Mode de fonctionnement des LLMs classiques : chaque token est généré **un par un**, de gauche à droite, en dépendant de tous les tokens précédents :
$$P(x_1, \dots, x_n) = \prod_{t=1}^{n} P(x_t \mid x_1, \dots, x_{t-1})$$

### Prefill vs Decode (TTFT vs TPS)
- **Prefill (lecture du prompt) :** tous les tokens d'entrée sont traités en parallèle → limité par la **puissance de calcul** (*compute-bound*). Mesuré par le **TTFT (*Time to First Token*, en ms)**.
- **Decode (génération de la réponse) :** les tokens sortent un par un, en relisant tous les poids + le KV-cache en RAM à chaque token → limité par la **bande passante mémoire** (*memory-bandwidth bound*). Mesuré par le **TPS (*Tokens Per Second*)**.

### KV-Cache (*Key-Value Cache*)
Mémoire temporaire qui stocke les calculs intermédiaires (Clés et Valeurs d'attention) des tokens déjà traités pour ne pas tout recalculer à chaque nouveau token. Plus le contexte est long, plus le KV-cache grossit (jusqu'à >80 % de la RAM en très long contexte).

### GQA (*Grouped-Query Attention*)
Variante moderne du mécanisme d'attention où plusieurs têtes *Query* partagent les mêmes têtes *Key/Value*. Réduit fortement la taille du KV-cache et accélère le décodage sans perte notable de qualité.

### Quantification (FP16 → INT8 / INT4 / 1.58-bit)
Réduction de la précision numérique des poids (et parfois du KV-cache), par exemple passer de nombres sur 16 bits (`float16`, 2 octets) à 4 bits (`int4`, 0,5 octet). Divise par ~4 la mémoire occupée et accélère le décodage (moins d'octets à transférer depuis la RAM).

### Activations
Les valeurs numériques intermédiaires qui circulent à travers les couches du réseau lorsqu'il traite un texte en entrée (dans $Y = W \cdot X$, $W$ sont les **poids** figés et $X$ sont les **activations**).

### Jeu de calibration
Un tout petit échantillon de textes passé dans le modèle (sans le ré-entraîner) pour observer la distribution des activations — utilisé par exemple par AWQ pour repérer le 1 % de poids critiques à protéger.

### PTQ vs QAT vs QLoRA
- **PTQ (*Post-Training Quantization*, ex. AWQ) :** on quantifie le modèle *après* l'entraînement, sans le ré-entraîner.
- **QAT (*Quantization-Aware Training*, ex. BitNet) :** on simule l'arrondi *pendant* l'entraînement (avec des poids maîtres en `FP16/32` en coulisses pour accumuler les petits pas de gradient), afin que le modèle apprenne à être performant malgré ses poids quantifiés.
- **QLoRA (*Quantized LoRA*) :** on quantifie le modèle de base en 4-bit pour économiser la RAM, on le fige, et on entraîne de petits adaptateurs LoRA en `FP16` par-dessus.

### Oubli catastrophique (*Catastrophic Forgetting*)
Phénomène où un modèle qui subit un ré-entraînement trop agressif ou trop étroit (ou des boucles répétées) perd progressivement ses compétences générales antérieures.

### Poids ternaires (1,58-bit / BitNet)
Poids restreints aux 3 valeurs `{-1, 0, +1}` ($\log_2(3) \approx 1{,}58\text{ bit}$). Remplace les multiplications flottantes par de simples additions/soustractions d'entiers, réduisant fortement la mémoire et la consommation énergétique.

### Perplexité (*Perplexity*, PPL)
Métrique standard mesurant à quel point un modèle de langage est « surpris » par un texte de référence. **Plus la perplexité est basse, mieux le modèle prédit le texte.** Utile pour détecter rapidement si une quantification dégrade un modèle, mais ne suffit pas à elle seule pour mesurer le raisonnement.

### Outliers (valeurs extrêmes / aberrantes)
Quelques valeurs beaucoup plus grandes que la moyenne dans les activations ou le KV-cache d'un LLM. Elles sont la raison principale pour laquelle un arrondi naïf (quantification) dégrade un modèle : quelques outliers étirent toute l'échelle numérique et écrasent la précision des autres valeurs.

### Batch Size
Nombre de requêtes (ou de séquences) traitées simultanément en parallèle par le modèle. En usage local personnel sur Mac/téléphone, on est presque toujours en **`batch = 1`** (un seul utilisateur), ce qui rend le décodage fortement limité par la bande passante mémoire.

---

## Accélération & Raisonnement

### Speculative Decoding
Méthode de génération multi-tokens sans perte de qualité : un petit modèle brouillon ($M_q$) propose $\gamma$ tokens rapidement, puis le gros modèle ($M_p$) les vérifie **en une seule passe parallèle** via une règle probabiliste d'acceptation/rejet.

### Test-Time Compute
Fait de dépenser plus de calcul **au moment de l'inférence** (réfléchir plus longtemps, générer plusieurs pistes, s'auto-corriger) pour améliorer la qualité d'un modèle sans augmenter sa taille.

### PRM (*Process Reward Model*), Best-of-N & Beam Search
- **PRM :** modèle « juge » qui note chaque étape intermédiaire d'un raisonnement (et pas seulement la réponse finale).
- **Best-of-N :** générer $N$ réponses indépendantes et garder la meilleure.
- **Beam Search :** avancer étape par étape en ne conservant que les meilleures branches selon le PRM.
