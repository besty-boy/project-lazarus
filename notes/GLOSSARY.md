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

---

## Apprentissage en Continu & Auto-Adaptation (*Continual Learning*)

### Dilemme Stabilité–Plasticité (*Stability–Plasticity Dilemma*)
Compromis fondamental de tout système qui apprend en continu : une trop grande **plasticité** permet d'assimiler vite de nouvelles informations mais écrase les anciennes (oubli catastrophique) ; une trop grande **stabilité** protège le passé mais empêche d'apprendre.

### Fast Weights & Test-Time Training (TTT / Titans)
Petits poids neuronaux mis à jour **pendant l'inférence** (en quelques millisecondes) grâce à un signal de **surprise** (erreur de prédiction / gradient local), un **momentum** et une **porte d'oubli adaptative**. Agissent comme une mémoire de travail plastique sans toucher aux poids principaux du modèle.

### Surprise (*Surprisal*)
Mesure quantitative de la nouveauté d'une information pour le modèle (perte de cross-entropie ou norme du gradient de mémoire associative). Une surprise élevée indique une lacune ou un fait nouveau qui mérite d'être stocké en mémoire épisodique et consolidé.

### O-LoRA (*Orthogonal Low-Rank Adaptation*)
Variante de LoRA qui contraint chaque nouvel adaptateur $A_t$ à être orthogonal aux adaptateurs précédents ($\|A_t^\top A_i\|_F^2 \approx 0$), isolant géométriquement les connaissances pour limiter les interférences.

### SDFT (*Self-Distillation Fine-Tuning*)
Méthode d'apprentissage continu *on-policy* : une copie EMA du modèle conditionnée par la nouvelle démonstration (l'**Enseignant**) guide le modèle sans contexte (l'**Élève**) via la divergence **Reverse KL** sur ses propres générations. Réduit drastiquement l'oubli catastrophique par rapport au SFT classique.

### Self-Edit (SEAL)
Mécanisme où le modèle transforme lui-même un texte brut ou une expérience en « fiche de révision » optimisée (faits atomiques, paires Q/R, directives de mise à jour) avant d'appliquer un fine-tuning sur ses propres poids.

### Cycle Éveil / Sommeil (*Wake / Sleep Consolidation*)
Organisation bio-inspirée du cycle de vie d'un modèle continu :
- **Éveil (*Wake*) :** interaction en temps réel, mise à jour de la mémoire rapide (*fast weights*) et capture des épisodes surprenants dans un tampon épisodique (*hippocampe*).
- **Sommeil (*Sleep*) :** consolidation hors-ligne **NREM** (transfert des souvenirs épisodiques vers les poids lents via O-LoRA + SDFT + Replay) et **Rêve REM** (répétition synthétique croisée), protégée par un *stability canary*.

### Backward Transfer (BWT) & Model Collapse
- **BWT :** mesure de l'oubli catastrophique après apprentissage de nouvelles tâches. Un BWT de `0` signifie zéro oubli ; un BWT positif indique que les nouvelles tâches ont même amélioré les anciennes ; un BWT très négatif signale un oubli sévère.
- **Model Collapse :** dégradation progressive d'un modèle qui s'entraîne en boucle sur ses propres générations non vérifiées (amplification d'hallucinations). Évité par ancrage factuel, filtrage de surprise et *stability canary*.

### Métacognition Architecturale (*Knowing-Doing Gap*)
Capacité d'un modèle à détecter objectivement ses propres limites non pas en « se demandant s'il est sûr » (peu fiable), mais en mesurant des signaux mesurables : **entropie des logits**, **variance de self-consistency**, et **retour d'un vérificateur**.

### Self-Play Zéro-Donnée (AZR / R-Zero) & *Learnability*
Paradigme où un même modèle joue le rôle de **Proposeur** (invente des sous-problèmes ciblant ses lacunes) et de **Résolveur**, ancrés dans un vérificateur (ex. exécuteur Python). Un exercice a une forte *learnability* s'il se situe dans la zone proximale de développement (ni trivial, ni impossible).

### Système 0 / Système 1 / Système 2 (Cristallisation)
- **Système 2 :** raisonnement lent, délibératif et coûteux (exploration, tests, TTT) utilisé face à l'inconnu.
- **Système 1 :** réponse rapide en une seule passe dans les poids consolidés (distillation S2 → S1 pendant le Sommeil).
- **Système 0 :** compétence/programme déterministe vérifié stocké dans une *Skill Library* (distillation S2 → S0, coût quasi nul et zéro oubli).

### Inférence Active (*Active Inference* / Énergie Libre)
Cadre issu des neurosciences (Karl Friston) où un agent choisit ses actions d'exploration pour minimiser son incertitude épistémique (maximiser le gain d'information utile à l'objectif).

---

## Moteurs de Raisonnement Continu, Méta-Apprentissage & Plasticité

### Méta-Apprentissage Bi-Niveau (*Inner / Outer Loop*, TTT-E2E)
Paradigme où le pré-entraînement (*outer loop*) n'optimise plus les poids $\theta_0$ pour répondre au mieux « à froid », mais pour **apprendre le plus vite possible après $K$ pas de gradient au moment du test** (*inner loop*). C'est la clé mathématique de **TTT-E2E (`arXiv:2512.23675`)** : le modèle apprend *comment apprendre* pendant l'inférence.

### In-Place TTT (*Test-Time Training en Place*)
Méthode (`arXiv:2604.06169`) qui transforme directement les matrices finales (*down-projection*) des blocs MLP déjà présents dans un Transformer en **poids rapides** mis à jour par *chunks* pendant l'inférence — sans ajouter aucune couche ni paramètre supplémentaire.

### Profondeur Récurrente / Raisonnement Latent Récursif (*Recurrent Depth*, Huginn, TRM)
Architecture où un petit bloc neuronal est **bouclé plusieurs fois sur lui-même** dans l'espace latent continu avant de produire une réponse, permettant à un modèle très compact (7M dans **TRM** `2510.04871`, 3,5B dans **Huginn** `2502.05171`) d'exécuter un calcul profond équivalent à un modèle bien plus grand sans allonger la chaîne de pensée textuelle.

### Fonction de Valeur Interne (*Internal Value Function*)
Critique interne $V_\phi(s_t, z_t)$ qui évalue en continu si une trajectoire de raisonnement ou d'action est prometteuse ou déraille **avant** qu'une récompense externe n'arrive. Analogue fonctionnel des émotions biologiques (thèse mise en avant par Ilya Sutskever en novembre 2025) pour guider la généralisation en très peu d'exemples.

### Perte de Plasticité (*Loss of Plasticity*) & *Continual Backpropagation*
Dégradation progressive et irréversible de la capacité d'un réseau de neurones à apprendre de **nouvelles** tâches au fil d'un entraînement prolongé (neurones dormants, normes de poids excessives, têtes d'attention paresseuses — *Nature* 2024, `arXiv:2606.24752`). Distincte de l'oubli catastrophique (perte du passé). Combattue par **Continual Backpropagation** (réinitialisation sélective des unités les moins utiles) et *Shrink-and-Perturb*.

### Hyperréseau (*Doc-to-LoRA* / *Context-to-LoRA*)
Réseau méta-entraîné qui génère les poids (ex. un adaptateur LoRA) d'un autre réseau **en une seule passe avant** (< 1 s) à partir d'un document ou d'un contexte (`arXiv:2602.15902`), amortissant ainsi le coût d'une descente de gradient au moment du test.

### *Read-Write Serving* (`RW-TTT`)
Problème système posé par les modèles dont les poids mutent pendant l'inférence (`arXiv:2605.28053`) : dans un cloud multi-locataires, des poids modifiés par chaque utilisateur cassent le *batching* statique partagé. En exécution locale *on-device* (`batch = 1`), chaque utilisateur possède nativement son propre état mutable privé sans contention.

### SVF (*Singular Value Fine-tuning* / Transformer²)
Méthode d'auto-adaptation en temps réel proposée par Sakana AI (`arXiv:2501.06252`) qui décompose les matrices de poids par SVD et ajuste uniquement des **vecteurs experts sur leurs valeurs singulières**. En 2 passes à l'inférence (diagnostic de tâche → mélange d'experts SVF), le modèle se reconfigure avec beaucoup moins de paramètres que LoRA.

### CTM & CMM (*Continuous Thought / Memory Machines*)
Architectures bio-inspirées de Sakana AI (`arXiv:2505.05522`, `2610.07907`) réintroduisant le **temps interne** : chaque neurone possède son propre micro-modèle temporel (*NLM*) et la représentation décisionnelle repose sur la **synchronisation neuronale** dans le temps, couplée dans CMM à des mémoires matricielles rapides/lentes distinctes.

### MIRAS & ATLAS (Mémoire Associative Unifiée)
Cadre théorique unifié de Google Research (2025–2026, `arXiv:2505.23735`) démontrant que Transformers, DeltaNet, TTT et Titans sont des cas particuliers de **mémoire associative en ligne** définis par 4 axes : architecture mémoire, biais attentionnel, porte de rétention et algorithme d'optimisation (règle *Omega* sur fenêtre glissante dans ATLAS).

### Cartridges (*Compaction KV Continue* / ACCORDION)
Technique de Stanford HazyResearch (`arXiv:2506.06266`, ICLR 2026) qui compresse des corpus ou historiques massifs en minuscules **KV-caches préfixes entraînables** par auto-étude (*self-study*), réduisant la RAM jusqu'à ~39× tout en permettant la **composition modulaire** de plusieurs cartouches sans ré-entraînement.

### Mémoire Conditionnelle *Engram* (DeepSeek)
Module de mémoire statique en lookup $O(1)$ (`arXiv:2601.07372`) séparant physiquement le stockage de motifs/faits figés du calcul dynamique de raisonnement, permettant même le déchargement sur RAM hôte ou disque pour les appareils contraints.

### *Coconut* (*Chain of Continuous Thought*)
Méthode de raisonnement latent continu de Meta FAIR (`arXiv:2412.06769`) qui réinjecte le dernier état caché directement comme « pensée » vectorielle sans passer par des tokens texte, autorisant une exploration parallèle en largeur dans l'espace continu.

### Sonde de Valeur Mécaniste OOD (`MechanisticValueProbe`) & Expérimentation Épistémique Active
Mécanisme original introduit dans **Lazarus v3** : au lieu d'alimenter un critique de valeur avec les coordonnées brutes $z$ (qui surapprennent la géométrie des règles vues à l'entraînement), la sonde n'observe que des **signatures géométriques invariantes au domaine** (consistance sous micro-perturbations latentes, énergie poids rapides vs lents, cohérence paramétrique-épisodique, vélocité de trajectoire, maturité du régime). Son incertitude $1 - V_{\text{mech}}(x)$ pilote ensuite l'**expérimentation épistémique active**, qui choisit délibérément les plateaux les plus informatifs à tester pour découvrir une règle inédite en moins de tours.

### Banque de Compétences en Poids Rapides (`FastWeightSkillBank`) & Mélange de Boltzmann
Mécanisme original introduit dans **Lazarus v3** : cristallise automatiquement les deltas de poids rapides maîtrisés $\Delta W_m$ (`~33 Ko`/compétence en FP32) avec déduplication cosinus. Lors d'un changement de régime non annoncé, évalue chaque compétence archivée **plus l'ancre vierge $\Delta W_0 = 0$** sur les 2–4 premières observations et initialise les poids rapides par **mélange compositionnel de Boltzmann** $\Delta W_{\text{init}} = \sum_m \pi_m \Delta W_m$ (rappel 1-shot sur retour de règle, transfert positif sur règle mutée hybride, et zéro transfert négatif sur règle étrangère grâce à $\Delta W_0$).

### Récursion à Bornage Spectral & Arrêt Adaptatif Guidé par Valeur (`SpectralStepGatedCore` + `ValueGuidedAdaptiveHalting`)
Mécanisme original de **Lazarus v3** résolvant le *paradoxe Profondeur–Conditionnement* d'Exp #008B : amortit chaque boucle récursive par $1/\sqrt{K}$, applique un plafonnement différentiable de norme de Frobenius $\rho$ sur $\Delta W_{\text{fast}}$, apprend des portes d'injection de poids rapides par étape $\gamma_k \in (0, 1)$, et autorise un **arrêt anticipé adaptatif** dès que la sonde mécaniste juge la prédiction convergée — réservant toute la profondeur $K=4$ aux règles compositionnelles difficiles (2-sauts).


