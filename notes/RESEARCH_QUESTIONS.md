# Questions de Recherche & Hypothèses — Project Lazarus

Ce document rassemble les questions scientifiques que nous voulons tester expérimentalement. Chaque question sera reliée à une ou plusieurs expériences chiffrées dans `experiments/`.

---

## Les 4 dimensions mesurées

Pour éviter les conclusions incomplètes, chaque expérience cherche à évaluer tout ou partie de ces 4 axes :
1. **Vitesse :** *Time to First Token* (TTFT, en ms) et *Tokens Per Second* (TPS, en tok/s).
2. **Mémoire :** Pic de mémoire unifiée active (Go), toujours sous le plafond de **16 Go**.
3. **Qualité :** Perplexité et/ou score sur des mini-évaluations reproductibles (raisonnement, code, suivi de format).
4. **Économie / Énergie :** Puissance consommée (Watts) et coût énergétique par token (**Joules / token** ou **tokens / Joule**).

---

## Questions ouvertes

### Q1 — Où se situe le vrai « point idéal » (sweet spot) sur Mac 24 Go (plafond 16 Go) ?
- **Hypothèse :** En génération mono-utilisateur (`batch=1`), la vitesse (TPS) est dictée presque linéairement par la **bande passante mémoire** divisée par la taille des poids en mémoire. Un modèle 7B–9B en 4-bit devrait offrir le meilleur équilibre vitesse/intelligence, tandis qu'un 14B–20B s'approche de la limite de confort.
- **Statut : Validée (Exp #004 & #007).** Sur M5 Pro (307 Go/s), `Qwen2.5-7B-4bit` tourne à **58,9 tok/s** (`97 ms` TTFT, `3,99 Go` Éveil / `6,17 Go` pic Sommeil) et `Qwen3-8B-4bit` à **55,5 tok/s** (`4,29 Go` Éveil / `6,22 Go` pic Sommeil), laissant ~10 Go de marge sous le plafond de 16 Go.

### Q2 — Jusqu'où peut-on quantifier avant que le modèle ne s'effondre ?
- **Hypothèse :** Passer de FP16 → 8-bit → 4-bit réduit drastiquement la RAM et accélère le décodage avec très peu de perte de qualité, mais descendre à 3-bit ou 2-bit provoque une dégradation rapide sur les tâches de raisonnement et de code (plus vite que sur la simple perplexité).
- **À tester :** Même modèle en 8-bit, 4-bit, 3-bit, 2-bit → tracer la courbe Pareto (Qualité vs TPS vs RAM).

### Q3 — Quel est l'impact réel du KV-Cache sur les longs contextes ?
- **Hypothèse :** Même si les poids d'un modèle 8B 4-bit ne pèsent que ~5 Go, un long contexte peut faire exploser la RAM et ralentir fortement le TTFT et le TPS. La quantification du KV-cache devrait permettre de garder le budget sous 16 Go.
- **À tester :** Mesurer RAM, TTFT et TPS à 512, 2k, 8k, 16k, 32k tokens avec KV-cache FP16 vs quantifié.

### Q4 — Un petit modèle peut-il battre un plus gros grâce au *Test-Time Compute* ?
- **Hypothèse :** Sur des problèmes vérifiables (maths, code, logique), un modèle 3B générant plusieurs tentatives (*best-of-N* ou réflexion structurée) pourrait égaler ou dépasser un 14B en un seul passage, pour un budget énergétique comparable ou inférieur.
- **À tester :** Comparer `3B × N tentatives` vs `14B × 1 tentative` en précision, temps total et Joules consommés.

### Q5 — Le *Speculative Decoding* vaut-il le coup sur Apple Silicon en `batch=1` ?
- **Hypothèse :** Sur mémoire unifiée en `batch=1`, charger un modèle brouillon (ex: 0.5B–1B) à côté d'un modèle cible (ex: 8B–14B) ajoute un peu de RAM mais peut accélérer la génération de 1.5× à 2.5× sur du texte structuré/code sans perte de qualité.
- **À tester :** Mesurer le taux d'acceptation des tokens et le gain réel en TPS et en Joules/token.

### Q6 — Que valent réellement les modèles « taille smartphone » (0.5B – 3B) ?
- **Hypothèse :** Un modèle 1B–3B généraliste reste limité en culture générale, mais une fois **spécialisé** (fine-tuning LoRA ou distillation sur une tâche précise), il peut devenir redoutablement efficace et économique (quelques Joules par réponse).
- **À tester :** Évaluer un 1B–3B *zero-shot* vs *LoRA fine-tuné* (entraîné en MLX ou sur Colab).

### Q7 — Comment un petit modèle (≤ 16 Go RAM sur M5 Pro) peut-il apprendre en continu sans oubli catastrophique ?
- **Hypothèse :** Le fine-tuning séquentiel naïf détruit les tâches antérieures (*Backward Transfer* fortement négatif). En combinant une **mémoire rapide surprise-gated** (style Titans) pendant l'éveil avec une **consolidation hors-ligne (Sommeil)** combinant **O-LoRA** (sous-espaces orthogonaux), **SDFT** (auto-distillation *on-policy* par EMA Teacher) et **Replay épisodique**, un SLM 7B–8B 4-bit (ou un petit Transformer de test) doit absorber de nouvelles connaissances tout en conservant >90 % de ses acquis antérieurs sous le plafond de 16 Go.
- **Statut : Validée (Exp #001, #004 & #007).** Sur 4 domaines séquentiels, `Lazarus-CL` atteint **100 %** d'exactitude moyenne et **`BWT = +4,2 %`** (vs `-100 %` en LoRA standard). Sur `Qwen2.5-7B-4bit` MLX avec Replay équilibré 1:1 (`Exp #007`), les 2 cycles de Sommeil sont acceptés avec **97,5 %** de rétention rétroactive en `6,17 Go` de pic RAM.

### Q8 — Un SLM peut-il s'auto-enseigner de façon fiable (auto-édition SEAL + Rêve REM) sans *Model Collapse* ?
- **Hypothèse :** En générant ses propres *self-edits* (faits atomiques + Q/R) uniquement sur les épisodes à forte **surprise**, puis en filtrant ces auto-éditions via une vérification d'ancrage et un *stability canary* (rollback automatique si la perte sur un jeu de rétention se dégrade), un SLM peut s'améliorer seul en continu sans dériver.
- **Statut : Validée (Exp #002, #004 & #007).** Rejet d'auto-éditions hallucinées vérifié, réduction de surprise `-93,6 %`, et **rollback Canary automatique** observé aussi bien sur lot empoisonné (`Exp #002`) qu'en conditions réelles sur `Qwen2.5-7B` (`Exp #004`) et `Qwen3-8B` (`Exp #007`), préservant **100 %** des acquis antérieurs.

### Q9 — Un petit modèle peut-il exécuter seul la boucle `Problème → Identification → Apprentissage → Solution` sans qu'on lui fournisse la réponse ?
- **Hypothèse :** En couplant un **moniteur métacognitif architectural** (entropie + vérificateur) à un **proposeur d'auto-curriculum** (style AZR / R-Zero) ancré dans un vérificateur local, un SLM initialement incapable de résoudre une nouvelle famille de problèmes (0 % en Système 1) peut identifier sa lacune, s'auto-générer des exercices ciblés, apprendre la règle, puis résoudre des instances **jamais vues** de cette famille.
- **Statut : Validée (Exp #003, #004 & #007).** `LazarusMind` passe de `0 %` à **100 %** (21/21) sur 4 familles de règles cachées ; sur code Python libre, `Qwen2.5-7B` et `Qwen3-8B` atteignent **4/4 (100 %)** en `< 8,5 s` après ajout du chat template natif et de la détection anti-fixation (`Exp #007`).

### Q10 — La double cristallisation (Système 2 → Système 1 + Système 0) réduit-elle réellement le coût de calcul futur ?
- **Hypothèse :** Après avoir résolu et consolidé une nouvelle classe de problèmes en Système 2, le modèle doit pouvoir résoudre les instances suivantes directement en **Système 1** (1 seule passe dans les poids consolidés) ou **Système 0** (compétence vérifiée dans `SkillLibrary`), réduisant drastiquement les appels coûteux au Système 2 tout en maintenant la rétention des compétences antérieures.
- **Statut : Validée (Exp #003).** Escalade Système 2 ramenée à **19 %** (1 seule fois par famille) avec une accélération **×37 596** (`117,5 ms → 0,003 ms`) sur M5 Pro.

### Q11 — Comment apprendre dans le flou (sans `assert`) et désapprendre une erreur ancrée sans tout casser ?
- **Hypothèse :** Un juge multi-critères (ancrage + auto-cohérence + pertinence + clarté) couplé à l'inférence active doit savoir demander une preuve en cas d'incertitude ; la révision de croyances doit combiner purge épisodique (*superseding*) et désapprentissage contrastif borné par hinge + protection SDFT Reverse-KL sur les ancres.
- **Statut : Validée sur prototype (Exp #005).** **100 % (6/6)** sur le juge flou & inférence active ; **100 %** d'erreurs ancrées supprimées et **100 %** de rétention des ancres non liées. *Piste v2 :* brancher Qwen 7B/8B comme juge sémantique neuronal (`rubric_fn`).

### Q12 — Un petit Modèle du Monde latent local (JEPA, < 1 Mo) peut-il planifier au-delà du texte pur et s'adapter aux changements du monde ?
- **Hypothèse :** Un encodeur contexte + cible EMA + prédicteur latent entraîné par rollout multi-pas avec VICReg doit éviter l'effondrement des représentations, planifier des détours multi-étapes en espace latent (MPC) et détecter un changement de physique par un pic de surprise latente.
- **Statut : Validée sur prototype 2D GridWorld (Exp #006 & #007).** `LatentWorldModelJEPA` (`0,29 Mo`) atteint **100 % (12/12)** sur les détours d'obstacles (vs `0 %` glouton), détecte un changement de mur par un pic de surprise **×514** et récupère à **83,3 %** après `< 1 s` d'adaptation en ligne. *Piste v2 :* couplage hiérarchique SLM 7B/8B (sous-buts) ↔ JEPA (physique continue/visuelle).

### Q13 — Un petit moteur récursif + TTT en ligne (*In-Place / Bi-Level / Policy Evolution*) peut-il maîtriser un jeu inédit dont les règles changent en cours de route ?
- **Contexte :** Étude inspirée de la rétro-ingénierie d'un « petit moteur de raisonnement neural à apprentissage continu » ([`notes/SSI_SMALL_REASONING_ENGINE_ANALYSIS.md`](./SSI_SMALL_REASONING_ENGINE_ANALYSIS.md), TTT-E2E `2512.23675`, In-Place TTT `2604.06169`, TRM `2510.04871`, PoT `2601.20379`, AdA `2301.07608`).
- **Hypothèse :** Sur un environnement procédural de règles inédites qui **mutent brusquement en cours d'épisode**, le simple *In-Context Learning* s'ancre dans les anciennes règles, alors qu'un couplage **méta-apprentissage bi-niveau + détecteur de surprise à hystérésis + TTT *In-Place* + rollback Canary** doit converger plus vite, avec moins d'exemples, et résister à l'empoisonnement.
- **Statut : Validée sur prototype (`Exp #008`, `66,7K` params / `0,255 Mo`).** Sur 12 règles OOD inédites (dont 6 familles jamais vues), `InContext_RAG_Frozen` plafonne à `39,2 %` et `StdPretrain_NaiveTTT` échoue à `33,5 %`, tandis que **`Lazarus_v2_K1_Hysteresis`** atteint **`71,4 %`** en Phase 1, **`66,7 %`** final global (`57,3 %` AUC), détecte **`87,5 %`** des shifts (pic surprise **×9,7**), double presque la récupération rapide post-shift (`26,6 % → 45,1 %`), et résiste à l'empoisonnement via rollback Canary (`+27,5 pts` sauvés). *Nuance mesurée :* à `K=4`, la latence double (`22,8 ms` vs `11,9 ms`) sans dépasser `K=1` sur des règles peu profondes.

### Q14 — Un SLM local perd-il sa plasticité après 50+ cycles d'apprentissage continu, et une fonction de valeur interne ($V_\phi$) accélère-t-elle son adaptation ?
- **Contexte :** *Loss of Plasticity* (*Nature* 2024 ; `arXiv:2606.24752`) montre que même les Transformers perdent leur capacité à apprendre de nouvelles tâches avec le temps ; la thèse d'Ilya Sutskever (Dwarkesh, nov. 2025) souligne le rôle clé d'une **fonction de valeur interne** dense (analogue aux émotions) pour guider l'apprentissage sans attendre un score externe final.
- **Hypothèse :** (a) Sans séparation *Fast/Slow* ni hygiène synaptique (*Continual Backpropagation* / *Shrink-and-Perturb*), la vitesse d'adaptation se dégrade sur 60 tâches séquentielles ; (b) un critique neuronal interne $V_\phi(z_t)$ calibré en ligne doit séparer prédictions justes et fausses avant tout retour externe.
- **Statut : Validée (a) & Partiellement validée / verrou ouvert (b) (`Exp #008`).** Sur **60 changements séquentiels**, le SGD continu naïf subit une chute de plasticité de **`-26,8 pts`** (`75,3 % → 48,5 %`, moyenne `60,6 %`), alors que **`Lazarus v2` (Cœur lent protégé + *In-Place Fast Weights* + CBP doux)** maintient **`79,8 %`** de moyenne (`80,0 % → 76,0 %`, **6,7× moins de perte** et rang effectif stable à 99,5 %). Pour $V_\phi(z)$, la calibration en ligne découplée réduit l'`ECE` de `-61,9 %` (`0,289 → 0,110`) et atteint `AUROC = 0,631` (mieux que le hasard et la métacognition verbale `~0,51`), tout en confirmant qu'une intuition interne OOD niveau humain (`> 0,85`) reste un défi scientifique ouvert.

### Q15 — Une sonde de valeur *mécaniste* (sans coordonnées latentes brutes $z$) peut-elle mieux calibrer l'incertitude OOD et accélérer la découverte de règles inédites par expérimentation active ?
- **Contexte :** En Exp #008C, le critique $V_\phi(z)$ surapprenait la géométrie latente d'entraînement. L'Invention #1 de **Lazarus v3** ([`GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md`](./GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md)) remplace $z$ par **11 invariants mécanistes** (`MechanisticValueProbe`, `601` params) et pilote le choix actif des plateaux à tester (*Active Epistemic Probing*).
- **Hypothèse :** Les invariants géométriques (accord *jitter*, énergie *fast/slow*, cohérence paramétrique-épisodique, vélocité de trajectoire) doivent surpasser $V_\phi(z)$ en AUROC/ECE *zero-shot* OOD et accélérer l'apprentissage par choix actif face au hasard et à l'entropie softmax naïve.
- **Statut : Validée (`Exp #009`, Exp 9A).** Sur `2 880` prédictions strictement OOD, **`MechanisticValueProbe`** atteint **`AUROC = 0,7248`** *zero-shot* (`+4,0 pts` vs `v2 V_phi` `0,6849`) et **`ECE = 0,0904`** calibré (`-27,2 %` vs `v2` `0,1241`, tout en gardant `+5,7 pts` d'AUROC). En expérimentation active sur 12 règles OOD, l'entropie softmax naïve fait pire que le hasard (`AUC 54,03 %` vs `55,72 %`), tandis que **`Lazarus_v3_Active_Epistemic`** atteint **`58,11 %` d'AUC** (`+2,39 pts` vs hasard, `+4,08 pts` vs entropie) et **`68,10 %`** final (**`+6,38 pts`** vs hasard `61,72 %`).

### Q16 — Une banque de compétences en poids rapides (`FastWeightSkillBank`, ~33 Ko/skill) avec détection bayésienne et mélange de Boltzmann permet-elle le rappel 1-shot et le transfert hybride sans transfert négatif ?
- **Contexte :** Dans la littérature TTT (TTT-E2E, In-Place TTT, PoT), les poids rapides sont généralement purgés ou écrasés lors d'un changement de régime (`A → B → C → A` oblige à réapprendre `A` de zéro).
- **Hypothèse :** Cristalliser automatiquement les deltas $\Delta W_{\text{fast}}$ maîtrisés et les sonder par perte avant (+ ancre vierge $\Delta W_0 = 0$) avec protection post-rappel doit fournir un rappel quasi instantané sur retour de règle, un transfert positif sur règles mutées hybrides `A'`, et éviter tout transfert négatif sur une règle étrangère orthogonale `D`.
- **Statut : Validée (`Exp #009`, Exp 9B & 9D).** Sans aucun identifiant de tâche (`33,27 Ko`/compétence FP32), **`FastWeightSkillBank`** obtient **4/4 (100 %) de rappels 1-shot** sur retour `A` (**`+32,29 pts` dès le Tour 1** : `25,0 % → 57,3 %`, **`+21,04 pts` d'AUC** : `42,3 % → 63,3 %`), **`+14,59 pts` Tour 1 / `+11,07 pts` d'AUC** sur règle hybride mutée `A'` jamais vue, et **`+2,35 pts` d'AUC** (zéro transfert négatif net) sur règle orthogonale `D`. *Découverte clé :* la **protection post-rappel** (1 pas doux `0,25× lr` au lieu de 8 pas boostés sur 2 plateaux) est indispensable pour ne pas détruire la compétence rappelée ; relever le seuil d'ancre vierge $\Delta W_0$ en v3.2 évitera les rares faux rappels au Tour 1 sur `D`.

### Q17 — Le bornage spectral + portes méta-apprises par étape ($\gamma_k$) + arrêt adaptatif résolvent-ils le paradoxe Profondeur–Conditionnement sur règles 1-saut et 2-sauts OOD ?
- **Contexte :** En Exp #008B, `K=4` non borné en 2e ordre dégradait les performances OOD (`60,2 %` vs `66,7 %` pour `K=1`). L'Invention #3 de **Lazarus v3** introduit `SpectralStepGatedCore`, `ValueGuidedAdaptiveHalting` et `DeepTwoHopRuleArena` (routage indirect de pointeurs).
- **Hypothèse :** Amortir par $1/\sqrt{K}$, borner la norme de Frobenius de $\Delta W_{\text{fast}}$, apprendre des portes $\gamma_k$ par étape et autoriser l'arrêt anticipé doit stabiliser $K=4$, économiser du calcul sur les cas faciles et allouer plus de profondeur aux règles 2-sauts.
- **Statut : Partiellement validée avec limite structurelle identifiée (`Exp #009`, Exp 9C & 9D).** Les portes $\gamma_k$ s'adaptent bien à la profondeur logique (`[0,448..0,792]` sur 1-Hop vs `[0,401..0,765]` plus structurel sur 2-Hop), l'arrêt adaptatif économise **`-30,1 %` d'étapes sur 1-Hop** (`2,796`), **`-23,9 %` sur 2-Hop** (`3,043`) et **`-37,1 %` en arène unifiée 9D** (`2,515`) avec **0,00 % de perte de précision**, et **`Lazarus_v3_Full`** bat **`Lazarus_v2_Full`** de **`+5,49 pts` d'AUC global** (`58,01 %` vs `52,52 %`). *Limite ouverte :* sur les familles **2-sauts strictement OOD**, tous les moteurs MLP-récurrents `65K` plafonnent à `~42,4 %` (vs `68–76 %` en distribution), indiquant qu'une **attention relationnelle inter-emplacements** sera nécessaire en Lazarus v4.

### Q18 — Une attention relationnelle par emplacement avec poids rapides *In-Place* sur `Q/V` (`Lazarus v4`) améliore-t-elle la généralisation multi-sauts OOD et l'efficience paramétrique ?
- **Contexte :** Suite directe du plafond `42,4 %` observé en Exp #009C sur les règles profondes 2-sauts OOD. [`RelationalSlotReasoningEngine`](../src/lazarus_cl/lazarus_v4_relational.py) conserve 5 registres explicites (`4` emplacements + `[CLS]`) et place des poids rapides *In-Place* dans `Q`, `V`, `fc_down` et la tête de décision (`49 145` params = `0,188 Mo`, soit `-24,8 %` vs v3).
- **Hypothèse :** Les registres relationnels doivent permettre un gain net de profondeur (`K=4 > K=1`) et surpasser le cœur MLP v3 en 2-Hop et 1-Hop OOD à budget réduit.
- **Statut : Validée en efficience paramétrique et en gain de profondeur, plafond OOD documenté (`Exp #010`).** Avec **24,8 % de paramètres en moins**, `v4` dépasse `v3` en **2-Hop OOD** (`AUC 40,20 %` vs `38,52 %`, soit `+1,68 pt` ; **`+4,73 pts` d'AUC** pour `K=4` vs `K=1`, et `+6,77 pts` en 2e ordre) ainsi qu'en **1-Hop OOD** (`62,50 %` vs `60,76 %` avec `-29,9 %` d'étapes en arrêt adaptatif). Le seuil d'ancre vierge `0,35` supprime toute perte Tour 1 sur règle orthogonale (`0,00 pt` / `+1,15 pt` AUC) et la calibration en ligne réduit l'`ECE` active de `-38,6 %` (`0,294 → 0,180`). *Limite documentée :* l'exactitude absolue en *pointer-chasing* modulaire strictement OOD reste autour de `44–45 %` en pur neuronal 36-shot.

### Q19 — `LoRASkillBank` (LoRA-FA linéaire, rappel 1-shot, mélange de Boltzmann, protection post-rappel et Zero-Delta Anchor) passe-t-il réellement à l'échelle sur des LLMs 7B–8B 4-bit en Apple MLX (`≤ 16 Go`) ?
- **Contexte :** Portage direct de `FastWeightSkillBank` (Exp #009–#010) sur `Qwen2.5-7B-Instruct-4bit` et `Qwen3-8B-4bit` sur MacBook Pro M5 Pro via LoRA-FA (`lora_a` Kaiming gelée, `lora_b` seul entraîné et archivé en FP16).
- **Hypothèse :** Sur des règles symboliques OOD partageant le même prompt neutre, `LoRASkillBank` doit rappeler en 1-shot (`Step 0`, `< 1 s`) sans oublier le modèle de base (`Canary Δ = 0,0000`), améliorer un hybride inédit `A+B` par superposition linéaire, bloquer tout transfert négatif sur une tâche orthogonale `D`, et rester très en dessous du plafond de `16 Go`.
- **Statut : Validée sur Apple Silicon M5 Pro avec 2 enseignements majeurs (`Exp #011`, `v1` & `v2`).** Pic RAM à **`4,56–4,86 Go`**, `1,00–3,25 Mo` FP16/compétence, rappel 1-shot Step 0 en **`441–494 ms`** (`66,7 %` Exact / `83,3 %` Slot sur `Qwen2.5-7B` v2 `alpha`, NLL `0,1578` vs `4,2620` Flush-12 ; `SLOT2 = 100 %` sur 7B et 8B). Sur **3/3 runs**, le mélange linéaire de Boltzmann bat à la fois `Alpha` seul et `Beta` seul au Step 0, et le **Zero-Delta Anchor** bloque `100 %` du transfert négatif sur `alien_cobalt` (jusqu'à `+13,05 nats` évités) avec `Canary Δ = 0,0000`. *Découverte clé :* le TTT 2-shot non protégé fait dégénérer un 7B/8B `qvod` en boucles de tokens (`3,31–5,69` NLL), et même 1 pas à `0,25×` abîme un skill déjà maîtrisé (`< 0,25` nats) → ajout du verrou **`Pure-Recall Lock` (`0` pas)** dans `post_recall_schedule`.

### Q20 — Une couche à poids rapides natifs (*Gated Delta-Rule* / *Fast Weight Attention* en passe avant) bat-elle ou complète-t-elle notre TTT bi-niveau + `LoRASkillBank` sur règles changeantes ?
- **Contexte :** Synthèse [`POST_TRANSFORMER_ON_DEVICE_ARCHITECTURES.md`](./POST_TRANSFORMER_ON_DEVICE_ARCHITECTURES.md) (*Gated DeltaNet* `2412.06464`, *Falcon FWA* `2608.27763`, *Elastic TTT* `2604.07350`, noyau natif Apple MLX `mx.core.fast.gated_delta_update`).
- **Hypothèse :** Rendre la mise à jour de poids rapides native à la passe avant ($S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$) doit accélérer l'adaptation intra-épisode sans boucle AdamW externe, mais présenter une capacité d'état finie nécessitant toujours une mémoire modulaire externe (`LoRASkillBank`) pour le rappel multi-régimes à long terme.
- **Statut : Ouverte (candidate `Exp #012A / #012C`).**

### Q21 — L'entraînement récursif par perturbation d'état (*SPRM / Denoising Recursion*, `arXiv:2604.18839`) permet-il à `Lazarus v4` de franchir le plafond `~45 %` sur les règles `2-Hop OOD` ?
- **Contexte :** En Exp #010A, `RelationalSlotReasoningEngine` (`49K` params) a validé `K=4 > K=1` (`+4,73 pts` AUC) mais plafonne autour de `44–45 %` sur du *pointer-chasing* modulaire strictement OOD. *Denoising Recursion Models* (`2604.18839`) montre que perturber l'état récursif courant pendant l'entraînement améliore la généralisation OOD sur ARC-AGI.
- **Hypothèse :** Injecter une perturbation stochastique contrôlée entre les passes récursives $k \to k+1$ (façon *SPRM*) lors du méta-entraînement de `Lazarus v4` doit améliorer la robustesse et l'AUC 2-Hop OOD sans ajouter un seul paramètre.
- **Statut : Falsifiée (`Exp #014D`, 3 seeds).** La perturbation d'état réduit légèrement la variance inter-seeds (`±2,12 → ±0,87` à `σ = 0,16`, `Final = 44,85 %` vs `44,10 %`, `AUC = 41,22 %` vs `41,53 %`), mais **ne franchit pas le plafond `~44–45 %`**. La baseline `σ = 0` est déjà un attracteur stable sous bruit (`44,74 %` à `0,25`), confirmant que la barrière est l'arithmétique symbolique modulaire discrète (d'où l'usage de primitives vérifiées Système 0).

### Q22 — Un routage *par token* ou *par couche* (plutôt qu'un scalaire global unique par adaptateur) débloque-t-il la composition sémantique *zero-shot* sur LLM 7B ?
- **Contexte :** `Exp #014B` a montré que sur `Qwen2.5-7B-4bit`, la superposition linéaire globale `0,5·B_alpha + 0,5·B_beta` abaisse massivement la NLL sur `hybrid_ab` (`3,58 → 1,033`) mais effondre le Slot Match glouton à `0,0 %` (`"ON / SHUNT"`) car les deux adaptateurs écrivent des logits concurrents sur les deux emplacements.
- **Hypothèse :** Un routage dynamique par position de génération (ex. poids de mélange conditionnés par l'état caché courant $h_t$ façon Arrow/PHATGOOSE + Ancre Zéro) doit permettre d'activer `Alpha` sur `SLOT1` et `Beta` sur `SLOT2` sans aucun pas de gradient supplémentaire.
- **Statut : Ouverte (candidate `Exp #016`).**

