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
- **À tester :** Comparer 3 gabarits (~1–3B, ~7–9B, ~14–20B) sur mêmes prompts et longueurs de contexte.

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
- **À tester :** Ablation contrôlée sur une séquence multi-domaines : `Naive FT` vs `Replay` vs `O-LoRA` vs `Lazarus-CL (Fast Memory + O-LoRA + SDFT + Replay)`.

### Q8 — Un SLM peut-il s'auto-enseigner de façon fiable (auto-édition SEAL + Rêve REM) sans *Model Collapse* ?
- **Hypothèse :** En générant ses propres *self-edits* (faits atomiques + Q/R) uniquement sur les épisodes à forte **surprise**, puis en filtrant ces auto-éditions via une vérification d'ancrage et un *stability canary* (rollback automatique si la perte sur un jeu de rétention se dégrade), un SLM peut s'améliorer seul en continu sans dériver.
- **À tester :** Mesurer la rétention et la réduction de surprise avant/après cycle Éveil → Auto-édition → Sommeil → Canary check.

### Q9 — Un petit modèle peut-il exécuter seul la boucle `Problème → Identification → Apprentissage → Solution` sans qu'on lui fournisse la réponse ?
- **Hypothèse :** En couplant un **moniteur métacognitif architectural** (entropie + vérificateur) à un **proposeur d'auto-curriculum** (style AZR / R-Zero) ancré dans un vérificateur local, un SLM initialement incapable de résoudre une nouvelle famille de problèmes (0 % en Système 1) peut identifier sa lacune, s'auto-générer des exercices ciblés, apprendre la règle, puis résoudre des instances **jamais vues** de cette famille.
- **À tester :** Mesurer le taux de résolution *zero-shot* sur des problèmes inconnus avant vs. après boucle autonome `LazarusMind` (sans jamais fournir les réponses des problèmes de test).

### Q10 — La double cristallisation (Système 2 → Système 1 + Système 0) réduit-elle réellement le coût de calcul futur ?
- **Hypothèse :** Après avoir résolu et consolidé une nouvelle classe de problèmes en Système 2, le modèle doit pouvoir résoudre les instances suivantes directement en **Système 1** (1 seule passe dans les poids consolidés) ou **Système 0** (compétence vérifiée dans `SkillLibrary`), réduisant drastiquement les appels coûteux au Système 2 tout en maintenant la rétention des compétences antérieures.
- **À tester :** Mesurer le taux d'escalade vers le Système 2 et la latence avant vs. après cristallisation sur plusieurs familles séquentielles de problèmes.
