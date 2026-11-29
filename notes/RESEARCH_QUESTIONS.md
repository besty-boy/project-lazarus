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
