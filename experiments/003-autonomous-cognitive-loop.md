# Expérience #003 — Boucle Cognitive Autonome (`Problème → Identification → Apprentissage → Solution`)

- **Date :** 2026-12-27
- **Questions liées :** `Q9` & `Q10` (voir [`notes/RESEARCH_QUESTIONS.md`](../notes/RESEARCH_QUESTIONS.md))
- **Statut :** `Succès`

---

## 1. Hypothèse
Un SLM statique échoue totalement (`0 %`) face à des familles de règles symboliques jamais vues. En l'équipant de la boucle cognitive **`LazarusMind`** (`MetacognitiveMonitor` architectural + `CurriculumProposer` AZR/R-Zero + Sommeil **S2 → S1** + `SkillLibrary` **S2 → S0**), le modèle doit pouvoir :
1. **Identifier objectivement** sa lacune dès le 1er problème de chaque nouvelle famille,
2. **Découvrir et apprendre** la règle sans recevoir aucune réponse des instances de test,
3. **Résoudre** les instances suivantes quasi instantanément (*Think Once, Act Fast*) tout en conservant **100 %** de ses connaissances initiales et des familles précédentes.

## 2. Protocole & Environnement
- **Machine :** VM Linux x86_64 (PyTorch `2.16.0+cpu`), package `lazarus_cl` v0.2.
- **Modèle :** `LazarusNanoLM` pré-entraîné uniquement sur 2 faits ancres (`anchor apple framework -> mlx`, `anchor m5 bandwidth -> 307`), ne connaissant **rien** des 4 familles de règles cachées :
  - `op_alpha` : `2 * a + b`
  - `op_beta` : `a * a - b`
  - `op_gamma` : `a * b + a`
  - `op_delta` : `(a + b) * 2`
- **Protocole :** 5 instances de test jamais vues par famille (20 problèmes séquentiels) + 1 test rétroactif (`alpha 10 7`) **sans aucun indice** après avoir appris les 3 autres familles. Les paires de test sont **strictement exclues** du curriculum auto-généré.
- **Commande exécutée :**
  ```bash
  python3 benchmarks/run_autonomous_loop_eval.py
  ```
- **Données brutes :** [`benchmarks/results_exp003_autonomous_loop.json`](../benchmarks/results_exp003_autonomous_loop.json)

## 3. Résultats

| Métrique | Baseline SLM Statique | **`LazarusMind` (Boucle Autonome)** |
| :--- | :---: | :---: |
| **Taux de résolution vérifié (20 + 1 problèmes)** | **0,0 %** | **100,0 %** *(21/21)* |
| **Règles découvertes de façon autonome** | 0 / 4 | **4 / 4** *(100 % exactes)* |
| **Appels Système 2 (apprentissage coûteux)** | — | **4 / 21** *(19,05 % — 1 seul par famille !)* |
| **Résolutions instantanées Système 0 (`SkillLibrary`)** | 0 | **17 / 21** *(80,95 %)* |
| **Latence moyenne 1re rencontre (apprentissage + Sommeil)** | — | `442,56 ms` |
| **Latence moyenne rencontres suivantes (cristallisées)** | — | **`0,0156 ms`** *(×28 324 plus rapide)* |
| **Test rétroactif sans indice (`alpha 10 7`)** | Échec | **Réussi** *(Système 0)* |
| **Rétention des faits ancres initiaux après 4 Sommeils** | 100 % | **100 %** *(zéro oubli)* |

## 4. Analyse (Réussites & Limites honnêtes)
- **Ce qui confirme les hypothèses (`Q9` & `Q10`) :**
  - Le cycle **`Problème → Identification → Apprentissage → Solution`** fonctionne de bout en bout sans aucune étiquette de test fournie par l'humain.
  - La double cristallisation (**S2 → S1** dans les poids O-LoRA + **S2 → S0** dans la `SkillLibrary` sandboxée AST) amortit drastiquement le coût cognitif : le modèle ne paie le prix de la réflexion qu'**une seule fois par famille** (*Think Once, Act Fast*).
- **Limite honnête à garder en tête (vers l'AGI locale) :**
  - Dans ce prototype CPU léger, la recherche Système 2 explore un espace d'hypothèses symboliques prédéfini (`DEFAULT_HYPOTHESIS_LIBRARY`). Sur le **MacBook Pro M5 Pro (24 Go)** avec un vrai SLM **7B–8B 4-bit en Apple MLX**, c'est le SLM lui-même qui génère librement les hypothèses / programmes Python testés dans le bac à sable (exactement comme dans *Absolute Zero* `arXiv:2505.03335`).

## 5. Conclusion & Prochaine étape
Les 3 piliers expérimentaux de Lazarus-CL (`#001` Continual Learning sans oubli, `#002` Auto-apprentissage + Canary anti-collapse, `#003` Boucle cognitive autonome 4 étapes) sont validés. Prochaine étape : exécuter la boucle sur **Qwen3-8B-4bit / Qwen2.5-7B-4bit en MLX natif** sur le MacBook Pro M5 Pro et comparer la génération libre d'hypothèses Python par le 8B.
