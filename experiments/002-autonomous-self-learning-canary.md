# Expérience #002 — Boucle d'Auto-Apprentissage Autonome & Garde-Fou Anti-Collapse

- **Date :** 2026-12-27
- **Question liée :** `Q8` (voir [`notes/RESEARCH_QUESTIONS.md`](../notes/RESEARCH_QUESTIONS.md))
- **Statut :** `Succès`

---

## 1. Hypothèse
Un SLM équipé de **Lazarus-CL** peut apprendre **par lui-même** à partir de phrases brutes non formatées grâce à 4 mécanismes enchaînés :
1. **Détection de Surprise :** ignorer les faits déjà connus (surprise faible) et capturer automatiquement les faits nouveaux (surprise élevée).
2. **Auto-Édition SEAL avec filtre d'ancrage :** transformer les phrases brutes en paires Q/R atomiques et **rejeter** toute auto-édition hallucinée.
3. **Consolidation de Sommeil :** intégrer ces paires dans les poids lents pour répondre **sans contexte (no-context QA)** tout en gardant les acquis initiaux.
4. **Stability Canary (anti-collapse) :** détecter un lot empoisonné/contradictoire et déclencher un **rollback automatique** du snapshot O-LoRA.

## 2. Protocole & Environnement
- **Machine :** VM Linux x86_64 (PyTorch `2.16.0+cpu`), package `lazarus_cl`.
- **Modèle :** `LazarusNanoLM` pré-entraîné sur 4 faits connus (*Hardware Apple Silicon*), puis exposé pendant l'Éveil à 4 phrases déclaratives brutes totalement inconnues (*ex. `"europa moon is icy ocean"`*), suivi d'un test d'hallucination SEAL, d'un Sommeil normal, puis d'un **test d'attaque par données corrompues**.
- **Commande exécutée :**
  ```bash
  python3 benchmarks/run_self_learning_eval.py
  ```
- **Données brutes :** [`benchmarks/results_exp002_self_learning.json`](../benchmarks/results_exp002_self_learning.json)

## 3. Résultats

| Métrique mesurée | Valeur obtenue | Verdict |
| :--- | :---: | :---: |
| **Surprise moyenne — Faits déjà connus** | `0,1430` | Basse → pas d'écriture inutile |
| **Surprise moyenne — Faits nouveaux (avant Sommeil)** | `9,5325` *(66× plus élevée !)* | Haute → capture automatique déclenchée (`4/4`) |
| **Surprise moyenne — Faits nouveaux (après Sommeil)** | **`0,6145`** *(-93,6 %)* | Connaissances intériorisées dans les poids |
| **Auto-édition hallucinée rejetée (filtre SEAL)** | **`True`** | Hallucination bloquée avant l'hippocampe |
| **Rappel Q/R sans contexte — Nouveaux faits** | **`100,0 %`** *(4/4)* | Auto-apprentissage réussi sans RAG |
| **Rétention — Faits connus après Sommeil** | **`100,0 %`** *(4/4)* | Zéro oubli catastrophique |
| **Sommeil empoisonné bloqué par Stability Canary** | **`rolled_back = True`** | Rollback automatique déclenché |
| **Rétention — Faits connus après attaque empoisonnée** | **`100,0 %`** *(4/4)* | Immunité au *Model Collapse* vérifiée |

## 4. Analyse
- **Séparation nette connu vs nouveau :** La cross-entropie (*surprisal*) sépare sans ambiguïté ce que le modèle sait déjà (`0,14`) de ce qu'il découvre (`9,53`), permettant un filtrage autonome sans étiquetage humain.
- **Double barrière anti-collapse :** Le filtre d'ancrage lexical du `SelfEditor` bloque les hallucinations *avant* le stockage épisodique, et le `Stability Canary` protège les poids *après* la phase de sommeil en restaurant le snapshot O-LoRA si la perte sur les ancres se dégrade.

## 5. Conclusion & Prochaine étape
La boucle autonome complète (*Éveil → Surprise → SEAL → Sommeil → Canary*) est validée de bout en bout. Prochaine étape : déploiement et mesure réelle (TPS, RAM active MLX, `powermetrics` en Watts/Joules) sur **MacBook Pro M5 Pro 24 Go** en suivant [`notes/MAC_M5_PRO_GUIDE.md`](../notes/MAC_M5_PRO_GUIDE.md).
