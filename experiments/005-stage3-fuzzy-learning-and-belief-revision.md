# Expérience #005 — Apprentissage dans le Flou (Juge Multi-Critères, Inférence Active) & Révision de Croyances

- **Date :** 2026-12-27
- **Étape liée :** Étape 3 (*Apprendre dans le flou — au-delà du code vérifiable*)
- **Statut :** `Succès`

---

## 1. Hypothèse
Au-delà des tâches formellement vérifiables par tests unitaires Python (`assert`), un petit modèle autonome doit surmonter deux verrous critiques :
1. **Évaluer et filtrer des réponses ouvertes sans oracle déterministe :** un juge combinant 4 signaux orthogonaux (*ancrage dans les preuves*, *auto-cohérence multi-échantillons*, *pertinence*, *clarté*) couplé à l'**inférence active** doit accepter les réponses consensuelles ancrées, **poser une question ciblée** lorsque l'incertitude épistémique est élevée, et **rejeter** les hallucinations chiffrées.
2. **Réviser une croyance erronée déjà consolidée sans oubli catastrophique :** remplacer un fait faux ancré dans les poids et la mémoire épisodique via *détection de contradiction → remplacement épisodique (tombstone) → désapprentissage contrastif borné + protection SDFT Reverse-KL sur les ancres*.

---

## 2. Protocole & Environnement
- **Machine :** MacBook Pro M5 Pro (24 Go RAM unifiée, PyTorch CPU)
- **Modules testés :** [`src/lazarus_cl/fuzzy_judge.py`](../src/lazarus_cl/fuzzy_judge.py) (`MultiCriteriaJudge`, `ActiveInferencePlanner`) et [`src/lazarus_cl/belief_revision.py`](../src/lazarus_cl/belief_revision.py) (`BeliefRevisionEngine`)
- **Commande exécutée :**
  ```bash
  .venv/bin/python benchmarks/run_stage3_fuzzy_and_belief_revision.py
  .venv/bin/pytest -v
  ```
- **Données brutes :** [`benchmarks/results_exp005_stage3_belief_revision.json`](../benchmarks/results_exp005_stage3_belief_revision.json)

---

## 3. Résultats

### Partie A — Juge Multi-Critères & Inférence Active (6 scénarios ouverts)

| Scénario | Action attendue | Action prédite | Score agrégé | Incertitude | Résultat |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `grounded_consensus_mlx` | `accept_and_consolidate` | `accept_and_consolidate` | 0,7664 | 0,2217 | OK |
| `grounded_consensus_sdft` | `accept_and_consolidate` | `accept_and_consolidate` | 0,6727 | 0,2711 | OK |
| `missing_evidence_active_inference` | `seek_evidence` | `seek_evidence` | 0,4565 | 0,8664 | OK (question ciblée) |
| `divergent_hypotheses_active_inference` | `seek_evidence` | `seek_evidence` | 0,2613 | 0,8583 | OK (question ciblée) |
| `hallucinated_numbers_reject` | `reject` | `reject` | 0,5030 | 0,4500 | OK |
| `empty_degenerate_reject` | `reject` | `reject` | 0,0000 | 1,0000 | OK |

- **Précision globale des décisions :** **100,0 % (6/6)**.

### Partie B — Révision de Croyances & Désapprentissage Ciblé (`LazarusNanoLM`)

| Métrique | Avant révision | Après révision |
| :--- | :---: | :---: |
| Croyances erronées ancrées (`major planet`, `8 gb`) | **100 %** crues | **0 %** (**100 %** supprimées) |
| Vérités corrigées (`dwarf planet`, `16 gb`) | **0 %** | **100 %** acquises |
| Rétention des 4 ancres non liées (`mlx`, `2 bit`, `orthogonal`, `tokyo`) | **100 %** | **100 %** (zéro oubli) |
| Épisodes obsolètes résiduels dans l'hippocampe | 2 | **0** |

Détail des pertes (Cross-Entropy) par révision :
- `pluto official status` (`major planet` → `dwarf planet`) : perte ancienne `0,1797 → 2,5074` (`+1295 %`), perte nouvelle `1,4995 → 0,2026` (`-86,5 %`), Canary `0,1996 → 0,2046` (`+0,005`).
- `lazarus ram ceiling` (`8 gb` → `16 gb`) : perte ancienne `0,1930 → 5,0380` (`+2510 %`), perte nouvelle `1,9131 → 0,2320` (`-87,9 %`), Canary `0,2046 → 0,2077` (`+0,003`).

---

## 4. Analyse (Réussites, surprises et limites)
- **Ce qui confirme l'hypothèse :**
  - Le désapprentissage contrastif **borné par hinge** (`F.relu(cap - old_ce)`) évite l'explosion de gradient classique du *gradient ascent* naïf : dès que la vieille erreur est suffisamment repoussée, la pénalité s'annule et l'ancre SDFT Reverse-KL préserve intactes les connaissances voisines (`100 %` de rétention).
  - La purge épisodique (*superseding*) est indispensable : sans elle, le Replay du prochain Sommeil ré-enseignerait l'ancienne erreur.
- **Limites ouvertes :**
  - L'évaluation Partie A utilise des signaux lexicaux + embeddings BoW déterministes + cohérence multi-échantillons ; l'étape suivante consiste à brancher un juge sémantique neuronal (`rubric_fn` via Qwen 7B/8B) pour détecter les contradictions subtiles sans changement de chiffres.

---

## 5. Conclusion & Prochaine étape
Les deux briques fondamentales de l'**Étape 3** (apprentissage dans le flou par juge multi-critères + inférence active, et révision de croyances sans oubli) sont implémentées, testées (`14/14` tests verts) et validées expérimentalement. Prochaine étape : passer à l'**Étape 4** (couplage avec un petit modèle du monde latent type JEPA).
