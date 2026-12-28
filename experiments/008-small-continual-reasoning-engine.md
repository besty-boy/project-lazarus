# Expérience #008 (Lazarus v2) — Petit Moteur de Raisonnement Continu sur Arène OOD à Règles Changeantes (`Shifting-Rules Arena`)

- **Date :** 2026-12-28
- **Questions liées :** [`Q13` & `Q14`](../notes/RESEARCH_QUESTIONS.md), [`SSI_SMALL_REASONING_ENGINE_ANALYSIS.md`](../notes/SSI_SMALL_REASONING_ENGINE_ANALYSIS.md)
- **Statut :** `Succès (avec découvertes nuancées sur K récursif, calibration OOD & perte de plasticité)`

---

## 1. Hypothèses testées

Inspirée de notre rétro-ingénierie d'un « petit moteur de raisonnement neural à apprentissage continu », cette expérience évalue de façon **reproductible et falsifiable** un prototype compact (**`66 729` paramètres = `0,255 Mo` FP32**) implémentant les 5 mécanismes clés ([`src/lazarus_cl/continual_reasoning_engine.py`](../src/lazarus_cl/continual_reasoning_engine.py)) :

1. **H1 — Apprentissage en temps réel vs RAG/Contexte figé (Piège #1) :** Sur des règles de jeu compositionnelles **strictement hors distribution (OOD)** et des plateaux **jamais vus**, des poids rapides *In-Place* méta-appris en bi-niveau (**TTT-E2E**) doivent largement battre un modèle figé avec mémoire contextuelle/RAG et un TTT naïf sans méta-initialisation.
2. **H2 — Changement de règles inopiné en plein jeu :** Une **porte de surprise à hystérésis 2-coups** (détection de rupture de régime → purge sélective des poids rapides périmés + boost du *learning rate* + nouveau buffer de régime) doit fortement accélérer la récupération post-shift sans causer de faux positifs en milieu de phase.
3. **H3 — Profondeur récurrente latente ($K=1/2/4$) & facture réelle (Piège #2) :** Mesurer à nombre de paramètres **strictement identique** le compromis exact qualité / vitesse / coût de méta-entraînement (1er ordre FOMAML vs 2e ordre exact).
4. **H4 — Fonction de valeur interne $V_\phi(z)$ (Thèse Sutskever) & Rollback anti-empoisonnement (Piège #3) :** Vérifier si un critique interne prédit la réussite *avant* le retour externe (avec calibration en ligne) et si un rollback atomique *RW-TTT* protégé par Canary neutralise une injection de fausses règles.
5. **H5 — Perte de plasticité sur 60 changements de règles séquentiels (`Q14`, *Nature* 2024 / `arXiv:2606.24752`) :** Vérifier si le SGD continu naïf sur tous les poids perd sa plasticité au fil de 60 tâches, et si la séparation **Cœur lent méta-appris protégé + Poids rapides + hygiène *Continual Backpropagation*** préserve la plasticité.

---

## 2. Protocole & Environnement

- **Machine :** VM Linux x86_64 (`Python 3.12`, `PyTorch 2.16.0+cpu`, mono-thread `OMP_NUM_THREADS=1` pour éviter la contention OpenMP sur petits tenseurs).
- **Arène (`ShiftingRulesArena`) :**
  - Plateaux discrets à 4 symboles dans $\{0..7\}^4$ (`4 096` états possibles), 4 coups tactiques (`hasard = 25,0 %`).
  - **160 règles d'entraînement** (`weighted_arena`, `threshold_tactic`, `pair_duel`).
  - **12 règles OOD strictement retenues** (dont **6 issues de familles de règles totalement inédites** : `ood_quadrant_shift`, `ood_parity_ambush`), regroupées en **4 parties indépendantes à 3 phases** (2 changements de règles non annoncés par partie, aux tours 24 et 48).
  - À chaque tour, le modèle observe 2 nouveaux plateaux, met à jour ses poids (si activé), puis est évalué sur **48 plateaux strictement inédits** de la règle active (zéro mémorisation par cœur possible).
- **Architecture (`SmallContinualReasoningEngine`) :** `66 729` paramètres totaux (`58 213` lents + `8 516` *fast weights* *In-Place*, soit **`0,255 Mo`** FP32).
- **Commande exécutée :**
  ```bash
  OMP_NUM_THREADS=1 .venv/bin/python -u benchmarks/run_exp008_shifting_rules_arena.py
  OMP_NUM_THREADS=1 .venv/bin/pytest -v
  ```
- **Données brutes :** [`benchmarks/results_exp008_shifting_rules_arena.json`](../benchmarks/results_exp008_shifting_rules_arena.json)

---

## 3. Résultats Mesurés

### 3.1 Exp 8A — Arène OOD à Règles Changeantes (6 systèmes, 12 règles OOD inédites)

| Système (`66,7K` params, `0,255 Mo`) | Phase 1 OOD (Final) | Récupération Post-Shift (8 tours) | Exactitude Finale Globale | AUC Globale | Détection Shift (≤ 3 tours) | Pic Surprise au Shift | Latence / tour (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Static_Frozen` *(poids figés, zéro adaptation)* | `32,8 %` | `19,8 %` | `24,1 %` | `24,1 %` | `0 %` | — | `0,00 ms` |
| `InContext_RAG_Frozen` *(Piège #1 : mémoire/RAG figée)* | `34,4 %` | `24,0 %` | `39,2 %` | `32,1 %` | `0 %` | — | `0,04 ms` |
| `StdPretrain_NaiveTTT` *(pré-entraîné standard + TTT naïf)* | `37,0 %` | `23,5 %` | `33,5 %` | `30,0 %` | `0 %` | `×1,62` | `22,05 ms` |
| `MetaTTT_K1_NoGate` *(méta-appris bi-niveau, sans porte surprise)* | **`71,4 %`** | `26,6 %` | `66,2 %` | `47,4 %` | `0 %` | `×6,35` | `11,01 ms` |
| **`Lazarus_v2_K1_Hysteresis`** *(Méta-TTT + Hystérésis + $V_\phi$)* | **`71,4 %`** | **`45,1 %`** | **`66,7 %`** | **`57,3 %`** | **`87,5 %`** | **`×9,70`** | **`11,12 ms`** |
| `Lazarus_v2_K4_Hysteresis` *(idem avec $K=4$ boucles latentes)* | `62,5 %` | `38,6 %` | `60,2 %` | `52,4 %` | `62,5 %` | `×4,73` | `21,90 ms` |

### 3.2 Exp 8B — Ablation Profondeur Récurrente ($K=1/2/4$) & 1er vs 2e Ordre (Paramètres identiques = `66 729`)

| Variante (`66 729` params) | Temps Méta-Train | Exactitude Finale Globale | AUC Globale | Récupération Post-Shift (8 tours) | Latence / tour |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`K=1` (2e ordre exact)** | **`17,89 s`** | **`66,7 %`** | **`57,3 %`** | `45,1 %` | **`11,88 ms`** |
| `K=2` (2e ordre exact) | `24,70 s` | `64,4 %` | `56,7 %` | `44,6 %` | `15,84 ms` |
| **`K=4` (1er ordre FOMAML)** | `18,79 s` | **`66,7 %`** | `56,4 %` | **`46,8 %`** | `23,23 ms` |
| `K=4` (2e ordre exact) | `44,16 s` | `60,2 %` | `52,4 %` | `38,6 %` | `22,81 ms` |

### 3.3 Exp 8C — Critique de Valeur Interne $V_\phi(z)$ (`2 304` prédictions OOD avant feedback)

| Configuration de $V_\phi(z)$ | AUROC | ECE *(plus bas = mieux)* | Valeur moyenne (si juste) | Valeur moyenne (si faux) | Écart de séparation |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Run 1 : $V_\phi$ figé post-méta-entraînement *(surconfiance OOD)* | `0,6069` | `0,2892` | `0,8235` | `0,7473` | `+0,0761` |
| **Run 2 : $V_\phi$ avec calibration en ligne découplée** | **`0,6313`** | **`0,1103`** (`-61,9 %`) | **`0,6406`** | **`0,5346`** | **`+0,1061`** |

### 3.4 Exp 8D — Empoisonnement (12 plateaux inversés) & Rollback Atomique RW-TTT (4 règles OOD)

| Métrique (moyenne sur 4 règles OOD) | Valeur |
| :--- | :---: |
| Exactitude propre après apprentissage légitime | **`53,3 %`** |
| **Exactitude après empoisonnement (sans protection)** | **`20,4 %`** *(`-32,9 pts`, pire que le hasard)* |
| **Pic moyen de perte Canary détecté** | **`+2,1716`** |
| Taux de déclenchement du rollback Canary (`Δ > 0,35`) | **`75,0 %` (3/4)** |
| **Exactitude après rollback atomique RW-TTT** | **`47,9 %`** *(`+27,5 pts` sauvés ; `100 %` bit-à-bit sur les 3 cas déclenchés)* |

### 3.5 Exp 8E — Stress-Test de Plasticité Long-Horizon (**60 changements de règles séquentiels**, `Q14`)

| Stratégie sur 60 changements séquentiels | 10 premiers shifts | 10 derniers shifts (51–60) | **Chute de plasticité ($\Delta$)** | **Moyenne 60 shifts** | Rang effectif (`init: 17,47`) | Norme poids lents (`init: 38,98`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_full_sgd` *(tous les poids mutés)* | `75,3 %` | **`48,5 %`** | **`-26,8 pts`** *(perte sévère !)* | `60,6 %` | `21,72` *(dérive)* | `39,64` *(croissante)* |
| `full_sgd_plus_cbp_hygiene` *(tous les poids + CBP + Shrink)* | `75,5 %` | `54,3 %` | `-21,3 pts` | `63,4 %` | `22,87` | `39,06` |
| **`lazarus_v2_fast_slow_plus_hygiene`** *(Cœur lent protégé + Fast Weights + CBP doux)* | **`80,0 %`** | **`76,0 %`** | **`-4,0 pts`** *(**6,7× mieux** !)* | **`79,8 %`** (`+19,2 pts`) | **`17,39`** *(stable à 99,5 %)* | **`38,70`** *(stable)* |

---

## 4. Analyse Scientifique (Ce qui fonctionne vraiment & découvertes inattendues)

1. **Découverte #1 — Le méta-apprentissage bi-niveau est NON NÉGOCIABLE pour le TTT en ligne :**  
   Faire de la descente de gradient pendant l'inférence sur un modèle pré-entraîné normalement (`StdPretrain_NaiveTTT` = **`33,5 %`**) échoue presque autant que des poids figés (`InContext_RAG_Frozen` = `39,2 %`). En revanche, **méta-initialiser les poids en bi-niveau (TTT-E2E)** fait exploser l'exactitude OOD de **`37,0 %` → `71,4 %`** (**+34,4 pts**) dès la Phase 1 !
2. **Découverte #2 — La porte de surprise à hystérésis 2-coups résout le changement de règles en vol :**  
   Sans porte de surprise, `MetaTTT_K1_NoGate` s'effondre à **`26,6 %`** sur les 8 premiers tours après un changement de règle non annoncé car son buffer mélange anciennes et nouvelles règles. Avec notre porte de surprise à hystérésis (Run 1 sans hystérésis faisait perdre `5 pts` de plafond final à cause de faux positifs ; Run 2 avec hystérésis 2-coups les élimine totalement !), la détection atteint **`87,5 %`** (pic moyen **×9,7**), la récupération rapide bondit à **`45,1 %`** (`+18,5 pts`) et l'AUC globale gagne **`+9,9 pts`** (`47,4 % → 57,3 %`).
3. **Découverte #3 — Nuance honnête sur la profondeur récurrente ($K=1$ vs $K=4$, Piège #2 vérifié !) :**  
   Contrairement à la *hype*, empiler $K=4$ itérations latentes sur un seul bloc partagé **double la latence par tour** (`11,9 ms → 22,8 ms`) et **×2,5 le coût du méta-entraînement de 2e ordre** sans battre `K=1` sur des règles logiques peu profondes — et en 2e ordre exact, $K=4$ sur-conditionne même la courbure sur les familles d'entraînement (`60,2 %` vs `66,7 %` en `K=4_1stOrder_FOMAML` et `K=1`). La profondeur récurrente n'est un gain net que lorsque la profondeur logique du problème dépasse une passe unique.
4. **Découverte #4 — Preuve directe de la *Loss of Plasticity* et de son remède architectural (`Q14`) :**  
   Sur 60 changements séquentiels, le SGD continu sur tous les poids perd **`-26,8 pts`** de plasticité (`75,3 % → 48,5 %`) — reproduisant directement le phénomène de Dohare & Sutton (*Nature*, 2024). Le simple *Continual Backpropagation* appliqué sur tous les poids ne récupère qu'une fraction (`-21,3 pts`), car il perturbe aussi le cœur méta-appris. En revanche, **isoler la plasticité rapide dans des poids *In-Place* dédiés tout en protégeant le cœur lent méta-appris (+ hygiène douce)** maintient **`79,8 %`** de moyenne sur 60 changements (`80,0 % → 76,0 %`, **6,7× moins de dégradation**).
5. **Limite ouverte lucide sur la fonction de valeur interne $V_\phi(z)$ :**  
   La calibration en ligne découplée divise par **2,6** l'erreur de calibration (`ECE 0,289 → 0,110`) et porte l'AUROC à **`0,631`** (largement au-dessus de la métacognition verbale LLM `~0,51`), mais reste encore loin d'une intuition humaine (`> 0,85`) sur des règles totalement inédites — confirmant l'analyse de Sutskever sur la difficulté réelle d'une fonction de valeur OOD universelle.

---

## 5. Conclusion & Suite pour Lazarus v2

L'**Expérience #008** prouve expérimentalement, sur un vrai moteur neuronal de **`0,255 Mo`** (`18/18` tests `pytest` verts), qu'un **petit moteur de raisonnement continu** peut apprendre des règles de jeu OOD en temps réel, détecter un changement de règles inopiné (×9,7 surprise), se ré-adapter presque deux fois plus vite, rejeter des données empoisonnées par rollback atomique, et survivre à **60 changements séquentiels sans effondrement de plasticité** (`79,8 %` vs `60,6 %` SGD naïf).  
**Prochaine étape :** porter cette brique **Hystérésis Surprise + *In-Place TTT* + Calibration $V_\phi$** sur nos SLMs locaux **Qwen2.5-7B / Qwen3-8B en Apple MLX** (MacBook Pro M5 Pro ≤ 16 Go) et sur un jeu multi-tours textuel/symbolique (type *AgentOdyssey* / *ARC* local).
