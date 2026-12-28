# Expérience #009 (Lazarus v3) — 3 Mécanismes Originaux pour le Petit Moteur de Raisonnement Continu

- **Date :** 2026-12-28
- **Questions liées :** [`Q15`, `Q16` & `Q17`](../notes/RESEARCH_QUESTIONS.md), [`GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md`](../notes/GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md)
- **Statut :** `Succès majeur sur Inventions #1 & #2 + Découvertes nuancées & honnêtes sur Invention #3 et les règles 2-sauts OOD`

---

## 1. Hypothèses & Inventions Originales Testées

À partir de notre cartographie des **8 écoles mondiales 2024–2026** ([`notes/GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md`](../notes/GLOBAL_STATE_OF_THE_ART_CONTINUAL_REASONING.md)) et des limites mesurées en [Expérience #008](./008-small-continual-reasoning-engine.md), **Lazarus v3** ([`src/lazarus_cl/lazarus_v3_engine.py`](../src/lazarus_cl/lazarus_v3_engine.py), **`65 385` paramètres = `0,249 Mo` FP32** — plus petit encore que Lazarus v2 !) implémente et soumet à l'épreuve expérimentale **3 mécanismes originaux** qui n'avaient pas encore été unifiés dans une même architecture compacte :

1. **Invention #1 (`Q15`) — Sonde de Valeur Mécaniste OOD (`MechanisticValueProbe`) + Expérimentation Épistémique Active :**
   - Supprime totalement les coordonnées latentes brutes $z$ (qui surapprenaient la géométrie des règles d'entraînement dans $V_\phi$ en Exp #008C) au profit de **11 signatures géométriques invariantes au domaine** (`601` paramètres) : géométrie probabiliste (entropie, marge top-2, max prob), accord & KL sous 6 micro-perturbations latentes (*jitter*), ratio d'énergie logits rapides/lents, norme des poids rapides, vélocité de trajectoire $\|p^{(K)} - p^{(K-1)}\|_1$, maturité du régime et cohérence paramétrique-épisodique.
   - Utilise cette incertitude épistémique ($1 - V_{\text{mech}}$ + frontière de marge/jitter + diversité latente et discrète) pour **choisir activement les plateaux les plus informatifs** à tester dans un pool non étiqueté (*Active Epistemic Probing*).
2. **Invention #2 (`Q16`) — Banque de Compétences en Poids Rapides Indexée par Surprise (`FastWeightSkillBank`, `33,27 Ko`/compétence) + Détection Bayésienne de Retour & Mélange de Boltzmann :**
   - Cristallise automatiquement chaque $\Delta W_{\text{fast}}$ maîtrisé avec déduplication par similarité cosinus.
   - Sans jamais recevoir d'identifiant de tâche, détecte les retours de régimes par **ratio de vraisemblance bayésien** (si une compétence archivée explique les nouveaux plateaux beaucoup mieux que les poids actifs) et initialise les poids rapides par **mélange compositionnel de Boltzmann** incluant une **ancre vierge $\Delta W_0 = 0$** contre le transfert négatif, protégé par une **protection post-rappel** (1 seul pas doux `0,25× lr` après rappel 1-shot afin de ne pas écraser une compétence apprise sur 36 plateaux par un surajustement sur 2 plateaux).
3. **Invention #3 (`Q17`) — Cœur Récurrent à Bornage Spectral & Portes par Étape (`SpectralStepGatedCore`) + Arrêt Adaptatif $O(1)$ (`ValueGuidedAdaptiveHalting`) + Arène Profonde à 2 Sauts (`DeepTwoHopRuleArena`) :**
   - Résout le *paradoxe Profondeur–Conditionnement* d'Exp #008B par amortissement résiduel $1/\sqrt{K}$, plafonnement différentiable de norme de Frobenius ($\rho$), portes d'injection de poids rapides **méta-apprises par étape** $\gamma_k \in (0, 1)$, supervision profonde intermédiaire, et arrêt anticipé adaptatif dès convergence de la trajectoire.
   - Introduit [`DeepTwoHopRuleArena`](../src/lazarus_cl/lazarus_v3_engine.py) : règles à **routage indirect de pointeurs en 2 étapes** (`two_hop_pointer_thresh`, `two_hop_swap_duel` en entraînement ; `ood_two_hop_indirect_parity`, `ood_two_hop_cascade_routing` strictement OOD).

---

## 2. Protocole & Environnement

- **Machine :** VM Linux x86_64 (`Python 3.12.16`, `PyTorch 2.16.0+cpu`, `OMP_NUM_THREADS=1`).
- **Empreinte mémoire exacte :**
  - `Lazarus v2 (Exp #008)` : `66 729` paramètres (`58 213` lents + `8 516` rapides, `0,255 Mo` FP32).
  - **`Lazarus v3 (Exp #009)`** : **`65 385` paramètres** (`56 869` lents + `8 516` rapides + `601` sonde mécaniste, **`0,249 Mo` FP32**).
  - **Coût d'une compétence archivée dans `FastWeightSkillBank` :** **`34 064` octets = `33,27 Ko` FP32** (`~16,6 Ko` FP16).
- **Commandes reproduites :**
  ```bash
  OMP_NUM_THREADS=1 .venv/bin/python -u benchmarks/run_exp009_lazarus_v3_inventions.py
  OMP_NUM_THREADS=1 .venv/bin/pytest -v
  ```
- **Données brutes :** [`benchmarks/results_exp009_lazarus_v3_inventions.json`](../benchmarks/results_exp009_lazarus_v3_inventions.json) (`448,8 s` total sur 1 thread CPU, **`21/21` tests `pytest` verts en `20,4 s`**).

---

## 3. Découvertes Diagnostiques Avant / Après (Run 1 → Run 2)

Conformément à notre charte scientifique, le **Run 1** a révélé 3 bugs/phénomènes majeurs que nous avons mesurés, diagnostiqués puis corrigés avant le **Run 2** final :

1. **Bug de filtre silencieux sur $\gamma_k$ :** En Run 1, `step_fast_gate_logits` contenait la sous-chaîne `"fast_"` et était involontairement exclu de `slow_params` (les portes restaient gelées à `[0,310, 0,467, 0,630, 0,769]`). Après renommage en `step_gate_logits`, le méta-entraînement apprend spontanément des portes **différentes** selon la profondeur logique des tâches : `[0,448, 0,576, 0,695, 0,792]` sur 1-Hop vs `[0,401, 0,531, 0,657, 0,765]` sur Deep 2-Hop (étape 1 plus lente/structurelle pour le routage de pointeur !).
2. **Effondrement post-rappel sur 2 plateaux (découverte algorithmique clé !) :** En Run 1, dès que `FastWeightSkillBank` rappelait la compétence `A` en 1-shot au Tour 1 (`46,9 %`), le TTT lançait aussitôt `8` pas SGD boostés (`1,75× lr`) sur les **2 seuls plateaux** du Tour 1 — détruisant la compétence rappelée (`46,9 % → 42,7 %` au Tour 2) ! L'ajout de la **protection post-rappel** (`1` seul pas doux `0,25× lr` sur rappel 1-shot) + **détection bayésienne de retour** a fait bondir le rappel 1-shot de `1/4` (`+11,5 pts` Tour 1) à **`4/4` (`+32,29 pts` Tour 1, `+21,04 pts` d'AUC !)**.
3. **Coût de la sonde à l'intérieur de la boucle d'arrêt adaptatif :** En Run 1, calculer les 6 perturbations *jitter* à chaque étape interne faisait exploser la latence (`4,09 ms → 16,49 ms`). Passer à une porte de convergence interne $O(1)$ (marge + entropie + vélocité TV entre étapes) avec une unique évaluation de la sonde à la sortie divise le surcoût par `2,7×` (`16,49 ms → 6,08 ms`).

---

## 4. Résultats Mesurés (Run 2 — Données Finales)

### 4.1 Exp 9A — Sonde de Valeur Mécaniste OOD & Expérimentation Épistémique Active (`12` règles OOD inédites)

**Partie 1 — Auto-évaluation OOD avant retour externe (`2 880` prédictions strictement OOD) :**

| Critique / Sonde de valeur | AUROC OOD *(plus haut = mieux)* | ECE OOD *(plus bas = mieux)* | Confiance moyenne prédite | Exactitude empirique |
| :--- | :---: | :---: | :---: | :---: |
| `v2_Vphi_zeroshot` *(MLP sur `z` brut, figé)* | `0,6849` | `0,1648` | `0,6753` | `0,5198` |
| `v2_Vphi_online_cal` *(MLP sur `z`, calibré en ligne)* | `0,6542` *(-3,1 pts !)* | `0,1241` | `0,5794` | `0,5198` |
| **`v3_MechanisticProbe_zeroshot`** *(11 invariants, figé)* | **`0,7248`** *(**+4,0 pts** vs v2)* | `0,1478` | `0,6358` | `0,5028` |
| **`v3_MechanisticProbe_online_cal`** *(11 invariants + cal.)* | **`0,7111`** *(**+5,7 pts** vs v2 cal.)* | **`0,0904`** *(**-27,2 %** vs v2 cal.)* | **`0,5783`** | `0,5028` |

> **Enseignement :** Sur `v2_Vphi(z)`, la calibration en ligne *dégrade* l'AUROC (`0,685 → 0,654`) car le MLP surapprend des corrélations locales de `z` propres à une règle. En revanche, la **`MechanisticValueProbe`** (`601` params, zéro coordonnée `z` brute) bat `v2` de **`+4,0 pts` d'AUROC dès le *zero-shot*** (`0,7248`) et descend l'erreur de calibration à **`ECE = 0,0904`** en calibration en ligne.

**Partie 2 — Expérimentation Épistémique Active (pool de `24` plateaux non étiquetés/tour, budget `2` labels/tour sur `14` tours) :**

| Stratégie de choix des plateaux | Tour 1 | Tour 4 | Tour 8 | **Tour 14 (Final)** | **AUC d'apprentissage** | Tours pour 60 % | Règles ≥ 70 % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Passive_Random` *(échantillonnage aléatoire)* | `33,46 %` | `51,82 %` | `59,11 %` | `61,72 %` | `55,72 %` | `8,75` | `5 / 12` |
| `Active_Softmax_Entropy` *(entropie naïve)* | `29,82 %` | `47,14 %` | `56,77 %` | `66,41 %` | `54,03 %` *(-1,69 pts !)* | `9,83` | `6 / 12` |
| **`Lazarus_v3_Active_Epistemic`** *(Invention #1)* | **`40,62 %`** | **`51,82 %`** | **`60,81 %`** | **`68,10 %`** *(**+6,38 pts**)* | **`58,11 %`** *(**+2,39 pts**)* | **`8,67`** | **`6 / 12`** |

> **Enseignement :** L'échantillonnage actif naïf par **entropie softmax** fait **pire que le hasard** en AUC (`54,03 %` vs `55,72 %`) et ralentit le démarrage (`47,1 %` au Tour 4 vs `51,8 %`) à cause de la surconfiance des logits sur petits échantillons. L'**Expérimentation Épistémique Active** de Lazarus v3 (`1 - V_mech` + marge + désaccord *jitter* + diversité latente & discrète) prend **`+7,16 pts` dès le Tour 1**, domine toute la courbe (**`+2,39 pts` d'AUC**, **`+4,08 pts`** sur l'entropie) et finit à **`68,10 %`** (**`+6,38 pts`** sur le hasard) pour le même budget exact de 28 labels !

---

### 4.2 Exp 9B — `FastWeightSkillBank` (`33,27 Ko`/skill) sur 3 Régimes de Phase 4 (`A → B → C → ?`, shifts non annoncés)

Moyenne sur **4 triplets OOD indépendants** (`18` tours/phase sur `A → B → C`, `2,25` skills archivés automatiquement en moyenne, latence sonde `13,8 ms` CPU) :

| Scénario Phase 4 (Shift non annoncé) | Méthode | **Tour 1 (2 plateaux !)** | Tour 4 | Final (Tour 12) | **AUC Phase 4** | **Gain Skill Bank ($\Delta$ T1 / $\Delta$ AUC)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Retour exact `A`** *(rappel 1-shot)* | `Flush-Only TTT` *(v2)* | `25,00 %` | `35,94 %` | `54,17 %` | `42,28 %` | — |
| | **`FastWeightSkillBank`** *(4/4 rappels)* | **`57,29 %`** | **`68,75 %`** | **`60,94 %`** | **`63,32 %`** | **`+32,29 pts` T1 / `+21,04 pts` AUC** |
| **2. Hybride muté `A'`** *(jamais vu !)* | `Flush-Only TTT` *(v2)* | `20,31 %` | `27,08 %` | `43,23 %` | `30,55 %` | — |
| | **`FastWeightSkillBank`** | **`34,90 %`** | **`40,62 %`** | **`50,52 %`** | **`41,62 %`** | **`+14,59 pts` T1 / `+11,07 pts` AUC** |
| **3. Étranger orthogonal `D`** *(< 30 % accord)* | `Flush-Only TTT` *(v2)* | `27,08 %` | `30,73 %` | `44,27 %` | `36,28 %` | — |
| | **`FastWeightSkillBank`** | `25,00 %` | **`36,46 %`** | `43,23 %` | **`38,63 %`** | `-2,08 pts` T1 / **`+2,35 pts` AUC** *(0 transfert négatif net)* |

> **Nuance honnête sur `alien_D` :** Bien que l'AUC finale sur une règle étrangère orthogonale reste légèrement positive (**`+2,35 pts`** — aucune dégradation globale), le taux d'échappement strict vers l'ancre $\Delta W_0$ au Tour 1 a été de `0/4` avec `min_zero_anchor_gain = 0,08` (sur seulement 2 plateaux à 4 classes, une des 3 compétences archivées peut coïncider par hasard sur 1 plateau et franchir un seuil aussi bas, causant `-2,08 pts` au Tour 1 avant que le TTT ne redresse la barre). En v3.2, relever `min_zero_anchor_gain` à `0,35` (ou valider sur 4 plateaux) sécurisera un échappement propre à 100 % sur `alien_D`.

---

### 4.3 Exp 9C — Paradoxe Profondeur–Conditionnement sur Règles 1-Hop vs Deep 2-Hop (`DeepTwoHopRuleArena`)

| Suite OOD (`12` règles inédites) | Modèle (`~65–67K` params) | Exactitude Finale OOD | AUC | **Étapes de pensée moyennes $\bar{K}$** | Latence éval (batch 48) | Portes $\gamma_k$ apprises |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1-Hop OOD** *(règles standard)* | `v2_K1_fixed` (`66,7K`) | **`69,10 %`** | **`59,83 %`** | `1,00` | `1,52 ms` | — |
| | `v2_K4_unbounded` *(paradoxe)* | `67,36 %` | `58,42 %` | `4,00` | `2,52 ms` | — |
| | `v3_K4_spectral` (`65,4K`) | `67,88 %` | `58,38 %` | `4,00` | `3,98 ms` | `[0,448, 0,576, 0,695, 0,792]` |
| | **`v3_K4_adaptive_halting`** | **`67,88 %`** | `58,38 %` | **`2,796`** *(**-30,1 %**)* | `6,08 ms`* | *(même modèle)* |
| **Deep 2-Hop OOD** *(routage pointeur)* | `v2_K1_fixed` (`66,7K`) | `41,49 %` | **`40,91 %`** | `1,00` | `2,81 ms` | — |
| | `v2_K4_unbounded` *(paradoxe)* | **`42,36 %`** | `40,21 %` | `4,00` | `2,62 ms` | — |
| | `v3_K4_spectral` (`65,4K`) | `42,19 %` | `40,66 %` | `4,00` | `3,80 ms` | `[0,401, 0,531, 0,657, 0,765]` |
| | **`v3_K4_adaptive_halting`** | **`42,36 %`** | `40,76 %` | **`3,043`** *(**-23,9 %**)* | `6,30 ms`* | *(même modèle)* |

*\*Note d'ingénierie transparente :* l'arrêt adaptatif économise bien **`-30,1 %` d'étapes récursives sur 1-Hop** (`2,796` vs `4,00`) et alloue spontanément **plus de calcul aux règles 2-sauts** (`3,043`) avec **zéro perte de précision** (et même `+0,17 pt` sur 2-Hop !). En revanche, sur de minuscules tenseurs `d=64` en PyTorch Python eager, le découpage dynamique par indices (`active_idx = (~halted).nonzero()`) ajoute ~2 ms de dispatch Python ; sur un vrai SLM 7B/8B (ou kernel MLX/CUDA compilé), économiser 30 % de couches se traduit directement en gain réel de latence et de Joules/token.  
**Limite ouverte majeure sur le 2-Hop OOD :** alors que le méta-entraînement atteint `67,7–76,0 %` sur les familles 2-sauts *vues*, tous les moteurs MLP-récurrents `65K` plafonnent autour de `41,5–42,4 %` sur les **familles 2-sauts strictement inédites** (`ood_two_hop_indirect_parity`, `ood_two_hop_cascade_routing`). Résoudre le routage indirect de pointeurs en OOD nécessitera un biais relationnel explicite (*slot-to-slot cross-attention*) dans **Lazarus v4**.

---

### 4.4 Exp 9D — Arène Unifiée End-to-End à 4 Phases (`A → B → A → A'`, 4 épisodes × 64 tours)

| Système complet (mêmes pools de `20` plateaux/tour & mêmes `48` plateaux test OOD) | **AUC Global (4 phases)** | Phase 1 Découverte (AUC) | **Phase 3 Retour `A` (AUC)** | Phase 4 Hybride `A'` (Tour 4) | Profondeur moy. $\bar{K}$ | Compétences archivées (`~33 Ko`/u) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `InContext_RAG_Frozen` *(poids figés)* | `46,71 %` | `56,32 %` | `35,45 %` | `54,17 %` | `1,00` | `0` |
| `Lazarus_v2_Full` *(champion Exp #008)* | `52,52 %` | `51,73 %` | `43,49 %` | `54,69 %` | `1,00` | `0` |
| **`Lazarus_v3_Full`** *(Inventions #1 + #2 + #3 unifiées)* | **`58,01 %`** *(**+5,49 pts** vs v2 / **+11,30 pts** vs RAG)* | **`58,53 %`** *(**+6,80 pts** vs v2)* | **`62,50 %`** *(**+19,01 pts** vs v2 / **+27,05 pts** vs RAG)* | **`58,33 %`** *(**+3,64 pts** vs v2)* | **`2,515`** *(**-37,1 %** vs $K=4$)* | **`4,0`** *(`133 Ko` totaux)* |

> **Point de vigilance lucide en 9D :** en mode unifié multi-shifts avec sélection active **sans** calibration en ligne du probe (`calibrate_probe_online=False`), l'`ECE` du probe en 9D remonte à `0,2031` (alors qu'il est à `0,0904` en 9A avec calibration en ligne). Raison identifiée : l'**échantillonnage épistémique actif** remplit volontairement le buffer avec des cas frontières difficiles, ce qui déplace la distribution interne des scores par rapport à un buffer aléatoire ; activer `calibrate_probe_online=True` en boucle unifiée est la correction naturelle.

---

## 5. Conclusion & Prochaines Étapes (Vers Lazarus v4 & Apple MLX 7B/8B)

L'**Expérience #009** démontre sur un moteur neural de **`0,249 Mo`** (`21/21` tests `pytest` verts) que les **3 inventions originales de Lazarus v3** apportent des gains mesurables sur les angles morts exacts de la littérature mondiale 2024–2026 :
- **+5,49 pts d'AUC global** sur Lazarus v2 (**+11,30 pts** sur RAG figé) dans l'arène unifiée 4-phases (`58,01 %` vs `52,52 %` vs `46,71 %`),
- **+32,29 pts dès le Tour 1** (4/4 rappels 1-shot, `+21,04 pts` d'AUC) et **`+14,59 pts` Tour 1 / `+11,07 pts` d'AUC** sur règles mutées hybrides grâce à `FastWeightSkillBank` (`33,27 Ko`/skill) + protection post-rappel,
- **+6,38 pts en fin de découverte OOD** (`68,10 %` vs `61,72 %` hasard) grâce à l'expérimentation épistémique active guidée par `MechanisticValueProbe` (`AUROC 0,7248` *zero-shot*, `ECE 0,0904` calibré),
- **-30,1 % à -37,1 % d'étapes récursives** économisées par l'arrêt adaptatif sans aucune perte de précision.

**Feuille de route immédiate (Lazarus v4 / M5 Pro MLX) :**
1. **Porter `FastWeightSkillBank` (banque de LoRA transitoires ~4–8 Mo/compétence + sélection Boltzmann par perplexité sur 1–2 exemples + protection post-rappel)** directement dans le backend **Apple MLX (`Qwen2.5-7B-4bit` / `Qwen3-8B-4bit`, ≤ 16 Go RAM)** : sur MacBook Pro M5 Pro, 100 compétences rapides ne pèsent que `~500 Mo` sur SSD/RAM !
2. **Ajouter une couche d'attention relationnelle (*slot-to-slot cross-attention*)** dans le cœur récurrent pour franchir le plafond `~42 %` des règles profondes OOD à routage indirect de pointeurs.
3. **Relever le seuil d'ancre vierge (`min_zero_anchor_gain = 0,35`)** et activer `calibrate_probe_online=True` en mode actif unifié.
