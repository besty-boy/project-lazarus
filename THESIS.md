# Thèse de Recherche — Project Lazarus

## 1. Thèse Centrale (Falsifiable en une phrase)

> **Une mémoire procédurale modulaire de `1–3 Mo` par compétence (`LoRASkillBank` en LoRA-FA orthonormé, indexée par surprise avec Ancre Zéro et `Pure-Recall Lock`), permet à un petit modèle de langage local (`7B–8B` quantifié 4-bit, `≤ 16 Go` RAM unifiée) d'accumuler, rappeler sans identifiant de tâche et composer des compétences sans oubli catastrophique ni dérive du modèle général — là où le fine-tuning continu échoue et où le *serving* cloud mutualisé est structurellement désavantagé.**

---

## 2. Pourquoi cet angle est stratégique (et non une course perdue contre le cloud)

1. **Physique du *serving* (`batch = 1` local vs *batching* cloud) :** les data centers cloud rentabilisent leurs GPU en partageant **exactement les mêmes poids figés** entre des centaines d'utilisateurs simultanés. Modifier des poids par utilisateur ou par session brise ce *batching*. À l'inverse, un appareil local (`MacBook Pro M5 Pro`, `batch = 1`, `307 Go/s` de mémoire unifiée dédiée) peut adapter, archiver et commuter des adaptateurs de `1–3 Mo` en temps réel sans pénaliser aucun autre utilisateur et en gardant 100 % des données privées.
2. **Séparation stricte *tronc général* vs *compétences modulaires* :** nos mesures sur 7B/8B ([Exp #011](./experiments/011-m5-pro-mlx-lora-skill-bank.md)) montrent qu'un adaptateur puissant (`q+v+o+down`) qui spécialise le modèle dégrade le modèle général tant qu'il reste monté (`Canary +4,65` à `+5,04`). La solution n'est pas de diluer les compétences dans un poids unique figé, mais de les **isoler en cartouches FP16 commutables** autour d'une **Ancre Zéro ($\Delta W = 0$)**.

---

## 3. Quatre Hypothèses Falsifiables (`H1–H4`)

| ID | Hypothèse | Métrique de validation / falsification (pré-enregistrée avant Exp #012) | État actuel |
| :---: | :--- | :--- | :--- |
| **`H1` — Rappel aveugle & rétention (`BWT ≈ 0`)** | Sur 4 tâches externes publiques en **régime *Few-Shot Online CL*** (`N_train=48`, `N_test=100`/tâche : `DBpedia-14`, `Yelp`, `Yahoo`, `AG News`), `LoRASkillBank` **route aveuglément sans identifiant de tâche (`Routing ≥ 90 %`)**, maintient `BWT ≈ 0` face à `SeqLoRA` qui oublie, et égale ou dépasse `Zero-Shot` *(sachant que `Zero-Shot` 7B peut déjà plafonner à `> 90 %` sur `Yelp`/`AG News`, le gain net est surtout attendu sur les taxonomies 10–14 classes `DBpedia`/`Yahoo` et contre la dérive de `SeqLoRA`)*. | **Routage aveugle (`%`)** *(test non trivial clé, `BWT ≈ 0` seul étant garanti par construction si le routage est juste)*, `AA`, `BWT`, multi-ordres (`Exp #012`). | Validée sur arène interne (`Exp #011`) ; **pré-enregistrée pour Exp #012**. |
| **`H2` — Intégrité du modèle général (`Canary Δ = 0`)** | Sur un Canary externe jamais vu (`google/boolq`, `N = 80`), l'**Ancre Zéro** (`min_zero_anchor_gain = 0,35`) rejette tous les skills archivés (`adopted=False`) et maintient `BoolQ` strictement intact (`|Δ| ≈ 0`), là où `SeqLoRA` dérive. | Rejet Ancre Zéro (`adopted=False`), exactitude & NLL sur `BoolQ` jamais vu. | Validée sur `alien_cobalt` + Canary interne (`Δ = 0,0000`, `Exp #011`) ; **pré-enregistrée pour Exp #012**. |
| **`H3` — Protection Post-Rappel (`Pure-Recall Lock`)** | Après un rappel 1-shot sur micro-batch de sondage (`2–4` exemples), un TTT non protégé détruit la compétence rappelée (dégénérescence en boucle sur 7B/8B) ; le verrou `Pure-Recall Lock` (`0` pas sous `0,25` nats) préserve 100 % de la compétence. | Ablation `Step 0` vs `Protected` vs `Unprotected` sur 7B/8B (`Exp #011`) + diagramme de phase 5 seeds (`Exp #013D`). | **Confirmée (65K, 7B/8B & 5 seeds `Exp #013D`)** : `-9,1` à `-9,9 pts` en non protégé vs optimal à `0` pas. |
| **`H4` — Composition linéaire & base Stiefel (`A^T A = I`)** | Geler une base $A$ **orthonormée** (*Stiefel*) rend $\Delta W = AB$ identifiable entre tâches et la superposition de Boltzmann strictement linéaire (zéro terme croisé). | Ablation A/B 5 seeds `Unfrozen` vs `Kaiming` vs `Stiefel` (`Exp #013A`) + `--basis` sur M5 Pro (`Exp #012`). | **Confirmée 5 seeds (`Exp #013A`)** : Stiefel bat Kaiming sur 100 % des métriques (`+2,7 pts` hybride, `CrossTerm=0,0000`, $\kappa=1,00$) à `0,5×` RAM ; à confirmer sur 7B (`Exp #012`). |

---

## 4. Positionnement par Rapport à l'État de l'Art (2023–2026)

| Approche publiée | Mécanisme | Limite documentée dans la littérature | Réponse de Lazarus (`LoRASkillBank`) |
| :--- | :--- | :--- | :--- |
| **O-LoRA** *(EMNLP 2023)* | Sous-espaces orthogonaux fixes | **Dilemme d'orthogonalité** (*CoDe-LoRA*, EMNLP 2026) : l'isolation rigide bloque le transfert entre tâches proches et sature le rang. | Cartouches indépendantes `B_m` dans une base partagée + **mélange linéaire de Boltzmann** quand deux tâches se recouvrent. |
| **SLAO** *(ICLR 2026)* & **SOAR** *(Oct. 2026, `2610.16664`)* | Fusion continue dans un **seul** adaptateur (variété de Stiefel + alignement Procrustes) | Mémoire constante, mais un adaptateur unique finit par compresser et faire interférer des tâches contradictoires. | Reprend l'idée d'une **base $A$ orthonormée (Stiefel)** pour l'identifiabilité, mais garde des cartouches $B_m$ séparées (`1–3 Mo`/skill) + **Ancre Zéro** hors domaine. |
| **SLoRA** *(ACL 2026)* & **CoDe-LoRA** *(EMNLP 2026)* | Élagage du bruit LoRA / découplage universel vs spécifique | Suppose un entraînement hors-ligne par tâche sans mécanisme de rappel 1-shot ni protection contre l'overfit 2-shot en ligne. | **Sélection par surprise *forward-only* (`< 500 ms`)** sans label de tâche + **`Pure-Recall Lock`** contre l'effondrement en ligne. |
| **LaCT / Elastic TTT** *(ICLR / Avr. 2026, `2604.07350`)* | Poids rapides mis à jour *in-forward* + consolidation EWC | Documente la dérive des poids rapides à l'inférence (*catastrophic forgetting at inference time*). | Convergence directe avec notre `Pure-Recall Lock` ; `LoRASkillBank` fournit la mémoire persistante inter-sessions qui manque aux états *in-forward*. |

---

## 5. Discipline de Périmètre

Pour éviter toute dispersion et maintenir une chaîne de preuve évaluable par un lecteur externe :
- **Axe principal actif (Cœur de la thèse) :** `LoRASkillBank` (`LoRA-FA` orthonormé + rappel par surprise + Ancre Zéro + `Pure-Recall Lock`) sur SLMs **7B–8B Apple Silicon MLX (`≤ 16 Go`)**, validé sur **benchmarks externes standards multi-ordres** (`Exp #012+`).
- **Travaux exploratoires & contexte (gelés comme fondations, non prioritaires) :** prototypes CPU `49K–76K` ([`Exp #006` JEPA](./experiments/006-stage4-local-jepa-world-model.md), [`Exp #008–#010` Lazarus v2–v4](./experiments/010-lazarus-v4-relational-slot-attention.md)) et veille post-Transformer ([`POST_TRANSFORMER_ON_DEVICE_ARCHITECTURES.md`](./notes/POST_TRANSFORMER_ON_DEVICE_ARCHITECTURES.md)). Ils ont permis d'isoler les lois empiriques avant le passage à l'échelle 7B, mais ne constituent pas des chantiers concurrents.
