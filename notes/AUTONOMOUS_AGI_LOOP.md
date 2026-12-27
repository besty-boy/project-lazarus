# Vers l'Apprentissage Autonome Local — La Boucle Cognitive `Problème → Identification → Apprentissage → Solution`

> **Question de fond :** Comment passer d'un modèle qui attend qu'on lui donne des faits (`/teach`) à un **petit modèle local (≤ 16 Go sur MacBook Pro M5 Pro)** capable d'un **apprentissage autonome proche du cerveau humain** — et quelle est la distance réelle vers une AGI locale ?

---

## 1. Analogie Neuroscientifique : Comment le cerveau humain résout l'inconnu

Un humain confronté à un problème qu'il ne sait pas résoudre ne reste pas bloqué et n'attend pas qu'on ré-entraîne tout son cerveau sur Internet. Il exécute en boucle un cycle à **4 temps** :

| Étape humaine | Région cérébrale (analogie) | Ce qui manque à un LLM classique | Brique **LazarusMind** (v0.2) |
| :--- | :--- | :--- | :--- |
| **1. Un problème** | Cortex sensoriel & mémoire de travail | Reçoit un prompt et génère aveuglément un token après l'autre | Reçoit une tâche / énigme / règle inconnue |
| **2. Identification** | **Cortex Préfrontal & ACC** *(détection de conflit / erreur)* | Surestime ses erreurs (AUROC ~0,51 dans `arXiv:2609.34864`) | **`MetacognitiveMonitor`** : croise **3 signaux objectifs** (entropie des logits + désaccord multi-hypothèses + vérificateur) pour diagnostiquer la lacune exacte |
| **3. Apprentissage** | **Système 2 + Hippocampe + Curiosité (Inférence Active)** | Poids figés : ne peut ni s'exercer ni modifier ses synapses | **Boucle Autonome** : `CurriculumProposer` (AZR / R-Zero) génère des sous-problèmes ciblés → résolution **Système 2** ancrée dans un vérificateur → **TTT / Sommeil** (O-LoRA + SDFT + Replay) |
| **4. Solution & Cristallisation** | **Consolidation Néocorticale & Ganglions de la base** *(réflexes)* | Oublie sa découverte dès que la fenêtre de contexte se ferme | **Double cristallisation** : **S2 → S1** (poids lents pour répondre en 1 passe) + **S2 → S0** (`SkillLibrary` : règle/programme vérifié réutilisable à coût nul) |

---

## 2. Les 4 Déductions Fondamentales issues de la littérature 2024–2026

### Déduction A — La métacognition verbale est une illusion ; elle doit être *architecturale*
Les papiers `Mirror` (`arXiv:2604.19809`) et `arXiv:2609.34864` prouvent que demander à un LLM « Es-tu sûr ? » ne fonctionne pas. Pour que le modèle identifie fiablement ses lacunes, `MetacognitiveMonitor` mesure **objectivement** :
1. **La surprise / entropie** $H(p(\cdot \mid x))$ de ses prédictions Système 1,
2. **La variance d'auto-cohérence** sur $K$ hypothèses indépendantes,
3. **Le retour binaire/numérique d'un vérificateur** (exécuteur Python, équation, tests unitaires, cohérence logique).

Si un seul de ces signaux indique un échec ou une haute incertitude, le routeur **refuse de deviner** et bascule en mode `LEARN_AUTONOMOUSLY`.

### Déduction B — Zéro donnée humaine ne veut pas dire zéro ancrage !
**Absolute Zero (`2505.03335`)** et **R-Zero (`2508.05004`)** prouvent qu'un petit modèle (dès **Qwen3-4B** !) peut progresser seul sans dataset humain, **à une condition absolue** : disposer d'une **boucle de feedback ancrée** (exécuteur de code ou vérificateur) qui distingue sans ambiguïté une vraie découverte d'une hallucination. Sans vérificateur, l'auto-apprentissage mène au *Model Collapse*.

### Déduction C — Un modèle 8B + TTT rivalise avec l'humain sur des règles nouvelles
**Akyürek et al. (MIT, `2411.07279`)** démontrent qu'un modèle **8B** (exactement notre budget M5 Pro 24 Go !) atteint **53 % à 61,9 % sur ARC** grâce à quelques pas de gradient *au moment du test*. En reliant ce **TTT** à notre consolidation **Sommeil (O-LoRA + SDFT + Replay)**, le modèle ne se contente plus de réussir une fois : **il garde définitivement la compétence apprise**.

### Déduction D — « Think Once, Act Fast » (Système 2 → Système 1 + Système 0)
D'après **Yu et al. (`2407.06023`)**, **Program Distillation (`2611.19461`)** et **JevRSI (`2611.22432`)**, la vraie efficacité d'un cerveau (20 Watts !) vient du fait qu'il **amortit** son coût de réflexion :
- **1re rencontre avec un problème nouveau :** coûteux (Système 2 + Exploration + TTT + Sommeil).
- **2e rencontre (même famille de problèmes) :** **instantané** via **Système 1** (poids consolidés) ou **Système 0** (compétence cristallisée dans `SkillLibrary`).

---

## 3. Architecture de `LazarusMind` (Boucle Cognitive Complète)

```
                   ┌──────────────────────────────────────────┐
                   │   1. UN PROBLÈME (inconnu / nouveau)     │
                   └────────────────────┬─────────────────────┘
                                        ▼
              ┌──────────────────────────────────────────────────┐
              │  2. IDENTIFICATION (MetacognitiveMonitor)        │
              │  • Essai rapide Système 1 (poids + SkillLibrary) │
              │  • Mesure Entropie + Auto-Cohérence + Vérif.     │
              └──────────┬───────────────────────────┬───────────┘
                         │ Confiant & Vérifié        │ Lacune détectée !
                         ▼                           ▼
              ┌────────────────────┐     ┌────────────────────────────────────────┐
              │ RÉPONSE INSTANTANÉE│     │  3. APPRENTISSAGE AUTONOME             │
              │ (Système 0 ou S1)  │     │  • CurriculumProposer (AZR / R-Zero)   │
              └────────────────────┘     │    génère des sous-problèmes ciblés    │
                                         │  • Système 2 + Vérificateur explore    │
                                         │    et découvre les solutions exactes   │
                                         │  • Consolidation Sommeil (O-LoRA +     │
                                         │    SDFT + Replay + Stability Canary)   │
                                         └───────────────────┬────────────────────┘
                                                             ▼
                                         ┌────────────────────────────────────────┐
                                         │  4. SOLUTION & CRISTALLISATION         │
                                         │  • Résout le problème initial (vérifié)│
                                         │  • S2 → S1 : acquis dans les poids     │
                                         │  • S2 → S0 : règle dans SkillLibrary   │
                                         └────────────────────────────────────────┘
```

---

## 4. Bilan Lucide : Jusqu'où cela nous mène-t-il vers une « AGI locale » ?

Dans l'esprit scientifique de Project Lazarus, distinguons clairement **ce qui fonctionne déjà en local (≤ 16 Go sur M5 Pro)** de **ce qui reste ouvert en recherche fondamentale** :

| Dimension d'une AGI humaine | Faisable sur M5 Pro 24 Go avec `LazarusMind` ? | Ce qu'il reste à résoudre pour une vraie AGI |
| :--- | :---: | :--- |
| **Apprentissage continu sans oubli** | **Oui** *(prouvé en Exp #001 : 100 % rétention, BWT +4,2 %)* | Capacité finie sur des années d'usage → compression périodique |
| **Identification autonome de ses lacunes** | **Oui** *(métacognition architecturale : entropie + vérificateur)* | Détecter l'ignorance dans les domaines *sans* vérificateur formel |
| **Auto-apprentissage zéro-donnée (code, maths, logique)** | **Oui** *(AZR / R-Zero + TTT + Exécuteur Python)* | Généraliser le self-play aux domaines flous / créatifs / sociaux |
| **Amortissement Système 2 → Système 1 / 0** | **Oui** *(Sommeil S2→S1 + SkillLibrary S2→S0)* | Décider dynamiquement quand remettre en cause un réflexe S0/S1 obsolète |
| **Modèle du monde physique & sensorimoteur** | **Partiel** *(un SLM texte seul n'a pas de physique incarnée)* | Coupler le SLM à un petit modèle du monde latent (**JEPA / LeWorldModel**, ~15M params !) |

**Conclusion de la déduction :** Un petit modèle local **7B–8B 4-bit** sur MacBook Pro M5 Pro ne deviendra pas une superintelligence omnisciente du jour au lendemain, **mais** en lui donnant la boucle **`Problème → Identification → Apprentissage → Solution`** ancrée dans un vérificateur local + un cycle Éveil/Sommeil, il franchit la barrière fondamentale qui sépare un *perroquet statistique figé* d'un **véritable agent cognitif auto-évolutif**.
