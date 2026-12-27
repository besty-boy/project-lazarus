# Architecture & Déduction Scientifique — Lazarus-CL (Apprentissage en Continu sur MacBook Pro M5 Pro 24 Go)

> **Question centrale :** Comment concevoir et implémenter un **petit modèle de langage (SLM)** capable d'**apprendre par lui-même en continu**, sans oubli catastrophique et sans *model collapse*, tout en tournant confortablement sur un **MacBook Pro M5 Pro 24 Go (plafond strict 16 Go de RAM unifiée)** ?

---

## 1. Déduction #1 — Pourquoi les approches naïves échouent

Avant de concevoir l'architecture, notre revue de la littérature 2023–2026 identifie **4 murs physiques et algorithmiques** qui font échouer toute approche simpliste :

| Approche naïve | Pourquoi elle échoue | Preuve scientifique |
| :--- | :--- | :--- |
| **1. Fine-tuning (SFT) en continu sur chaque conversation** | Le SFT est *off-policy* : il écrase les directions de poids existantes → **oubli catastrophique** rapide des capacités générales. | SDFT (`arXiv:2601.19897`), O-LoRA (`arXiv:2310.14152`) |
| **2. Tout mettre dans le contexte (RAG / long KV-cache seul)** | Le modèle **n'apprend rien** dans ses poids : il reste statique, sature le KV-cache, et n'intègre pas de nouvelles compétences procédurales. | SEAL (`arXiv:2506.10943`), *LM Need Sleep* (`arXiv:2606.03979`) |
| **3. Fast-weights / Titans seuls (sans consolidation lente)** | La mémoire rapide a une capacité fixe : sur des semaines d'utilisation, les anciens souvenirs sont évincés par la porte d'oubli. | Titans (`arXiv:2501.00663`), Nested Learning (`arXiv:2512.24695`) |
| **4. Auto-entraînement en boucle libre sur ses propres sorties** | Sans ancrage factuel ni vérificateur, les petites erreurs s'amplifient à chaque cycle → ***Model Collapse***. | *LM Need Sleep* (`arXiv:2606.03979`), SEAL (`arXiv:2506.10943`) |

**Déduction clé :** Un véritable SLM auto-apprenant ne peut pas avoir *une seule* vitesse d'apprentissage. Il doit combiner **plusieurs échelles de temps** (*Nested Learning*) et un **cycle Éveil / Sommeil** avec vérificateur de stabilité.

---

## 2. Déduction #2 — Physique du MacBook Pro M5 Pro (24 Go) & Choix du gabarit SLM

### Spécifications réelles de la cible matérielle
- **Mémoire unifiée :** 24 Go total, dont ~18 Go allouables au GPU ; **plafond strict Lazarus = 16 Go** pour préserver la fluidité de macOS.
- **Bande passante mémoire unifiée :** **307 Go/s** (M5 Pro — 2× la bande passante du M5 de base à 153 Go/s).
- **M5 GPU Neural Accelerators :** unités matricielles dédiées dans chaque cœur GPU, exploitées nativement par **Apple MLX** (macOS ≥ 26.2) → jusqu'à **4× plus rapide en Prefill et en passes backward QLoRA** (opérations *compute-bound*).

### Comparaison des gabarits pour l'apprentissage en continu

| Gabarit (4-bit MLX) | Poids | RAM Éveil (inférence) | RAM Sommeil (QLoRA + SDFT) | TPS estimé (M5 Pro) | Capacité d'auto-édition (SEAL / SDFT) | Verdict Lazarus-CL |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1.5B – 3B** *(ex. Qwen3-4B / Qwen2.5-3B)* | ~1,8–2,2 Go | ~3,0 Go | ~5,5 Go | ~100–130 tok/s | **Limitée** (SDFT < SFT à 3B car ICL faible) | Idéal **smartphone / ultra-rapide** (O-LoRA + Replay + Fast Memory) |
| **7B – 8B** *(ex. Qwen3-8B / Qwen2.5-7B)* | **~4,8 Go** | **~6,0 Go** | **~9,5–11,0 Go** | **~45–50 tok/s** | **Excellente** (SDFT +4 pts vs SFT ; SEAL bat GPT-4.1 synthétique !) | **SWEET SPOT OPTIMAL** sur M5 Pro 24 Go |
| **14B** *(ex. Qwen3-14B / Qwen2.5-14B)* | ~8,5 Go | ~10,5 Go | ~15,0–16,5 Go | ~25–28 tok/s | Très forte (SDFT +7 pts) | **Limite haute** (passe en éveil, serré en sommeil QLoRA) |

### Déduction décisive sur la mémoire SDFT (Astuce « Shared Frozen Base »)
Dans le papier SDFT (`arXiv:2601.19897`), il faut deux modèles : un **Élève** ($\theta$) et un **Enseignant EMA** ($\theta_{\text{EMA}}$). Charger deux modèles 8B en FP16 coûterait 32 Go — impossible sur 24 Go !
**Notre déduction :** En combinant **base 4-bit gelée (~4,8 Go)** + **QLoRA BF16 (rang $r=16$, ~45 Mo)**, l'Élève et l'Enseignant **partagent exactement les mêmes poids de base 4-bit en mémoire unifiée** ! Seuls les adaptateurs LoRA sont dupliqués pour l'EMA :
$$\text{Surcoût mémoire EMA Teacher} \approx 45\text{ Mo} \quad (< 0{,}3\% \text{ du budget de 16 Go !})$$

### Budget mémoire exact — Modèle 8B 4-bit sur M5 Pro (Plafond 16 Go)

| Composant | Phase Éveil (Wake) | Phase Sommeil (Sleep) |
| :--- | :---: | :---: |
| Base SLM 8B quantifié 4-bit (MLX) | 4,8 Go | 4,8 Go *(partagé Élève + EMA Teacher)* |
| KV-Cache (4k–8k tokens, quantifié 4/8-bit) | 0,6 Go | 0,4 Go *(séquences courtes de consolidation)* |
| `TitansFastMemory` (MLP 2 couches + momentum) | 0,15 Go | 0,15 Go |
| Tampon Épisodique (embeddings + SQLite/JSON) | 0,20 Go | 0,20 Go |
| Adaptateurs O-LoRA ($r=16$, BF16) + historique orthogonal + EMA | 0,15 Go | 0,35 Go |
| États optimiseur AdamW + activations (*grad checkpointing*) | 0,0 Go | 3,50 Go |
| **TOTAL MÉMOIRE ACTIVE** | **~5,9 Go** *(37 % du plafond)* | **~9,4 Go** *(59 % du plafond)* |

---

## 3. L'Architecture Lazarus-CL (3 Niveaux + Cycle Éveil / Sommeil)

Lazarus-CL synthétise les 5 avancées majeures de 2023–2026 en une architecture modulaire unifiée :

```
                         ┌──────────────────────────────────────────┐
                         │         ENTRÉE UTILISATEUR / FLUX        │
                         └────────────────────┬─────────────────────┘
                                              ▼
  ╔═════════════════════════════════════════════════════════════════════════════╗
  ║  PHASE D'ÉVEIL (WAKE) — Temps réel (~5,9 Go RAM, ~45–50 tok/s sur M5 Pro)   ║
  ║                                                                             ║
  ║  1. NIVEAU 1 — Mémoire Rapide (TitansFastMemory)                            ║
  ║     • Calcule la SURPRISE : S_t = η·S_{t-1} - θ·∇ℓ(M_{t-1}; k_t, v_t)       ║
  ║     • Met à jour M_t = (1 - α_t)·M_{t-1} + S_t (oubli adaptatif)            ║
  ║     • S'additionne par porte (MAG) aux représentations du SLM               ║
  ║                                                                             ║
  ║  2. NIVEAU 2 — Hippocampe Épisodique + Auto-Éditeur (SEAL)                  ║
  ║     • Si Surprise > seuil τ : capture l'épisode dans le Buffer Épisodique   ║
  ║     • Récupération hybride (cosinus + récence + surprise) pour le contexte  ║
  ║     • Auto-Éditeur SEAL : distille le fait brut en paires Q/R atomiques     ║
  ╚═══════════════════════════════════════════╤═════════════════════════════════╝
                                              │  Déclencheur : buffer plein,
                                              │  inactivité Mac, ou commande `sleep`
                                              ▼
  ╔═════════════════════════════════════════════════════════════════════════════╗
  ║  PHASE DE SOMMEIL (SLEEP) — Hors-ligne (~9,4 Go RAM, ~20–45s sur M5 Pro)    ║
  ║                                                                             ║
  ║  3. NIVEAU 3 — Consolidation Néocorticale (NREM + REM)                      ║
  ║     • Étape NREM (Consolidation anti-oubli) :                               ║
  ║       L_total = L_task + λ_orth · Σ ||A_t^T A_i||_F^2      (O-LoRA)         ║
  ║                        + λ_sdft · D_KL(π_θ || π_EMA)       (SDFT on-policy) ║
  ║                        + Replay équilibré (nouveaux + anciens épisodes)     ║
  ║     • Étape REM (Rêve / Dreaming) :                                         ║
  ║       Synthèse de questions croisées reliant nouveaux & anciens souvenirs   ║
  ║     • GARDE-FOU Anti-Collapse (Stability Canary) :                          ║
  ║       Vérifie la perte sur un jeu ancre immuable avant de valider ;         ║
  ║       si dégradation > δ_max → ROLLBACK automatique du snapshot LoRA !      ║
  ║     • Réinitialisation douce de la mémoire rapide (libère la plasticité)    ║
  ╚═════════════════════════════════════════════════════════════════════════════╝
```

---

## 4. Pourquoi chaque brique est indispensable (Table de déduction)

| Problème à résoudre | Brique Lazarus-CL | Rôle exact |
| :--- | :--- | :--- |
| Apprendre **immédiatement** dans la session sans attendre un fine-tuning | `TitansFastMemory` | Poids rapides mis à jour en $O(1)$ à chaque interaction via surprise + momentum + oubli adaptatif. |
| Savoir **quoi** retenir (ne pas mémoriser le bruit) | **Détecteur de Surprise** | Seuls les épisodes à forte erreur de prédiction (nouveauté réelle) entrent dans le tampon épisodique. |
| Apprendre **par soi-même** à partir de texte brut ou de conversations | `SelfEditor` (SEAL) | Réécrit l'expérience brute en faits atomiques et paires Q/R vérifiées qui s'impriment 10× mieux dans les poids. |
| Écrire **durablement** dans les poids sans oublier le passé | **O-LoRA + SDFT + Replay** | Orthogonalité géométrique (efficace dès <1B) + auto-distillation *on-policy* (efficace dès 7B) + rejeu épisodique. |
| Empêcher le ***Model Collapse*** sur le long terme | **Stability Canary + Rollback** | Garde un jeu ancre de vérification ; rejette toute mise à jour de sommeil qui dégrade les acquis fondamentaux. |
| Rester sous **16 Go RAM** sur MacBook Pro M5 Pro | **Base 4-bit MLX partagée + Memory Guard** | Base 4-bit gelée partagée entre élève et enseignant EMA + surveillance RAM active avant chaque phase de sommeil. |

---

## 5. Plan de validation expérimentale (dans ce dépôt)

Pour prouver scientifiquement cette architecture (et ne pas rester théorique), nous implémentons **`src/lazarus_cl/`** avec **deux backends** :
1. **Backend PyTorch (`torch`) — Vérifiable et reproductible partout (VM Linux / Colab / GPU) :**
   - Un vrai mini-Transformer autorégressif (**LazarusNanoLM**) équipé de `TitansFastMemory` + `OrthogonalLoRALinear` + `SDFT` + `EpisodicMemory` + `SelfEditor` + `StabilityCanary`.
   - **Expérience #001 (Ablation Apprentissage Continu Multi-Domaines) :** comparaison rigoureuse de 5 stratégies sur une séquence de 4 domaines distincts (`Naive FT`, `LoRA seul`, `Replay seul`, `O-LoRA`, et **`Lazarus-CL` complet**) en mesurant **Plasticité**, **Backward Transfer (oubli)**, **Exactitude moyenne finale** et **empreinte mémoire**.
   - **Expérience #002 (Boucle d'Auto-Apprentissage Autonome Éveil/Sommeil) :** démonstration complète du flux *Expérience inconnue → Surprise élevée → Capture épisodique → Auto-édition SEAL → Sommeil NREM/REM → Vérification Canary → Rappel sans contexte*.
2. **Backend Apple MLX (`mlx` + `mlx-lm`) — Prêt à tourner sur le MacBook Pro M5 Pro 24 Go :**
   - Implémentation native MLX (`src/lazarus_cl/mlx_backend.py` & `src/lazarus_cl/mac_runner.py`) supportant Qwen3-8B-4bit / Qwen2.5-7B-Instruct-4bit / Qwen2.5-3B-Instruct-4bit, avec O-LoRA natif en MLX, SDFT EMA Teacher sur base 4-bit partagée, CLI interactive (`wake` / `teach` / `sleep` / `status`), et garde-fou RAM ≤ 16 Go.
