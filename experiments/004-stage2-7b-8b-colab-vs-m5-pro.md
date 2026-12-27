# Expérience #004 — Passage à l'Échelle 7B–8B : Duel Google Colab (T4) vs MacBook Pro M5 Pro (Apple MLX) & Rétention Multi-Cycles

- **Date :** 2026-12-27
- **Étape liée :** Étape 2 (*Passage à l'échelle 7B–8B : Colab GPU + Mac M5 Pro MLX*)
- **Statut :** `Succès (avec découvertes instructives)`

---

## 1. Hypothèse
1. Un SLM **7B–8B quantifié 4-bit** en natif **Apple MLX** sur MacBook Pro M5 Pro (24 Go RAM unifiée, plafond strict 16 Go) doit exécuter à la fois l'**Éveil** (inférence + auto-édition SEAL + boucle autonome Python) et le **Sommeil** (O-LoRA + SDFT EMA sur base 4-bit partagée + Replay + Stability Canary) **largement sous 16 Go de RAM** et plus vite qu'une Tesla T4 sur Google Colab.
2. Sur **2 cycles Éveil/Sommeil consécutifs** (Cycle 1 : faits déclaratifs → Sommeil 1 ; Cycle 2 : algorithmes Python → Sommeil 2), la surprise sur le Cycle 1 doit chuter fortement après Sommeil 1 et rester protégée après Sommeil 2 (ou déclencher un rollback Canary automatique en cas de dérive).

---

## 2. Protocole & Environnement
- **Machine locale :** MacBook Pro **Apple M5 Pro** (24 Go RAM unifiée, plafond `MLXMemoryGuard = 16,0 Go`), Python 3.12, `mlx 0.33.0`, `mlx-lm 0.32.2`.
- **Machine cloud :** Google Colab (fallback automatique **Tesla T4, 15 Go VRAM**), PyTorch + `bitsandbytes` NF4 4-bit + PEFT QLoRA (`r=16, alpha=32`).
- **Modèles évalués :**
  - `Qwen/Qwen2.5-7B-Instruct` (Colab T4 NF4)
  - `mlx-community/Qwen2.5-7B-Instruct-4bit` (M5 Pro MLX)
  - `mlx-community/Qwen3-8B-4bit` (M5 Pro MLX)
- **Commandes exécutées :**
  ```bash
  .venv/bin/python benchmarks/run_m5_pro_mlx_7b.py
  .venv/bin/python benchmarks/run_stage2_m5_pro_full.py
  ```
- **Données brutes :** [`benchmarks/results_exp004_m5_pro_mlx_7b.json`](../benchmarks/results_exp004_m5_pro_mlx_7b.json) et [`benchmarks/results_exp004_stage2_m5_pro.json`](../benchmarks/results_exp004_stage2_m5_pro.json).

---

## 3. Résultats

### 3.1 Frontière de Pareto (Vitesse & Mémoire) — Colab T4 vs Mac M5 Pro MLX

| Modèle & Backend | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | RAM Éveil (Go) | Pic RAM Sommeil (Go) | Sommeil 25–30 pas |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-7B NF4** (Colab Tesla T4) | — | — | — | ~5,5 VRAM | ~10–12 VRAM | ~120 s (30 pas) |
| **Qwen2.5-7B 4-bit** (M5 Pro MLX) | **97,2** | **338,58** | **58,92** | **3,99** | **6,16** | **2,76–9,88 s** (~12× plus rapide) |
| **Qwen3-8B 4-bit** (M5 Pro MLX) | 590,12 | 45,80 | **55,48** | **4,29** | **6,00** | **3,03–6,30 s** |

*(Note énergie : `sudo powermetrics --samplers gpu_power,cpu_power -i 1000` reste la commande de référence à lancer en parallèle dans un terminal administrateur pour relever les Watts / Joules par token.)*

### 3.2 Rétention Multi-Cycles Réelle sur 7B / 8B (M5 Pro MLX)

| Modèle | Surprise Cycle 1 (Avant → Après S1) | Résolution Python Cycle 2 | Sommeil 2 (Statut) | Surprise Cycle 1 Rétroactive (Après S2) | Canary (Init → S1 → S2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-7B 4-bit** | `5,214 → 3,895` (`-25,3 %`) | **3/4** (1er essai) | **Rollback Canary auto** | **`3,895 → 3,895`** (`0,0 %` d'oubli) | `1,95 → 1,38 → 2,00` (bloqué) |
| **Qwen3-8B 4-bit** | **`5,290 → 1,798`** (`-66,0 %`) | **1/4** *(troncature `<think>`)* | **Accepté** (`6,30 s`) | **`1,798 → 1,927`** (`96,3 %` du gain retenu) | `2,28 → 1,88 → 1,06` |

---

## 4. Analyse (Réussites, surprises et échecs instructifs)
- **Ce qui confirme l'hypothèse :**
  - Le plafond strict de **16 Go** est respecté avec **~10 Go de marge** (`6,00–6,16 Go` de pic RAM Metal en Sommeil sur 7B et 8B grâce à la base 4-bit gelée partagée entre l'élève et l'enseignant EMA).
  - Le MacBook Pro M5 Pro en Apple MLX surclasse nettement une Tesla T4 Colab : **~2,6× plus rapide** sur la boucle autonome Python (`48,35 s` vs `~126 s`) et **~12× plus rapide** sur le Sommeil (`9,88 s` vs `~120 s`), avec près de **59 tok/s** en décodage sur 7B.
  - **Preuve en conditions réelles du Stability Canary :** sur `Qwen2.5-7B`, le Sommeil 2 a fait dériver le Canary (`1,38 → 2,00`, delta `+0,62 > 0,25`) et a déclenché un **rollback automatique**, maintenant la surprise du Cycle 1 strictement intacte (`3,8952 → 3,8952`).
  - Sur `Qwen3-8B`, la consolidation multi-cycles est acceptée sur les deux cycles avec **96,3 % du gain de surprise du Cycle 1 conservé** après le Sommeil 2 et une amélioration nette du Canary (`2,28 → 1,06`).
- **Ce qui surprend / échoue de manière instructive :**
  1. **Troncature `<think>` de Qwen3-8B (`1/4` résolus vs `3/4` sur Qwen2.5-7B) :** Qwen3-8B active son mode raisonnement `<think>...</think>` par défaut ; avec un plafond `max_tokens=384`, il consomme son budget de tokens dans sa réflexion interne avant d'écrire la fin du bloc Python. En production, il faudra soit désactiver `enable_thinking` en Système 1, soit allouer `max_tokens >= 1024` en Système 2.
  2. **Échec persistant sur `eval_rpn` (`Qwen2.5-7B`) :** même en remontant l'assertion exacte qui échoue dans le feedback de [`python_sandbox.py`](../src/lazarus_cl/python_sandbox.py), `Qwen2.5-7B` reste bloqué sur la gestion des opérandes négatifs (`'-11'`) en notation polonaise inverse.

---

## 5. Conclusion & Prochaine étape
L'**Étape 2** est validée : la chaîne complète **7B/8B 4-bit** tourne confortablement en local sur M5 Pro (≤ 6,2 Go RAM, ~55–59 tok/s, Sommeil < 10 s, rétention multi-cycles & rollback Canary vérifiés). On passe à l'**Étape 3** ([Expérience #005](./005-stage3-fuzzy-learning-and-belief-revision.md)) : apprentissage dans le flou et révision de croyances.
