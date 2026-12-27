# Guide Pratique — Lancer Lazarus-CL sur MacBook Pro M5 Pro (24 Go RAM)

Ce guide permet de lancer immédiatement notre SLM auto-apprenant en continu (**Lazarus-CL**) en natif sur votre **MacBook Pro M5 Pro 24 Go** via **Apple MLX** (GPU Metal + Neural Accelerators), tout en respectant strictement le **plafond de 16 Go de RAM unifiée**.

---

## 1. Prérequis système (MacBook Pro M5 Pro)
- **macOS ≥ 26.2** (requis pour que MLX active les *GPU Neural Accelerators* du M5 → jusqu'à 4× plus rapide en prefill et en passes backward QLoRA).
- **Python 3.10+** (recommandé : Python 3.12 via `uv`, `pyenv` ou Homebrew).

## 2. Installation en 2 commandes

```bash
git clone https://github.com/besty-boy/project-lazarus.git
cd project-lazarus
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[mac,dev]"
```

*(Optionnel, si vous souhaitez aussi relancer les expériences d'ablation PyTorch CPU : `pip install -e ".[mac,torch,dev]"`.)*

---

## 3. Quel modèle choisir sur M5 Pro 24 Go ?

| Modèle (`--model`) | Poids 4-bit | RAM Éveil | RAM Sommeil | Vitesse M5 Pro | Recommandation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`mlx-community/Qwen2.5-7B-Instruct-4bit`** *(défaut)* | ~4,5 Go | ~5,7 Go | ~9,2 Go | ~45–50 tok/s | **Sweet spot validé** par SEAL & SDFT à 7B |
| **`mlx-community/Qwen3-8B-4bit`** | ~4,8 Go | ~6,0 Go | ~9,5 Go | ~45 tok/s | **Sweet spot 2025/2026** (raisonnement + ICL fort) |
| **`mlx-community/Qwen2.5-3B-Instruct-4bit`** | ~1,9 Go | ~2,8 Go | ~5,2 Go | ~100+ tok/s | Profil ultra-rapide / batterie / smartphone |

---

## 4. Lancer la session interactive Éveil / Sommeil

```bash
lazarus-cl --backend mlx --model mlx-community/Qwen2.5-7B-Instruct-4bit --max-ram-gb 16.0
```

### Commandes disponibles dans le terminal :
- **Discuter normalement (Éveil) :** tapez simplement votre question. Le modèle consulte sa mémoire épisodique pertinente, répond, et affiche son score de **surprise**.
- **Enseigner un nouveau fait / document (`/teach`) :**
  ```text
  /teach Le projet Lazarus tourne sur un MacBook Pro M5 Pro avec 307 Go/s de bande passante et un plafond strict de 16 Go.
  ```
  → Le modèle mesure la surprise, génère automatiquement ses **self-edits SEAL** (faits atomiques + Q/R), vérifie leur ancrage anti-hallucination, et les stocke dans l'hippocampe épisodique (`models/lazarus_cl_state/episodic_memory.json`).
- **Résoudre un problème Python en autonomie (`/solve`) :**
  ```text
  /solve rle_encode | Compresse une chaîne ex: aaabbc -> a3b2c1 | assert rle_encode('aaabbc')=='a3b2c1' ; assert rle_encode('')==''
  ```
  → Le 7B/8B écrit son hypothèse en Python, exécute les tests dans le bac à sable isolé (`PythonSandbox`), lit l'erreur et se corrige jusqu'à 4 fois, cristallise la fonction validée dans `python_skills.json` (**Système 0**) et l'ajoute à `episodic_memory.json` pour le prochain `/sleep` (**Système 1**).
- **Déclencher la consolidation hors-ligne (`/sleep`) :**
  ```text
  /sleep 40
  ```
  → Lance 40 pas de consolidation **NREM** (`O-LoRA` + `SDFT EMA Teacher sur base 4-bit partagée` + `Replay équilibré`), vérifie le **Stability Canary** (rollback automatique si dégradation), et affiche la RAM active & pic MLX.
- **Vérifier l'état mémoire et les épisodes (`/status`) :**
  ```text
  /status
  ```

---

## 5. Coupler avec vos unités Google Colab (Google AI Pro — GPU L4 / A100)

Pour les entraînements plus longs ou un « Grand Sommeil » profond sur un vrai **Qwen 7B / 8B**, ouvrez directement [`notebooks/colab_lazarus_autonomous_7b.ipynb`](../notebooks/colab_lazarus_autonomous_7b.ipynb) dans Google Colab (Runtime GPU A100 ou L4) :
1. Exécute la boucle autonome Python + auto-correction sur GPU.
2. Lance le **Grand Sommeil QLoRA + SDFT EMA + Replay + Stability Canary**.
3. Exporte `lazarus_m5_export.zip` (`episodic_memory.json`, `python_skills.json`, et l'adaptateur LoRA) directement réutilisable sur votre MacBook Pro M5 Pro !

---

## 6. Mesurer la consommation énergétique sur M5 Pro (optionnel)

Pour compléter l'axe énergétique de Project Lazarus (**Watts** & **Joules / token**), ouvrez un second terminal pendant `/sleep` ou la génération :

```bash
sudo powermetrics --samplers gpu_power,cpu_power -i 1000 -n 30
```

Cela vous permettra de comparer directement le coût énergétique (en Joules) d'un cycle de sommeil local sur M5 Pro face à l'inférence en éveil !
