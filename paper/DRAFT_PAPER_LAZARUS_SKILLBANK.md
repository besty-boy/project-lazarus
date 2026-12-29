# LoRASkillBank: Modular Procedural Memory with Orthonormal LoRA-FA, Zero-Delta Anchor, and Pure-Recall Lock for On-Device Continual Learning (≤ 16 GB RAM)

> **Statut du manuscrit :** Brouillon de travail structuré (`Project Lazarus`, déc. 2026) — prêt à recevoir les résultats externes `Exp #012` sur MacBook Pro M5 Pro. Toutes les citations correspondent aux entrées vérifiées de [`paper/references.bib`](./references.bib). Aucun chiffre non mesuré n'est anticipé.

---

## Abstract

Deploying continually adapting Large Language Models (LLMs) on consumer devices (`≤ 16 GB` unified memory) exposes a structural tension between plasticity, retention, and general-capability integrity. While cloud-scale serving relies on static shared weights across large user batches, on-device `batch = 1` inference naturally supports per-user weight adaptation—provided that adaptation does not induce catastrophic forgetting, cross-task interference, or inference-time drift. We introduce **`LoRASkillBank`**, a modular procedural memory architecture built on three tightly coupled mechanisms: (1) **Stiefel-orthonormal LoRA-FA**, freezing a shared orthonormal input basis $A$ ($A^\top A = I_r$) so that only task-specific output matrices $B_m$ (`1.0–3.25 MB` FP16 per skill on 7B–8B models) are trained, archived, and linearly composed without cross-term interference; (2) **Forward-Only Surprise-Indexed Routing with a Zero-Delta Anchor** ($\Delta W_0 = 0$) and optional 2-stage prototype pre-filtering, enabling task-ID-free 1-shot recall (`< 500 ms` on Apple Silicon) while strictly blocking negative transfer on out-of-distribution (OOD) tasks; and (3) **`Pure-Recall Lock`**, a post-recall update guard (`0` gradient steps below `0.25` nats) that prevents small-batch test-time training (TTT) from collapsing recalled 7B/8B skills into degenerate token loops. Evaluated natively on Apple Silicon M5 Pro (`Qwen2.5-7B-Instruct-4bit` and `Qwen3-8B-4bit`, peak RAM `4.56–4.86 GB`) and across 5-seed mechanistic ablations (`Exp #013`), `LoRASkillBank` achieves `100%` blind routing at `K = 4` (`97.5%` at `K = 16`, `100%` at `K = 32` with `4.37×` faster 2-stage pre-filtering), strictly beats individual skills on unseen compositional hybrids (`3/3` LLM runs; `+20.8 pts` exact match over single-best in 5-seed ablations), blocks up to `+13.05 nats` of negative transfer with `Canary Δ = 0.0000`, and eliminates a `-9.1 pt` to `-9.9 pt` post-recall collapse. We pre-register an external multi-order evaluation (`Exp #012`) on the Standard LLM Continual Learning Benchmark (`DBpedia-14`, `Yelp`, `Yahoo Answers`, `AG News`) plus an unseen `BoolQ` OOD Canary.

---

## 1. Introduction

Modern Small Language Models (`7B–8B` quantized 4-bit) run comfortably on consumer laptops (`~4.5 GB` RAM at `55–59 tok/s` on Apple Silicon), yet remain frozen after deployment. Sequential fine-tuning degrades both previously acquired tasks (*catastrophic forgetting*) and foundational capabilities (*General Ability Delta*, `\cite{wang2023trace}`), while cloud-centric serving makes per-user mutable weights economically impractical because high-throughput GPUs rely on batching identical frozen weights across hundreds of users (`\cite{rwttt2026}`).

On-device inference flips this constraint into an architectural advantage: in a local `batch = 1` regime with high-bandwidth unified memory (`307 GB/s` on Apple M5 Pro), mutating and hot-swapping compact `1–3 MB` weight cartridges incurs negligible overhead and preserves complete data privacy.

**Central Falsifiable Thesis (`THESIS.md`):**
*A modular procedural memory of `1–3 MB` FP16 per skill (`LoRASkillBank` with orthonormal LoRA-FA, surprise-indexed routing, Zero-Delta Anchor, and `Pure-Recall Lock`) enables a local `7B–8B` 4-bit SLM (`≤ 16 GB` RAM) to accumulate, blindly recall without task IDs, and linearly compose skills without catastrophic forgetting or general-model drift—where sequential LoRA fails.*

**Contributions:**
1. **Identifiable Linear Skill Cartridges (Stiefel LoRA-FA):** By freezing an orthonormal shared input basis $A$ ($A^\top A = I_r$, `\cite{zhang2023lorafa,singh2026soar}`), `LoRASkillBank` eliminates LoRA non-identifiability and cross-term interference (`CrossTerm = 0.0000` vs `5.69` for unfrozen LoRA) while halving FP16 storage (`1.0–3.25 MB`/skill on 7B–8B).
2. **Task-ID-Free Surprise Routing + Zero-Delta Anchor + 2-Stage Pre-Filtering:** Evaluates $\Delta W_0 = 0$ alongside archived skills via forward-only conditional cross-entropy on `2–4` probe examples (`< 500 ms` on M5 Pro), scaling to `K = 32` skills at `100%` blind routing and `4.37×` speedup with prototype pre-filtering.
3. **Empirical Discovery of `Pure-Recall Lock`:** We document severe 2-shot post-recall collapse on both 65K prototypes and real 7B/8B LLMs (token-loop degeneration `"VORTEXTEXT..."` / `"/ / / /"`), converging independently with *Elastic TTT* (`\cite{zhang2026elasticttt}`), and show that a zero-step lock below `0.25` nats is Pareto-optimal.
4. **Native Apple Silicon MLX Implementation & Pre-Registered External Benchmark:** Open-source implementation (`lazarus-cl`) with hardware memory guard (`≤ 16 GB`), real 7B/8B M5 Pro telemetry (`Exp #011`), 5-seed ablations (`Exp #013`), and a pre-registered external Standard CL benchmark (`Exp #012`).

---

## 2. Related Work

- **Orthogonal Subspace PEFT & the Orthogonality Dilemma:** `O-LoRA` (`\cite{wang2023olora}`) isolates sequential tasks in orthogonal LoRA subspaces on the Standard CL Benchmark (`DBpedia`, `Amazon`/`Yelp`, `Yahoo`, `AG News`). Subsequent analyses reveal that strict orthogonality impedes cross-task transfer (*Orthogonality Dilemma*, `CoDe-LoRA`, `\cite{liu2026codelora}`) and that noisy LoRA updates drive forgetting (`SLoRA`, `\cite{yang2026slora}`). `LoRASkillBank` avoids rigid orthogonality by storing separate `B_m` cartridges in a shared basis and composing them linearly only when warranted.
- **Single-Adapter Merging & LoRA Identifiability:** `SLAO` (`\cite{qiao2026slao}`) merges sequential tasks into a single adapter, while `SOAR` (`\cite{singh2026soar}`) proves that $\Delta W = BA = (BR)(R^{-1}A)$ is non-identifiable across tasks and constrains $A$ to the Stiefel manifold with Procrustes alignment on $B$. We adopt Stiefel-orthonormal $A$ from initialization (zero Procrustes overhead), but retain separate `1–3 MB` cartridges to prevent destructive compression of contradictory tasks and preserve an exact Zero-Delta Anchor ($\Delta W = 0$) out-of-domain.
- **Modular LoRA Libraries & Zero-Shot Routing:** `LoRAHub` (`\cite{huang2023lorahub}`), `PHATGOOSE` (`\cite{muqeeth2024phatgoose}`), and `Arrow` (`\cite{ostapenko2024arrow}`) compose or route across adapter libraries without task IDs, while `RePro` (`\cite{repro2026benchmark}`) demonstrates that lightweight prototype routing matches heavy routers at `10^8×` fewer FLOPs. Crucially, prior routers always activate an adapter mixture even on unseen OOD inputs; `LoRASkillBank` explicitly benchmarks the Zero-Delta Anchor and abstains (`adopted = False`) unless a strict gain margin `min_zero_anchor_gain` is met, protecting `General Ability Delta` (`\cite{wang2023trace}`).
- **Inference-Time Drift & On-Device Adaptation:** `Elastic TTT` (`\cite{zhang2026elasticttt}`) documents *catastrophic forgetting at inference time* under continuously plastic fast weights. Our `Pure-Recall Lock` provides a lightweight discrete counterpart specifically calibrated for few-shot recall on quantized 7B–8B SLMs.

---

## 3. Method: `LoRASkillBank`

### 3.1 Stiefel-Orthonormal LoRA-FA Cartridges
For each adapted linear projection $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ (attention `q_proj, v_proj, o_proj` and MLP `down_proj` in the top $L$ layers), we freeze a deterministic QR-orthonormal input basis $A \in \mathbb{R}^{d_{\text{in}} \times r}$ satisfying $A^\top A = I_r$ ($\kappa(A) = 1.00$) and train only $B \in \mathbb{R}^{r \times d_{\text{out}}}$ initialized at $B = 0$:
$$W = W_0 + \frac{\alpha}{r} \, (A B)^\top$$
This guarantees: (i) exact zero delta at $B = 0$ with non-zero initial gradient $\nabla_B \mathcal{L} \neq 0$ (no saddle point), (ii) **exact linear superposition** $A \sum_m \pi_m B_m = \sum_m \pi_m (A B_m)$ with zero cross-terms, and (iii) compact FP16 archival of $B_m$ only (`1.00 MB` for `qv`, `2.75–3.25 MB` for `qvod` on 7B–8B).

### 3.2 Forward-Only Surprise Routing, 2-Stage Pre-Filtering & Zero-Delta Anchor
Given a small unlabeled-ID probe batch $\mathcal{P} = \{(x_i, y_i)\}_{i=1}^{n_p}$ ($n_p \in \{2, 4\}$), we evaluate conditional completion cross-entropy $\mathcal{L}(\Delta W; \mathcal{P})$ forward-only (zero backward pass) on the **Zero-Delta Anchor** $\mathcal{L}_0 = \mathcal{L}(0; \mathcal{P})$ and on candidate skills $m \in \mathcal{C}$ (where $\mathcal{C} = \{1,\dots,K\}$ for small $K$, or the top-$M$ cosine-nearest input prototypes when $K > M$). We compute a Boltzmann compositional candidate ($\beta = 1.8$, empirically selected in `Exp #013B`) and enforce the **Zero-Delta Anchor Guard**:
$$\text{Adopt iff } \min\bigl(\min_{m \in \mathcal{C}} \mathcal{L}_m,\; \mathcal{L}_{\text{blend}}\bigr) < \mathcal{L}_0 - \tau_{\text{zero}} \quad (\tau_{\text{zero}} = 0.35).$$
Otherwise, the model resets to $B = 0$ (`clean_slate_zero_anchor`), strictly eliminating negative transfer.

### 3.3 `Pure-Recall Lock` (Post-Recall Update Schedule)
When a skill is recalled on a tiny probe batch ($n_p \le 4$), aggressive online gradient steps overwrite its general representation. `post_recall_schedule` enforces a 3-regime lock:
- **Mastered 1-shot recall ($\mathcal{L}_{\text{sel}} < 0.25$):** `0` gradient steps (`Pure-Recall Lock`).
- **Moderate 1-shot recall ($0.25 \le \mathcal{L}_{\text{sel}} < 0.70$):** `1` ultra-gentle step at `0.15×` LR.
- **Boltzmann hybrid blend:** `base_steps` at `0.50×` LR; **clean-slate shift:** `2 × base_steps` at `1.50×` LR.

---

## 4. Experimental Evaluation

### 4.1 Real 7B/8B Apple Silicon M5 Pro Validation (`Exp #011`, `v1` vs `v2`)
Hardware: MacBook Pro M5 Pro (`24 GB` unified RAM, strict `≤ 16 GB` ceiling via `MLXMemoryGuard`), 5 hidden symbolic protocols sharing an identical neutral prompt schema.

| Metric | `v1` `Qwen2.5-7B` (`qv`, 27×1) | `v2` `Qwen2.5-7B` (`qvod`, 18 ep FB) | `v2` `Qwen3-8B` (`qvod`, 18 ep FB) |
| :--- | :---: | :---: | :---: |
| Peak Metal RAM (`≤ 16 GB`) | `4.56 GB` | `4.63 GB` | `4.86 GB` |
| FP16 Cartridge Size (×3) | `1.00 MB` (`3.00 MB`) | `2.75 MB` (`8.25 MB`) | `3.25 MB` (`9.75 MB`) |
| Phase 1 `alpha` (NLL / Exact / Slot) | `0.336` / `16.7%` / `33.3%` | **`0.158` / `66.7%` / `83.3%`** | `0.384` / `16.7%` / `41.7%` |
| 4.1 Recall Step 0 vs Flush-12 (NLL) | **`0.336`** vs `3.628` (`441 ms`) | **`0.158`** vs `4.262` (`484 ms`) | **`0.384`** vs `4.847` (`494 ms`) |
| 4.1 Unprotected 8s@1.5x (NLL / Exact) | `1.354` / `0.0%` | `3.314` / `0.0%` (loop) | `5.692` / `0.0%` (loop) |
| 4.2 Hybrid A+B: Alpha / Beta / **Blend S0** | `2.546` / `2.457` / **`2.252`** | `4.538` / `5.274` / **`4.016`** | `2.583` / `5.133` / **`2.557`** |
| 4.3 Alien Forced vs **Zero-Anchor** (NLL) | `6.897` vs **`5.935`** | `18.982` vs **`5.935`** | `7.671` vs **`5.548`** |
| 4.4 Canary Zero-Anchor / Active Skill ($\Delta$) | **`+0.000`** / `+0.183` | **`+0.000`** / `+4.649` | **`+0.000`** / `+5.037` |

### 4.2 Controlled 5-Seed Mechanistic Ablations (`Exp #013A–D`, Mean ± Std)
Full reproducible JSON in [`benchmarks/results_exp013_lora_skill_bank_ablations.json`](../benchmarks/results_exp013_lora_skill_bank_ablations.json):
- **`H4` Stiefel vs Kaiming vs Unfrozen LoRA (`Exp #013A`):** `lora_fa_stiefel` outperforms `lora_fa_kaiming` on every metric (`49.8% ± 5.0%` vs `47.1% ± 3.2%` Hybrid Exact, `0.746` vs `0.809` Loss, $\kappa(A) = 1.00$ vs `3.19`), eliminates cross-term distortion (`0.0000` vs `5.6892` for unfrozen LoRA), and matches unfrozen LoRA's hybrid merge (`50.6%`) at **half the memory**.
- **Boltzmann Temperature (`Exp #013B`):** `boltzmann_b1.8` achieves **`42.3% ± 2.1%`** Hybrid Exact (`+20.8 pts` over single-best `21.5%`, `+3.9 pts` over `β = 4.5` `38.4%`), outperforming `gain_normalized` (`40.6%`) and `top2_simplex` (`33.9% ± 10.4%`).
- **Blind Routing Scaling & Pre-Filtering (`Exp #013C`):** With `n_probe = 4`, blind routing achieves **`100.0%`** (`K=4`), **`97.5%`** (`K=8, 16`), and **`95.0%`** (`K=32`). Adding 2-stage prototype pre-filtering (`top_m = 4`) reaches **`100.0%` at `K = 32`** with a **`4.37×` speedup**. Probe ablation at `K = 16` confirms `n_probe = 4` (`97.5%`) as the knee of the curve (`n=1: 45.0%`, `n=2: 85.0%`, `n=8: 100.0%`).
- **`Pure-Recall Lock` Phase Diagram (`Exp #013D`):** On mastered skills, `0` steps (`61.6%`, loss `0.5548`) is strictly optimal while unprotected `8s@1.5x` drops **`-9.1 pts`** (`52.5%`, loss `0.7508`); on partial skills, unprotected TTT drops **`-9.9 pts`** (`32.1% → 22.2%`).

### 4.3 External Few-Shot Standard CL Benchmark (`Exp #012` — Pre-Registered, Pending M5 Pro Run)
Protocol: `DBpedia-14`, `Yelp Polarity`, `Yahoo Answers`, `AG News` (`N_train = 48`, `N_probe = 4`, `N_test = 100`/task = `400` test queries) + unseen `google/boolq` OOD Canary (`N = 80`), across 3 standard task orders (`--order 1|2|3`) on `Qwen2.5-7B-Instruct-4bit` (`--basis stiefel` & `--basis kaiming` ablation).

| Method | Order 1 AA (%) | Order 1 BWT | Blind Routing (%) | Unseen `BoolQ` Canary Acc / NLL | Peak RAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Zero-Shot Base` | `[PENDING]` | — | — | `[PENDING]` | `[PENDING]` |
| `SeqLoRA` | `[PENDING]` | `[PENDING]` | — | `[PENDING]` | `[PENDING]` |
| **`LoRASkillBank` (Stiefel)** | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

---

## 5. Limitations & Open Challenges

1. **Extreme-Value Drift of Fixed Zero-Anchor Margin at Large `K`:** `Exp #013C` shows that at `K = 16` without pre-filtering, fixed `τ_zero = 0.35` achieves `97.5%` recall but only `45.0%` alien rejection (`70.0%` at `τ_zero = 0.50`) because `min_m L_m` decreases with $\ln K$. Combining 2-stage prototype pre-filtering (`top_m = 4`) with a $\ln K$-aware threshold is required at `K > 16`.
2. **Active-Adapter Canary Shift (`qvod`):** While `Zero-Delta Anchor` guarantees `Canary Δ = 0.0000` out-of-domain, mounting a `qvod` adapter elevates general Canary NLL (`+4.65 / +5.04` in `Exp #011 v2`), making accurate blind routing essential.
3. **Few-Shot Regime Scope:** Our M5 Pro protocol targets fast on-device few-shot adaptation (`N_train = 48`), which differs from offline `1,000`-example Standard CL fine-tuning; we report this distinction explicitly.

---

## 6. Reproducibility

All code, unit tests (`24/24` `pytest` passing under CI), and raw JSON artifacts are open-source in `besty-boy/project-lazarus` (MIT License):
- `OMP_NUM_THREADS=1 python3 benchmarks/run_exp013_lora_skill_bank_deep_ablations.py` (CPU, `~32 s`)
- `python3 benchmarks/run_exp011_m5_pro_lora_skill_bank.py` (Apple Silicon MLX, `~90 s`)
- `python3 benchmarks/run_exp012_external_standard_cl_mlx.py --order 1` (Apple Silicon MLX, external HF datasets)
