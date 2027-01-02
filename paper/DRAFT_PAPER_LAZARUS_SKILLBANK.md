# LoRASkillBank: Modular Procedural Memory with Orthonormal LoRA-FA, Zero-Delta Anchor, and Pure-Recall Lock for On-Device Continual Learning (≤ 16 GB RAM)

> **Statut du manuscrit :** Version de travail complétée (`Project Lazarus`, 2 janv. 2027) — intègre désormais les résultats mesurés sur MacBook Pro M5 Pro (`Exp #011`, `Exp #012 v2/v3` 3 ordres + Kaiming, `Exp #013`, `Exp #014A–D` et `Exp #015`), y compris les falsifications partielles (`H4` sur 7B, `Q21` SPRM) et les limites d'échantillon à consolider avant soumission. Toutes les citations correspondent aux entrées vérifiées de [`paper/references.bib`](./references.bib).

---

## Abstract

Deploying continually adapting Large Language Models (LLMs) on consumer devices (`≤ 16 GB` unified memory) exposes a structural tension between plasticity, retention, and general-capability integrity. While cloud-scale serving relies on static shared weights across large user batches, on-device `batch = 1` inference naturally supports per-user weight adaptation—provided that adaptation does not induce catastrophic forgetting, cross-task interference, or inference-time drift. We introduce **`LoRASkillBank`**, a modular procedural memory architecture built on three tightly coupled mechanisms: (1) **Shared-Basis LoRA-FA Cartridges** (freezing an orthonormal input basis $A$, $A^\top A = I_r$, so only `1.0–3.25 MB` FP16 task matrices $B_m$ are trained and archived); (2) **Factorized Bayesian Dual-Gate Routing** ($P(m \mid \mathcal{P}) \propto P(x \mid m)\,P(y \mid x, m)$), unifying frozen base-model von Mises–Fisher (vMF) domain manifolds with Leave-One-Out (LOO) calibration, forward-only completion surprise, Extreme-Value Theory (EVT) $\sqrt{\ln K}$ margin scaling, and a strict **Zero-Delta Anchor** ($\Delta W_0 = 0$); and (3) **`Pure-Recall Lock`**, a post-recall update guard (`0` gradient steps below `0.25` nats) that prevents small-batch test-time training (TTT) from collapsing recalled 7B/8B skills into degenerate token loops. Evaluated natively on Apple Silicon M5 Pro (`Qwen2.5-7B-Instruct-4bit` and `Qwen3-8B-4bit`, peak RAM `4.56–5.56 GB`) across controlled ablations (`Exp #011`, `#013`, `#014A–D`), the 3-order external Few-Shot Standard CL Benchmark (`Exp #012`, `DBpedia-14`, `Yelp`, `Yahoo Answers`, `AG News` + `BoolQ`), and a unified Conflicting-Schema CL benchmark (`Exp #015`), `LoRASkillBank` lifts blind routing on external tasks from `33.3%` (completion-NLL only) to **`91.7%` (`11/12`; `100%` Orders 1–2, `75%` Order 3)**, rejects `100%` of unseen OOD Canaries (`BoolQ`, `Math`, `Python`, `General QA` in `150–401 ms`, `Δ = 0.0000`), scales to `K = 64` skills at `100%` recall / `98.8%` alien rejection (`23.1×` speedup), and eliminates catastrophic forgetting on conflicting schemas (`BWT = 0.0` vs `-44.4 / -55.6 pts` for `SeqLoRA`, while preventing a `7.4×` Math and `4.1×` Python OOD NLL degradation). We also report two instructive partial falsifications at 7B scale: Stiefel and Kaiming bases perform equivalently when $r \ll d$ (`84.25%` vs `84.50%`, explained via Marchenko–Pastur concentration), and global `50/50` weight linearity lowers hybrid NLL (`3.58 → 1.03`) without enabling zero-shot greedy semantic composition (`0%` slot match on overlapping-output protocols).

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

### 4.3 External Few-Shot Standard CL Benchmark (`Exp #012 v3` — 3 Orders + `Kaiming` Ablation on M5 Pro)
Protocol: `DBpedia-14`, `Yelp Polarity`, `Yahoo Answers`, `AG News` (`N_train = 48`, `N_probe = 4`, `N_test = 100`/task = `400` test queries/order, `1,200` total across 3 orders) + unseen `google/boolq` OOD Canary (`N = 80`) on `Qwen2.5-7B-Instruct-4bit` (`qvod`, `r=16`, `lr=3e-4`, `8` epochs; initial `v2` diagnostic at `lr=1.5e-3` revealed AdamW Step-1 cold-start overshoot on low-NLL `yelp_polarity` and pure-NLL routing collapse to `25%`).

| Method (`Qwen2.5-7B-4bit`, 3-Order Mean) | Order 1 AA / BWT | Order 2 AA / BWT | Order 3 AA / BWT | **3-Order Mean AA / BWT** | Blind Routing (vs NLL-Only) | Unseen `BoolQ` Acc / NLL | Peak RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Zero-Shot Base` | `76.0%` / — | `77.8%` / — | `80.5%` / — | `78.1%` / — | — | `79.2%` / `1.580` | `4.01 GB` |
| `SeqLoRA` (`lr=3e-4`) | `84.8%` / `+0.0` | `83.0%` / `-2.7` | `85.0%` / `+3.3` | `84.3%` / `+0.2` | — | `80.4%` / `0.889` | `5.51 GB` |
| **`LoRASkillBank` (Stiefel, Bay. Dual-Gate)** | **`84.2%` / `+0.0`** | **`84.8%` / `+0.0`** | `82.8%` / `-2.3` | **`83.9%` / `-0.8`** | **`91.7% (11/12)`** *(vs `33.3%`)* | **`79.2%` / `1.580` (`Δ=0`)** | **`5.51 GB`** |
| `LoRASkillBank` (`Kaiming`, Order 1 `H4`) | `84.5%` / `+0.0` | — | — | — | `100.0% (4/4)` *(vs `75.0%`)* | `80.0%` / `1.390` (`Δ=0`) | `5.47 GB` |

**Key Findings from `Exp #012`, `Exp #014A–D` & `Exp #015`:**
1. **Factorized Bayesian Routing vs Completion-NLL Only:** Pure completion-NLL routing failed on `Exp #012` (`33.3%` across Orders 1–3; `0%` on Order 3 when probes had near-zero base loss) and was fooled by **Format-vs-Semantics Confounding** on Order 2 `BoolQ` (`nll_only_adopted=True`). Adding LOO-calibrated frozen base-model vMF prototypes lifted routing to **`91.7%` (`11/12`; `12/12` top-1 ID)** and rejected **`100%` of OOD Canaries** (`BoolQ`, `Math`, `Python`, `General QA` in `150–401 ms`, `z = -11.3σ` to `-40.2σ`, `Δ = 0.0000`). On an **instruction-stripped raw-text control** (`Exp #014C`, 100 batches), routing stayed at `86.25%` with `100%` (`20/20`) `BoolQ` rejection.
2. **Emergent Orthogonality vs Conflicting-Schema Catastrophic Forgetting (`Exp #015`):** On disjoint NLP tasks (`Exp #012`), 7B Stiefel LoRA-FA cartridges are naturally near-orthogonal (`mean |cos| = 0.0457`), explaining why gentle `SeqLoRA` suffers minimal forgetting (`+0.2 pts`). When schemas conflict (`Exp #015`: `protocol_alpha → beta → gamma → yelp_json`), **`SeqLoRA` collapses catastrophically** (`Exact AA = 31.9%`, **`BWT = -44.4 pts`**; `Slot AA = 38.1%`, **`BWT = -55.6 pts`**) and degrades all 4 OOD Canaries (`Math NLL 0.345 → 2.537` [`7.4×`], `Python 0.314 → 1.303` [`4.1×`]). The unified **`LoRASkillBank`** achieves **`47.9%` Exact / `64.6%` Slot AA**, **`BWT = 0.0`**, **`100%` (`4/4`) blind routing**, and **`Δ = 0.0000`** across all 4 OOD domains (`5.44 GB` peak RAM).
3. **EVT $\sqrt{\ln K}$ Scaling Solved up to `K = 64` (`Exp #014A`, 5 seeds):** Fixed Zero-Anchor alien rejection decays monotonically with $\sqrt{\ln K}$ (`78.8% → 36.2%` in Regime II; `88.8% → 6.2%` in Regime I at `K = 64`). Combining EVT scaling (`evt_scale=0.25`), variance-gated adaptive pre-filtering (`spread ≥ 0.08`), and the vMF OOD gate yields **`100.0%` recall / `98.8%` alien rejection (`2.9` fwd calls, `23.1×` faster)** in Regime II and lifts Regime I alien rejection at `K = 64` from **`6.2% → 82.5%`**.

---

## 5. Limitations, Honest Falsifications & Open Challenges

1. **Partial Falsification of `H4` at 7B Scale (`Exp #012 Kaiming` & `Exp #014B`):** (i) When $r = 16 \ll d \in [3584, 18944]$, random Kaiming columns are already near-orthonormal by Marchenko–Pastur concentration ($\kappa \approx 1.06\text{–}1.14$), yielding statistically equivalent 7B accuracy (`Stiefel 84.25%` vs `Kaiming 84.50%`, `|cos| = 0.0457` vs `0.0423`); (ii) on overlapping-output 7B protocols (`Exp #014B`, `hybrid_ab`), linear `50/50` weight averaging sharply lowers NLL (`3.58 → 1.03`, aiding TTT warm-start) **but collapses greedy slot accuracy to `0.0%` (`"ON / SHUNT"`)**. Zero-shot semantic composition of overlapping-output LLM skills requires **per-token or per-layer routing**, not a single global weight scalar.
2. **Conservative Low-NLL Fallback & Instruction-Stripped Ceiling:** In `Exp #012 Order 3`, `ag_news` was identified top-1 (`z = +2.36σ`) but fell back to Zero-Anchor (`77%` vs `87%`) due to a strict `+0.05` tolerance on `zero_loss = 0.005`; raw-text routing without instructions scored `86.25%` (just below `90%`).
3. **Sample Size & Cross-Model Replication Needed Before Submission:** Symbolic protocols in `Exp #014B/#015` used `n_eval = 6` on a single seed (`42`), and `Exp #012 v3` has not yet been replicated on `Qwen3-8B-4bit` or larger multi-seed splits (`N_eval ≥ 50` on conflicting tasks).
4. **Negative Exploratory Result on `SPRM` (`Exp #014D`, `Q21`):** State-perturbation denoising recursion (`σ ∈ [0.08, 0.28]`, 3 seeds) did not lift Lazarus v4 past its `~44–45%` 2-Hop OOD modular pointer-chasing ceiling (`44.85%` vs `44.10%`), supporting hybrid neuro-symbolic System-0 primitives for discrete multi-hop logic.

---

## 6. Reproducibility

All code, unit tests (`27/27` `pytest` passing under CI), console logs (`benchmarks/logs/2027-01-02/`), and raw JSON artifacts are open-source in `besty-boy/project-lazarus` (MIT License):
- `OMP_NUM_THREADS=1 python3 benchmarks/run_exp013_lora_skill_bank_deep_ablations.py` (CPU, `~32 s`)
- `OMP_NUM_THREADS=1 python3 benchmarks/run_exp014a_evt_scaling_5seed.py` (CPU, `~11 s`, `K=4..64` EVT)
- `python3 benchmarks/run_exp012_external_standard_cl_mlx.py --order 1|2|3` (Apple Silicon MLX, external HF datasets)
- `python3 benchmarks/run_exp014bc_mlx_frontiers.py` & `python3 benchmarks/run_exp015_conflicting_cl_m5_pro.py` (Apple Silicon MLX)
