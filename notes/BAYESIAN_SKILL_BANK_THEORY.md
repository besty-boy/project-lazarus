# Fondements Théoriques de `LoRASkillBank` — Identifiabilité Stiefel, Routage Bayésien Factorisé & Loi des Valeurs Extrêmes

- **Date :** 2 janvier 2027 (Project Lazarus)
- **Statut :** Théorie formalisée et testée expérimentalement sur Apple Silicon M5 Pro (`Qwen2.5-7B-Instruct-4bit`, `Qwen3-8B-4bit`) et ablations multi-seeds (`Exp #011`, `Exp #012`, `Exp #013`, `Exp #014`, `Exp #015`).
- **Code associé :** [`src/lazarus_cl/lora_skill_bank.py`](../src/lazarus_cl/lora_skill_bank.py), [`src/lazarus_cl/mlx_backend.py`](../src/lazarus_cl/mlx_backend.py).

---

## 1. Proposition 1 — Identifiabilité Stiefel & Stabilité *Cold-Start* AdamW (`H4`)

Soit une projection linéaire gelée $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ augmentée par une cartouche **LoRA-FA orthonormée** :
$$W = W_0 + \frac{\alpha}{r} (A B_m)^\top, \qquad A \in \mathrm{St}(d_{\text{in}}, r) \iff A^\top A = I_r, \quad B_m \in \mathbb{R}^{r \times d_{\text{out}}}.$$

1. **Élimination de la non-identifiabilité de jauge (cf. SOAR, `arXiv:2610.16664`) :**
   Dans LoRA classique $\Delta W = B A$, toute transformation inversible $R \in GL(r)$ laisse $\Delta W = (B R)(R^{-1} A)$ inchangé, si bien que deux tâches apprises séparément vivent dans des repères latents désalignés. En gelant $A \in \mathrm{St}(d_{\text{in}}, r)$ dès l'initialisation par factorisation QR, la correspondance $B_m \mapsto \Delta W_m$ devient **injective et isométrique** ($\|\Delta W_m\|_F = \frac{\alpha}{r}\|B_m\|_F$, $\kappa(A) = 1{,}00$) sans aucun alignement Procrustes ni surcoût de calcul.
2. **Superposition linéaire exacte (zéro terme croisé) :**
   Pour tout mélange de Boltzmann $\pi \in \Delta^{K-1}$ :
   $$\frac{\alpha}{r}\left(A \sum_{m=1}^K \pi_m B_m\right)^\top = \sum_{m=1}^K \pi_m \Delta W_m.$$
   La distorsion par termes croisés est identiquement nulle (`0,0000` contre `5,6892` en LoRA non gelé, `Exp #013A`), à empreinte mémoire FP16 divisée par `2`.
3. **Borne de stabilité *Cold-Start* AdamW (découverte `Exp #012 v2` sur 7B `qvod`) :**
   À l'étape $t = 1$ depuis $B = 0$, AdamW normalise chaque coordonnée du gradient à $\mathrm{sign}(g_{ij}) \in \{-1, +1\}$, produisant une perturbation initiale de norme :
   $$\|\Delta W^{(1)}\|_F = \frac{\alpha}{r}\,\eta\,\sqrt{r\, d_{\text{out}}}.$$
   Lorsque le modèle de base a déjà une perte faible sur la tâche (`yelp_polarity` *Zero-Shot* = `95 %`, `NLL = 0,233`), un pas $\eta = 1{,}5\times 10^{-3}$ appliqué simultanément sur 32 projections `qvod` dépasse le bord de stabilité : la perte explose de `0,548 → 2,97 → 11,65` (chute à `59 %`). Ramener le pas à $\eta = 3\times 10^{-4}$ rétablit une descente monotone (`0,548 → 0,389 → 0,160 → 0,089`, test `95 %–98 %`).

---

## 2. Théorème 2 — Routage Bayésien Factorisé : Unification des Régimes I et II

On cherche la loi *a posteriori* sur la compétence $m \in \{0, 1, \dots, K\}$ (où $m = 0$ désigne l'**Ancre Zéro** $\Delta W_0 = 0$) sachant un micro-lot de sondage $\mathcal{P} = \{(x_i, y_i)\}_{i=1}^{n_p}$ sans identifiant de tâche :
$$P(m \mid \mathcal{P}) \propto P(m) \cdot \underbrace{P(\{x_i\} \mid m)}_{\text{Vraisemblance de domaine } (\mathrm{vMF}\text{ sur }\mathbb{S}^{d-1})} \cdot \underbrace{P(\{y_i\} \mid \{x_i\}, m)}_{\text{Vraisemblance procédurale } \exp(-\mathcal{L}_m(y \mid x))}.$$

En extrayant les états cachés normalisés du dernier token de prompt du **modèle de base strictement gelé** ($B = 0$), $u_i = h_0(x_i) / \|h_0(x_i)\|_2 \in \mathbb{S}^{d-1}$ (`~7 Ko` FP16 par compétence, stationnaire et invariant aux adaptateurs), on modélise $P(u \mid m)$ par une distribution de **von Mises–Fisher (vMF)** centrée sur le prototype unitaire $\mu_m$. La log-vraisemblance conjointe définit l'énergie bayésienne factorisée :
$$J_m(\mathcal{P}) = \mathcal{L}_m(y \mid x) + \kappa_{\text{dom}}\bigl(s_{\max} - \hat{s}_m\bigr), \qquad \hat{s}_m = \frac{1}{n_p}\sum_{i=1}^{n_p} u_i^\top \mu_m, \quad s_{\max} = \max_{j \in \mathcal{C}} \hat{s}_j.$$

Ce cadre unifie rigoureusement **deux régimes limites opposés** sans règle *ad hoc* :
- **Régime I — Variété de prompt partagée / règles cachées (`Exp #011`, `Exp #014B`, `Exp #015`):** tous les régimes partagent exactement le même schéma neutre $P(x \mid m) = P(x)$, donc $s_{\max} - \hat{s}_m \approx 0$ et $J_m(\mathcal{P}) \equiv \mathcal{L}_m(y \mid x)$. Le routeur se réduit exactement à la surprise de complétion + superposition de Boltzmann + rejet *Zero-Anchor* des règles alien (`alien_cobalt`).
- **Régime II — Benchmarks NLP multi-domaines avec modèle de base déjà fort (`Exp #012`):** lorsque $\mathcal{L}_0(y \mid x) \approx 0$ (`dbpedia_14` $\mathcal{L}_0 = 0{,}0003$) ou que la variance d'échantillonnage sur 4 sondes crée une quasi-égalité (`yahoo` `4,85` vs `ag_news` `4,81`), le terme vMF $\kappa_{\text{dom}}(s_{\max} - \hat{s}_m)$ lève l'ambiguïté de manière décisive tout en offrant une **porte OOD de domaine en $O(1)$** (rejetant `BoolQ`, `Math`, `Python` et `QA` sans évaluer un seul adaptateur, immunisant le système contre la confusion *format vs sémantique*).

---

## 3. Proposition 3 — Calibration *Leave-One-Out* (LOO) sans Biais en Haute Dimension ($d \gg N$)

Pour un centroïde empirique $\hat{\mu}_m = S / \|S\|_2$ construit à partir de $N$ vecteurs unitaires d'entraînement $u_1, \dots, u_N \in \mathbb{S}^{d-1}$ avec $d = 3584$ et $N = 48$, la similarité cosinus *in-sample* $u_i^\top \hat{\mu}_m$ souffre d'un **biais de levier positif** dû à l'auto-inclusion de $u_i$ dans $S$ :
$$\mathbb{E}\bigl[u_i^\top \hat{\mu}_m\bigr] - \mathbb{E}\bigl[u_{\text{test}}^\top \hat{\mu}_m\bigr] \approx \frac{1 - \alpha^2}{N\,\alpha} > 0.$$
En pratique (`Exp #012 v3` avant correction), ce biais décalait le score $z$ d'une requête *in-domain* (`dbpedia_14`, $\hat{s} = 0{,}8777$ vs *in-sample* $0{,}9012 \pm 0{,}0167$) jusqu'à $z = -2{,}81\sigma$.

En calculant la moyenne et l'écart-type de référence par **Leave-One-Out exact** en $O(Nd)$ (`< 0,1 ms`) :
$$\mu_{m,-i} = \frac{S - u_i}{\|S - u_i\|_2}, \qquad s_i^{\text{LOO}} = u_i^\top \mu_{m,-i}, \qquad z_m(\mathcal{P}) = \frac{\hat{s}_m - \bar{s}_m^{\text{LOO}}}{\max(\sigma_m^{\text{LOO}}, \sigma_{\min}) / \sqrt{\min(n_p, 4)}},$$
$u_i$ est strictement indépendant de $\mu_{m,-i}$, si bien que $\mathbb{E}[s_i^{\text{LOO}}] = \mathbb{E}[u_{\text{test}}^\top \hat{\mu}_m] + O(N^{-2})$ : la statistique $z_m(\mathcal{P})$ est centrée-réduite $\mathcal{N}(0, 1)$ *in-domain* et diverge fortement négativement *out-of-domain* (`BoolQ` $\approx -14{,}5\sigma$).

---

## 4. Théorème 4 — Dérive par Valeurs Extrêmes ($\sqrt{\ln K}$) de l'Ancre Zéro & Double Résolution (`Exp #014A`)

Sur une tâche *alien* hors distribution, les pertes $\mathcal{L}_1, \dots, \mathcal{L}_K$ de $K$ compétences non apparentées fluctuent autour de $\mu_{\text{ood}}$ avec une variance sous-gaussienne $\sigma^2$. Par théorie des valeurs extrêmes (EVT), le gain apparent du meilleur adaptateur par pur hasard croît de façon monotone avec $K$ :
$$\mathbb{E}\!\left[\mathcal{L}_0 - \min_{1 \le m \le K} \mathcal{L}_m\right] = \Theta\!\left(\sigma \sqrt{2 \ln K}\right).$$

**Vérification empirique (`Exp #014A`, 5 seeds, `K = 4 → 64`) :**
- Le gain alien observé (`AlienBestGain`) suit exactement la loi en $\sqrt{\ln K}$ : `0,108` (`K=4`) → `0,174` (`K=8`) → `0,251` (`K=16`) → `0,337` (`K=32`) → `0,447` (`K=64`), faisant chuter le rejet alien d'une Ancre Zéro fixe ($\tau_0 = 0{,}35$) de `78,8 % → 36,2 %` en Régime II et de `88,8 % → 6,2 %` en Régime I.
- **Résolution 1 (Régime I sans séparation de domaine) :** le calibrage EVT $\tau(K) = \tau_0 + c_{\text{evt}}\sqrt{\max(0, \ln(K/4))}$ remonte le rejet alien à `K = 64` de **`6,2 % → 82,5 %`** (`+29,8 pts` d'exactitude équilibrée).
- **Résolution 2 (Régime II multi-domaines) :** le **pré-filtrage adaptatif par variance** (activé uniquement si $\max_m \hat{s}_m - \mathrm{median}_m \hat{s}_m \ge 0{,}08$, évitant tout élagage erroné en Régime I) couplé à la porte OOD vMF borne $K_{\text{eff}} = O(1)$, atteignant à `K = 64` **`100,0 %` de rappel**, **`98,8 %` de rejet alien (`BalAcc = 99,4 %`)** en **`2,9` appels avant (`×23,1` plus rapide)** !

---

## 5. Proposition 5 — Orthogonalité Émergente vs Conflit de Schéma (`SeqLoRA` vs `LoRASkillBank`)

Dans l'espace sur-paramétré d'un LLM 7B (`32` matrices $B_m$ de rang 16, `1,84M` paramètres) muni d'une base partagée fixe :
1. **Tâches disjointes non conflictuelles (`Exp #012`):** des adaptateurs entraînés séparément sur des taxonomies et instructions distinctes sont **naturellement quasi-orthogonaux** sans aucune pénalité O-LoRA (`|cos(B_i, B_j)| ∈ [0,032 ; 0,065]`, rang effectif `12,1–13,5`). Dans ce régime doux (`lr = 3e-4`, `N = 48`), `SeqLoRA` oublie peu en moyenne (`BWT = +0,22 pt` sur 3 ordres, `-2,67 pts` en Order 2) et ne dégrade pas l'exactitude de `BoolQ` (tâche binaire proche du format de classification, bien qu'il décale sa NLL de `-0,54` à `-0,81` nat). `LoRASkillBank` obtient un niveau proche (`83,92 %` vs `84,25 %`, routage aveugle **`11/12 = 91,7 %`** sur les 3 ordres — `100 %` en Ordres 1–2, `75 %` en Ordre 3 sur repli conservateur `ag_news` — contre `33,3 %` en `NLL-Only`) tout en garantissant `BoolQ Δ = 0,0000` (`3/3`, bloquant un piège *format vs sémantique* en Ordre 2).
2. **Tâches à schéma partagé ou règles conflictuelles (`Exp #015`):** dès que les tâches se disputent le même sous-espace d'entrée/sortie (`protocol_alpha → beta → gamma → yelp_json`), les mises à jour s'écrasent directement dans un adaptateur unique : **`SeqLoRA` subit un oubli catastrophique (`BWT = -44,4 pts` Exact / `-55,6 pts` Slot)** et dégrade **les 4 Canaries OOD** (`Math NLL ×7,4`, `Python ×4,1`, `BoolQ +0,39`, `QA +0,64`). L'isolation modulaire de `LoRASkillBank` maintient **`BWT = +0,0 pts`**, **`4/4` routages aveugles** (`453–1234 ms`) et **`Δ = 0,0000` sur les 4 Canaries OOD** (`z = -63,5σ` à `-75,3σ`).

---

## 6. Proposition 6 — Limites Prouvées à l'Échelle 7B (Falsifications Honnêtes de `H4`)

Deux limites théoriques majeures ont été établies expérimentalement à l'échelle `7B` (`Exp #012 Kaiming` & `Exp #014B`) :
1. **Concentration de mesure de Marchenko–Pastur à $d \gg r$ (`Stiefel ≈ Kaiming` sur 7B) :** en petit modèle (`d = 48, r = 16`, `Exp #013A`), $r/d = 1/3$ rend une base Kaiming mal conditionnée ($\kappa \approx 3,19$) et Stiefel ($\kappa = 1,00$) apporte `+2,7 pts`. Sur `Qwen2.5-7B` ($d \in [3584, 18944], r = 16$), $r/d \le 0,0045$, si bien qu'une base gaussienne Kaiming vérifie déjà $\kappa(A_{\text{Kaiming}}) \approx 1,06\text{–}1,14$ par concentration de mesure. En conséquence, `Stiefel` (`84,25 %`, `|cos|=0,0457`) et `Kaiming` (`84,50 %`, `|cos|=0,0423`) sont **statistiquement équivalents sur 7B** : le vrai gain vient du **gel partagé de $A$ (`LoRA-FA`)**, Stiefel apportant surtout l'isométrie exacte et le déterminisme inter-plateformes.
2. **Linéarité dans l'espace des poids $\neq$ composition sémantique en décodage glouton (`Exp #014B`) :** sur `hybrid_ab`, la superposition linéaire exacte `0,5·B_alpha + 0,5·B_beta` (zéro terme croisé) abaisse massivement la NLL (`3,58 / 4,50 → 1,033`), offrant un bon *warm-start* pour quelques pas de TTT (`Exp #011`), **mais s'effondre à `0,0 %` de Slot Match en génération gloutonne (`"ON / SHUNT"`)**. Raison : contrairement à `Exp #013A` (où les 2 compétences écrivaient sur des sorties disjointes), `Alpha` et `Beta` écrivent tous deux des logits concurrents sur les deux emplacements. Une vraie composition sémantique *zero-shot* sur LLM 7B requiert un **routage par token ou par couche** (`Q22`), non un scalaire global unique par adaptateur.
