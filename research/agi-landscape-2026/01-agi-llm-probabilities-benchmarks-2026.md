# 01 — AGI, LLMs, Benchmarks & Probabilités (État des lieux fin 2026)

> **Dernière mise à jour :** 31 décembre 2026

---

## 1. Clarification conceptuelle : LLM, AGI et ASI

Le débat public confond régulièrement trois régimes techniques distincts :

| Notion | Définition opérationnelle | État fin 2026 |
| :--- | :--- | :--- |
| **LLM (*Large Language Model*)** | Modèle fondé sur l'architecture Transformer (souvent *Mixture-of-Experts* en 2026), pré-entraîné sur des corpus massifs puis spécialisé par RL et *test-time compute*. | **Déployé à grande échelle** (`GPT-6.x`, `Claude 5.x`, `Gemini 4`, `DeepSeek V3/V4`). |
| **AGI (*Artificial General Intelligence*)** | Système capable d'égaler ou dépasser l'humain sur la quasi-totalité des tâches cognitives économiquement utiles, avec **apprentissage continu**, transfert hors distribution et autonomie fiable. | **Non atteint de façon consensuelle** (revendications *internes* non auditées). |
| **ASI (*Artificial Superintelligence*)** | Système dépassant qualitativement les meilleurs humains collectivement dans tous les domaines (science, ingénierie, stratégie). | **Objectif affiché** par OpenAI, Meta, SSI et Microsoft ; aucun système déployé. |

### Le phénomène de la « frontière en dents de scie » (*Jagged Frontier*)
En fin 2026, les meilleurs modèles résolvent des problèmes de mathématiques de niveau olympiade, rédigent du code complexe, auditent des failles de sécurité et coordonnent des sous-agents. Pourtant, ils échouent encore de façon surprenante sur quatre capacités qu'un enfant maîtrise naturellement :

1. **Raisonnement causal physique :** distinguer une corrélation statistique d'un mécanisme causal dans le monde réel (gravité, inertie, intentionnalité).
2. **Mémoire persistante et apprentissage continu :** hors fenêtre de contexte ou bricolages externes, un LLM commercial n'apprend pas durablement de ses erreurs d'une session à l'autre.
3. **Efficacité en échantillons (*sample efficiency*) :** les humains généralisent à partir de quelques exemples ; les LLMs exigent des ordres de grandeur de données supplémentaires.
4. **Planification fiable à horizon long :** maintenir la cohérence d'un projet sur des semaines/mois lorsque les contraintes changent, sans dériver ni contourner les règles (*specification gaming*).

---

## 2. Ce que disent vraiment les benchmarks fin 2026

L'année 2026 a été marquée par une **chute rapide des benchmarks réputés « imbattables »**, mais qui cache un écart massif entre *puissance brute par API* et *généralisation sobre*.

| Benchmark | Ce qu'il mesure | Scores marquants (déc. 2026) | Ce que le score cache |
| :--- | :--- | :--- | :--- |
| **ARC-AGI-2** | Raisonnement abstrait compositionnel (conçu pour résister à la mémorisation ; 0 % au lancement en mars 2025) | **95,8 %** (`GPT-6.3 Astra` / `6.2 Astra`), **95,4 %** (`Claude Opus 5.6`), **94,2 %** (`Gemini 4 Carbon`) sur le classement API frontier | Les scores API autorisent un budget de calcul massif au temps d'inférence (jusqu'à des milliers de dollars par run). Sur la piste **Kaggle** (sans internet, budget capé à ~50 $), l'écart d'efficacité reste énorme. |
| **ARC-AGI-3** *(lancé mars 2026)* | **Benchmark interactif** : explorer des jeux abstraits inédits *sans aucune instruction en langage naturel* et acquérir des compétences en ligne | Passé de **0,26 %** (mars 2026) à **81,2 %** (harnais standard, nov. 2026) et **86,6 %** semi-privé (`Claude Opus 5.6 XHigh`, 30 déc.) / **83,0 %** (`GPT-6.3 Astra Max`) | Très sensible au *harness* (jusqu'à 99,9 % avec adaptateurs dédiés). François Chollet prépare déjà **ARC-AGI-4** (invention ouverte, T1 2027) et **ARC-AGI-5**. |
| **Humanity's Last Exam (HLE)** | 2 500 questions multimodales de niveau doctorat/recherche | **73,2 %** (`Claude Fable 5.2`, leader au 31 déc. 2026) | Forte progression, mais reste un format question-réponse statique (pas d'expérimentation réelle). |
| **FrontierMath (v2 & Erdős)** | Mathématiques de recherche avancées ; la branche **Erdős** porte sur des problèmes ouverts / de recherche | Tier 4 proche de la saturation selon certains classements, mais sur **FrontierMath-Erdős** (Epoch AI, indépendant) : **30,9 %** (`GPT-6.3 Astra`), **11,8 %** (`GPT-6.2 Sol`), **7,3 %** (`Gemini 4 Neon`) | Montre que dès qu'on sort des problèmes fermés vers la recherche mathématique ouverte, l'écart reste considérable. |

**Enseignement clé :** les benchmarks statiques saturent désormais en 12 à 18 mois dès lors qu'on injecte du *test-time compute* et du RL ciblé. La frontière réelle s'est déplacée vers **l'efficacité de calcul par unité d'apprentissage** et **l'invention ouverte en environnement dynamique**.

---

## 3. Probabilités et horizons (Timelines) pour atteindre l'AGI

### 3.1 Marchés prédictifs et agrégateurs indépendants
* **Metaculus (*When Will the First General AI Be Announced?*) :** les prévisions se sont brutalement compressées à l'automne 2026. Sans changement des critères de résolution, la médiane est passée d'**avril 2033** (le 4 septembre 2026) à **juin 2030** (le 18 novembre 2026) — soit près de trois ans de compression en onze semaines.
* **Distribution de probabilité agrégée (2026) :** ~25 % de probabilité avant 2029, ~50 % entre 2030 et 2033, avec une longue traîne au-delà de 2040 si les architectures actuelles plafonnent.

### 3.2 Déclarations des dirigeants de laboratoires (fin 2026)
* **Sam Altman (OpenAI) :** dans un entretien à *TIME* (août 2026), il indiquait qu'OpenAI n'avait pas encore l'AGI mais prévoyait de disposer d'un système **interne** qu'il qualifierait personnellement d'AGI d'ici fin 2026 (appuyé sur la famille **Astra**, conçue comme « stagiaire de recherche IA automatisé »). Le *Chief Research Officer* Mark Chen estimait alors OpenAI à « 80 % du chemin ».
* **Demis Hassabis (Google DeepMind) :** dans un profil *WSJ Magazine* (octobre 2026), il ramène son horizon à **2 à 3 ans** (2028–2029), tout en rappelant que plusieurs verrous scientifiques subsistent.
* **Dario Amodei (Anthropic) :** rejette le terme d'AGI (jugé trop flou) au profit de *« powerful AI »*, mais la mise à jour du rapport de risque du **10 décembre 2026** indique que leur modèle interne non publié (**Model 7**) a franchi leur seuil d'accélération automatisée de la R&D en IA (indice interne AECI à 187 points, pente d'accélération estimée à ×2,17 depuis fin 2025).

### 3.3 Critique épistémique : le piège de l'« AGI interne »
Une analyse rigoureuse impose trois garde-fous face à ces chiffres :

1. **Absence de vérifiabilité :** un modèle « interne » (*Astra*, *Model 7*) ne peut être ni reproduit, ni audité, ni falsifié par la communauté scientifique. Même sur *Model 7*, la barre d'erreur à 95 % chevauche en grande partie `Claude Opus 5.5` et l'intervalle de confiance de la pente (`1,74×` à `2,67×`) descend sous le propre seuil `2×` d'Anthropic.
2. **Conflit d'intérêts financier :** annoncer une AGI imminente soutient des valorisations historiques (ex. IPO d'Anthropic à ~1 300 Md$ en nov./déc. 2026) et des engagements d'infrastructure de plusieurs dizaines de milliards de dollars.
3. **Glissement sémantique :** la définition de l'AGI tend à être redéfinie *a posteriori* pour coller à ce que les systèmes savent déjà faire (codage, recherche assistée en silicium), en mettant de côté l'apprentissage continu, la sobriété énergétique et l'ancrage dans le monde physique.
