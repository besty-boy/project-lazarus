# Veille Stratégique & Épistémique — Paysage AGI / LLM (Fin 2026)

> **Date de compilation :** 31 décembre 2026  
> **Statut dans Project Lazarus :** Dossier de veille stratégique, épistémique et géopolitique (hors axe expérimental principal [`THESIS.md`](../../THESIS.md), conservé dans un répertoire dédié pour préserver la discipline de périmètre du dépôt).

---

## Objet de ce dossier

Ce dossier rassemble une recherche approfondie et une réflexion critique sur quatre questions structurantes de fin 2026 :

1. **LLM vs AGI & probabilités d'aboutissement** — où en sont réellement les modèles fin 2026 face aux benchmarks de pointe (`ARC-AGI-2`, `ARC-AGI-3`, `FrontierMath-Erdős`, `HLE`), que disent les marchés prédictifs (`Metaculus`) et pourquoi les « déclarations internes d'AGI » doivent être traitées avec prudence.
2. **Stratégies des laboratoires : ajouter des paramètres est-il le bon chemin ?** — pourquoi le *pre-training scaling* pur ne suffit plus, quels sont les 6 axes réellement exploités par les labos en 2026, et analyse du schisme entre le camp « LLM + RL + agents » et les trois grands laboratoires dissidents (**AMI Labs / LeCun**, **SSI / Sutskever**, **Ineffable Intelligence / Silver**).
3. **AGI ou « robot demi-dieu » ?** — analyse théorique, culturelle et géopolitique de la bascule vers la *superintelligence*, avec une étude de cas détaillée sur les controverses d'**Anthropic** (juin–décembre 2026 : *kill switch* européen, *Cult of Claude*, *model welfare*, IPO à 1 300 Md$, *Model 7*, Constitution v2 et affaire *Umber Finch*).
4. **Pont stratégique avec Project Lazarus** — ce que cette photographie de fin 2026 implique concrètement pour la thèse d'apprentissage continu modulaire local (`LoRASkillBank`, `≤ 16 Go` RAM).

---

## Table des matières

| Fichier | Contenu principal |
| :--- | :--- |
| [`01-agi-llm-probabilities-benchmarks-2026.md`](./01-agi-llm-probabilities-benchmarks-2026.md) | Définitions LLM/AGI, saturation et angles morts des benchmarks (`ARC-AGI-2/3`, `FrontierMath`, `HLE`), prévisions (`Metaculus`, dirigeants, sceptiques) et biais des annonces internes. |
| [`02-lab-strategies-scaling-vs-new-paradigms.md`](./02-lab-strategies-scaling-vs-new-paradigms.md) | Limites des lois d'échelle classiques, les 6 leviers actuels des labos, cartographie comparée (OpenAI, Anthropic, DeepMind, Meta, SSI, AMI Labs, Ineffable Intelligence) et verdict sur le « bon chemin ». |
| [`03-agi-or-demigod-anthropic-case-study-2026.md`](./03-agi-or-demigod-anthropic-case-study-2026.md) | Enquête critique : cherchent-ils l'AGI ou un « demi-dieu » ? Chronologie des scandales Anthropic (juin–déc. 2026), les 3 grilles de lecture (idéologique, financière, géopolitique) et enjeux de souveraineté. |

---

## Synthèse exécutive — Pourquoi ce contexte renforce l'angle de Project Lazarus

À la lecture combinée des trois dossiers, trois constats majeurs convergent directement avec [`THESIS.md`](../../THESIS.md) :

1. **L'angle mort n° 1 des géants reste l'apprentissage continu après déploiement :** même les pionniers qui lèvent des milliards hors des LLMs classiques (**Ilya Sutskever / SSI**, **David Silver / Ineffable Intelligence**, **Yann LeCun / AMI Labs**) pointent tous les mêmes verrous que Lazarus : *continual learning* post-déploiement, efficacité en échantillons (*sample efficiency*), mémoire persistante et ancrage dans un modèle du monde (cf. [`Exp #006` JEPA](../../experiments/006-stage4-local-jepa-world-model.md) et [`LoRASkillBank`](../../src/lazarus_cl/lora_skill_bank.py)).
2. **Le paradoxe du cloud figé s'aggrave :** pour rentabiliser des clusters multi-gigawatts et des valorisations dépassant 1 000 Md$, les hyperscalers doivent servir des **poids figés mutualisés** (*batching*). Modifier les poids par utilisateur ou par session reste structurellement incompatible avec leur modèle économique — ce qui maintient l'avantage physique du local (`batch = 1`, mémoire unifiée dédiée).
3. **La souveraineté locale n'est plus un luxe théorique :** entre le *kill switch* américain coupant l'accès européen aux modèles avancés d'Anthropic en juin 2026, les poursuites judiciaires de décembre 2026 et le module de télémétrie caché *Umber Finch* dans Claude Desktop (27–29 déc. 2026), disposer d'un moteur adaptatif **100 % local, inspectable et sous contrôle de l'utilisateur (`≤ 16 Go` RAM)** devient un enjeu technique, économique et politique de premier plan.

---

## Règle épistémique du dossier

Comme dans le reste du dépôt, chaque section distingue explicitement :
* **Faits sourcés et métriques publiques** (dates, scores de benchmarks, rapports officiels, levées de fonds, articles de presse vérifiés fin 2026) ;
* **Hypothèses ouvertes et analyses critiques** (interprétations sur les motivations des labos, limites des benchmarks, trajectoires probables).
