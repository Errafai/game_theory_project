# Point d'avancement S4 — Agent (mi-parcours)

**Groupe 3 — Projet 3 : Information imparfaite, EBP et enchères**
**Réalisé par :** ELMAHTAL Mohamed Yassine — livré le 14/12/2026 (branche `feature/s4-s5-yassine`)

## Travail réalisé depuis S3

| Attendu du guide (S4) | Livrable |
|---|---|
| Agent testé avec un faux modèle | `FauxModeleScripte` + `faux_modele()` dans `src/agent_tj_sma.py` ; 8 nouveaux tests de bout en bout dans `tests/test_hors_ligne.py` (sorties étiquetées `[scripte]`) |
| Agent testé avec Ollama, `verbose=True` | `create_agent(modele, verbose=True)` ; démonstration avec `qwen2.5:3b` dans `notebooks/02_outils_agent.ipynb` |
| Au moins 2 nouveaux outils `@tool` | `tester_critere_intuitif` (Cho-Kreps) et `comparer_encheres` (équivalence des recettes) ; l'agent compte 6 outils |
| Nouvelles fonctions pures | `critere_intuitif()` (général), `critere_intuitif_biere_quiche()`, `type_ebp_biere_quiche()` dans `src/jeux.py` |
| Premières expériences | Déjà livrées en S3 (carte EBP, recettes, déviations) ; reprises avec plusieurs graines en S5 |
| Rotation des rôles + Gantt prévu / réalisé | `docs/gantt_realise.png`, source `docs/avancement/gantt_source.xlsx` (`python -m src.gantt`) |

## Résultat théorique clé

Pour P(Fort) = 0,9, les deux EBP regroupants existent. Le critère intuitif :
- **garde** le regroupement sur Bière (Quiche est dominé à l'équilibre pour le type Fort) ;
- **élimine** le regroupement sur Quiche : Bière est dominé pour le type Faible (3 > 2), donc le récepteur attribue Bière au Fort et ne combat pas, et le type Fort dévie (3 > 2).

## Écarts prévu / réalisé

S4 était prévue pour la semaine du 02/12. Elle a été poussée le 14/12, soit une semaine de retard, en même temps que S5.

## Rotation des rôles (proposée, à valider en séance)

| Membre | S1–S4 | S5–S7 |
|---|---|---|
| ELATIFI Anas | Chef de projet / Théorie | Quant / Python |
| ELMAHTAL Mohamed Yassine | Quant / Python | Développeur agent |
| ERRAFAI Achraf | Développeur agent | Testeur / Expérimentateur |
| ERRAOUI Wiame | Testeur / Expérimentateur | Chef de projet / Théorie |

## Difficultés

- Les faux modèles de LangChain refusent `bind_tools` : une sous-classe qui l'accepte permet de rejouer de vrais appels d'outils.
- Le premier appel Ollama prend de 1 à 4 minutes sur CPU (chargement du modèle).

## Plan de la semaine suivante

Protocole complet de S5 : graines, répétitions, deux modèles, notation des réponses de l'agent.
