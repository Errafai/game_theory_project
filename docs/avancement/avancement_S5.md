# Point d'avancement S5 — Expériences

**Groupe 3 — Projet 3 : Information imparfaite, EBP et enchères**
**Réalisé par :** ELMAHTAL Mohamed Yassine — livré le 14/12/2026 (branche `feature/s4-s5-yassine`)
**Rapport détaillé :** `docs/rapport/Rapport_S4_S5_theorie_des_jeux.pdf`

## Protocole complet exécuté

Commande : `python -c "from src.experiences import protocole_complet; protocole_complet()"` (environ 11 min).
Toutes les sorties sont dans `docs/figures/s5_*` (CSV, PNG, transcriptions JSON).

| Expérience | Protocole | Résultat |
|---|---|---|
| Cartographie des EBP | 49 priors × 101 croyances hors chemin, regroupements sur Bière **et** sur Quiche | Les deux existent si P(Fort) ≥ 0,5 et la croyance hors chemin ≥ 0,5 ; aucun EBP pur pour P(Fort) < 0,5 ; seul Bière survit au critère intuitif |
| Équivalence des recettes | n ∈ {2, 3, 5}, 1er et 2nd prix, **10 graines** × N = 100 000 | Écart moyen à (n−1)/(n+1) ≤ 2,8·10⁻⁴ ; théorie dans l'IC 95 % dans 60 simulations sur 60 ; recette plus dispersée au 2nd prix |
| Déviations unilatérales | Grille α (pas de 0,05) + α exact, **5 graines** | Optimum simulé = (n−1)/n pour toutes les graines et tous les n ; l'écart de S3 (α = 0,675 pour n = 3) était du bruit Monte-Carlo |
| Agent | 6 questions × **3 répétitions** × **2 modèles** (`qwen2.5:3b`, `llama3.2:1b`) + faux modèle **scripté** | Verdict correct (relecture manuelle) : qwen 89 %, llama 28 % ; justification sans erreur : qwen 39 %, llama 0 % |

## Points d'honnêteté expérimentale

- Le faux modèle **scripté** (6/6 bons outils) prouve la mécanique, pas la qualité d'un LLM.
- La notation automatique par expression régulière n'est d'accord avec la relecture que dans 81 % des cas (6 faux positifs, 1 faux négatif). Les conclusions reposent sur la **notation manuelle** (`s5_agent_notation_manuelle.csv`).
- qwen utilise `verifier_ebp_biere_quiche` au lieu de `decision_selon_croyance` pour les questions de seuil : le verdict reste juste, mais les deux outils se recouvrent.
- llama recopie souvent le schéma JSON des paramètres au lieu de leur valeur (12 appels sur 23) : 15 appels sur 23 finissent en erreur.

## Tests

`python -m pytest -q` : **56 tests passent**, sans Ollama (30 hérités et 26 nouveaux).

## Écarts prévu / réalisé

S5 a été livrée à l'heure (semaine du 09/12) ; S4 avait une semaine de retard (voir `avancement_S4.md` et le Gantt réalisé).

## Plan pour S6

- Sortie structurée pour le verdict de l'agent, validée sur la notation manuelle.
- Descriptions des outils à clarifier ; essai d'un routage déterministe.
- Second jeu de signalisation avec `verifier_ebp` et le critère intuitif.
- Rapport final à 80 % avec les deux Gantt ; suppression du fichier `rapport_s1.tex:Zone.Identifier` (invalide sous Windows).
