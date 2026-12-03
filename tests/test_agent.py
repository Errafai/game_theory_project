
"""Tests hors ligne des outils LangChain."""

from src.agent_tj_sma import (
    verifier_ebp,
    verifier_ebp_biere_quiche,
    decision_selon_croyance,
    simuler_enchere,
)


def test_seuil_indifference():

    resultat = decision_selon_croyance.invoke({
        "p_faible": 0.5
    })

    assert resultat["decision"] == "Indifferent"


def test_seuil_combattre():

    resultat = decision_selon_croyance.invoke({
        "p_faible": 0.51
    })

    assert resultat["decision"] == "Combattre"


def test_seuil_ne_pas_combattre():

    resultat = decision_selon_croyance.invoke({
        "p_faible": 0.49
    })

    assert resultat["decision"] == "Ne_pas_combattre"


def test_pooling_biere_valide():

    resultat = verifier_ebp_biere_quiche.invoke({
        "p_fort": 0.9,
        "p_faible_quiche": 0.6,
    })

    assert resultat["ebp_valide"] is True


def test_pooling_biere_non_valide():

    resultat = verifier_ebp_biere_quiche.invoke({
        "p_fort": 0.9,
        "p_faible_quiche": 0.2,
    })

    assert resultat["ebp_valide"] is False


def test_enchere_premier_prix():

    resultat = simuler_enchere.invoke({
        "n": 3,
        "type_enchere": "premier",
        "N": 100000,
        "seed": 42,
    })

    assert abs(
        resultat["recette_moyenne"] - 0.5
    ) < 0.01


def test_enchere_second_prix():

    resultat = simuler_enchere.invoke({
        "n": 5,
        "type_enchere": "second",
        "N": 100000,
        "seed": 42,
    })

    assert abs(
        resultat["recette_moyenne"] - 2 / 3
    ) < 0.01


def test_plafond_simulation():

    resultat = simuler_enchere.invoke({
        "n": 3,
        "N": 2000000,
    })

    assert "erreur" in resultat


def test_reproductibilite():

    parametres = {
        "n": 3,
        "type_enchere": "premier",
        "N": 1000,
        "seed": 42,
    }

    r1 = simuler_enchere.invoke(parametres)
    r2 = simuler_enchere.invoke(parametres)

    assert r1 == r2


def test_solveur_general():

    resultat = verifier_ebp.invoke({
        "types": ["T"],
        "prior": [1.0],
        "messages": ["M"],
        "actions": ["A", "B"],
        "gains_emetteur": [[[1, 0]]],
        "gains_recepteur": [[[1, 0]]],
    })

    assert resultat["nombre_equilibres"] == 1
    assert resultat["equilibres"][0]["recepteur"]["M"] == "A"
