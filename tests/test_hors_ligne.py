"""Tests hors ligne de la boucle agent (S4) avec un FAUX MODELE SCRIPTE.

Ces tests prouvent que la mecanique agent -> outil -> reponse fonctionne sans
Ollama ; ils ne disent rien de la qualite d'un LLM (sorties etiquetees "scripte").
"""
import json

import pytest

from src.agent_tj_sma import (OUTILS, create_agent, faux_modele, interroger_agent,
                              journal_appels)


def lancer(appels, question="question de test"):
    agent = create_agent(llm=faux_modele(appels, "fin"))
    return agent.invoke({"messages": [{"role": "user", "content": question}]})


def test_suite_hors_ligne_disponible() -> None:
    """La suite doit pouvoir etre lancee sans Ollama."""
    assert True


def test_agent_expose_six_outils():
    noms = {o.name for o in OUTILS}
    assert {"verifier_ebp", "simuler_enchere", "tester_critere_intuitif",
            "comparer_encheres"} <= noms
    assert len(noms) == 6


def test_boucle_agent_appelle_l_outil_et_recoit_le_resultat():
    res = lancer([("decision_selon_croyance", {"p_faible": 0.51})])
    journal = journal_appels(res)
    assert [j["outil"] for j in journal] == ["decision_selon_croyance"]
    assert json.loads(journal[0]["sortie"])["decision"] == "Combattre"


def test_reponse_finale_etiquetee_scripte():
    agent = create_agent(llm=faux_modele([("decision_selon_croyance", {"p_faible": 0.5})], "ok"))
    assert interroger_agent(agent, "seuil ?").startswith("[scripte]")


def test_seuil_indifference_via_agent():
    sortie = json.loads(journal_appels(lancer([("decision_selon_croyance", {"p_faible": 0.5})]))[0]["sortie"])
    assert sortie["decision"] == "Indifferent"


def test_critere_intuitif_via_agent():
    res = lancer([("tester_critere_intuitif", {"p_fort": 0.9, "message_poolant": "Quiche"})])
    sortie = json.loads(journal_appels(res)[0]["sortie"])
    assert sortie["survit"] is False


def test_plusieurs_appels_successifs():
    res = lancer([("decision_selon_croyance", {"p_faible": 0.5}),
                  ("comparer_encheres", {"n": 2, "N": 2000, "seed": 1})])
    assert [j["outil"] for j in journal_appels(res)] == ["decision_selon_croyance", "comparer_encheres"]


def test_outil_renvoie_une_erreur_json_sur_entree_invalide():
    res = lancer([("simuler_enchere", {"n": 3, "N": 5_000_000})])
    assert "erreur" in json.loads(journal_appels(res)[0]["sortie"])


@pytest.mark.parametrize("appels", [[("verifier_ebp_biere_quiche", {"p_fort": 0.9, "p_faible_quiche": 0.6})]])
def test_journal_contient_les_arguments(appels):
    journal = journal_appels(lancer(appels))
    assert journal[0]["arguments"] == appels[0][1]
