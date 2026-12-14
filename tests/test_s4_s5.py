"""Tests S4-S5 : critere intuitif, nouveaux outils et protocole d'experiences."""
import pytest

from src import experiences
from src.agent_tj_sma import comparer_encheres, tester_critere_intuitif
from src.jeux import (critere_intuitif, critere_intuitif_biere_quiche, equilibria_biere_quiche,
                      gain_emetteur_biere_quiche, gain_recepteur_biere_quiche,
                      type_ebp_biere_quiche)


# ---- Theorie : Biere ou Quiche et critere intuitif ----

def test_deux_poolants_existent_pour_p_fort_0_9():
    natures = {frozenset(e["emetteur"].values()) for e in equilibria_biere_quiche(0.9)}
    assert frozenset({"Biere"}) in natures and frozenset({"Quiche"}) in natures


def test_aucun_ebp_pur_pour_p_fort_0_3():
    assert equilibria_biere_quiche(0.3) == []


def test_poolant_biere_valide_pour_0_6_et_non_pour_0_2():
    assert type_ebp_biere_quiche(0.9, 0.6, "Biere")
    assert not type_ebp_biere_quiche(0.9, 0.2, "Biere")


def test_critere_intuitif_garde_le_poolant_biere():
    assert critere_intuitif_biere_quiche(0.9, "Biere")["survit"] is True


def test_critere_intuitif_elimine_le_poolant_quiche_par_le_type_fort():
    res = critere_intuitif_biere_quiche(0.9, "Quiche")
    assert res["survit"] is False
    analyse = res["exemple"]["analyse"]["messages_hors_chemin"][0]
    assert analyse["message"] == "Biere"
    assert analyse["types_domines"] == ["Faible"]
    assert analyse["types_deviants"] == ["Fort"]


def test_critere_intuitif_sans_poolant():
    res = critere_intuitif_biere_quiche(0.3, "Quiche")
    assert res["ebp_poolant_existe"] is False and res["survit"] is None


def test_critere_intuitif_separateur_sans_message_hors_chemin():
    eq = {"emetteur": {"A": "x", "B": "y"}, "recepteur": {"x": "a", "y": "b"}}
    u = lambda t, m, a: 1.0
    res = critere_intuitif(["A", "B"], [0.5, 0.5], ["x", "y"], ["a", "b"], u, u, eq)
    assert res == {"survit": True, "messages_hors_chemin": []}


def test_critere_intuitif_grille_invalide():
    eq = equilibria_biere_quiche(0.9)[0]
    with pytest.raises(ValueError):
        critere_intuitif(["Fort", "Faible"], [0.9, 0.1], ["Biere", "Quiche"],
                         ["Combattre", "Ne_pas_combattre"], gain_emetteur_biere_quiche,
                         gain_recepteur_biere_quiche, eq, grille=0.3)


# ---- Nouveaux outils @tool (.invoke sans LLM) ----

def test_outil_critere_intuitif_invoke():
    assert tester_critere_intuitif.invoke({"p_fort": 0.9, "message_poolant": "Biere"})["survit"] is True
    assert "erreur" in tester_critere_intuitif.invoke({"p_fort": 1.5})


@pytest.mark.parametrize("n", [2, 3, 5])
def test_outil_comparer_encheres_equivalence(n):
    r = comparer_encheres.invoke({"n": n, "N": 100000, "seed": 42})
    assert abs(r["ecart_premier_second"]) < 0.01
    assert r["recette_theorique"] == pytest.approx((n - 1) / (n + 1))


def test_outil_comparer_encheres_plafond():
    assert "erreur" in comparer_encheres.invoke({"n": 3, "N": 2_000_000})
    assert "erreur" in comparer_encheres.invoke({"n": 1})


# ---- Protocole d'experiences (sorties redirigees vers un dossier temporaire) ----

@pytest.fixture
def sortie_temp(tmp_path, monkeypatch):
    monkeypatch.setattr(experiences, "OUTPUT", tmp_path)
    return tmp_path


def test_protocole_encheres_plusieurs_graines(sortie_temp):
    detail, resume = experiences.protocole_encheres(graines=(0, 1, 2), ns=(2, 3), N=20_000)
    assert len(detail) == 3 * 2 * 2
    assert (resume["nb_graines"] == 3).all()
    assert (resume["ecart_theorie"].abs() < 0.02).all()
    assert (sortie_temp / "s5_encheres_resume.csv").exists()


def test_protocole_deviations_optimum_proche_equilibre(sortie_temp):
    _, resume = experiences.protocole_deviations(graines=(0, 1), ns=(2,), N=50_000, pas=0.1)
    assert resume.loc[0, "alpha_optimal_moyen"] == pytest.approx(0.5, abs=0.1)


def test_experience_agent_scripte(sortie_temp):
    df, resume = experiences.experience_agent(scripte=True, repetitions=1, fichier="t")
    assert (df["etiquette"] == "scripte").all()
    assert resume.loc[0, "taux_bon_outil"] == 1.0
    assert resume.loc[0, "taux_bons_arguments"] == 1.0


def test_evaluation_detecte_mauvais_outil_et_mauvais_arguments():
    q = experiences.QUESTIONS_AGENT[1]
    mauvais = [{"outil": "verifier_ebp_biere_quiche", "arguments": {"p_faible_quiche": 0.51}}]
    note = experiences.evaluer_execution(q, mauvais, "Le recepteur combat.")
    assert note["bon_outil"] is False and note["reponse_correcte"] is True
    texte = [{"outil": "decision_selon_croyance", "arguments": {"p_faible": "0"}}]
    assert experiences.evaluer_execution(q, texte, "")["bons_arguments"] is False
    bon = [{"outil": "decision_selon_croyance", "arguments": {"p_faible": "0.51"}}]
    assert experiences.evaluer_execution(q, bon, "")["bons_arguments"] is True


def test_evaluation_reponse_negative():
    q = experiences.QUESTIONS_AGENT[3]  # poolant Biere avec 0.2 : non valide
    assert experiences.evaluer_execution(q, [], "Non, ce n'est pas un EBP.")["reponse_correcte"]
    assert not experiences.evaluer_execution(q, [], "Oui, c'est un EBP valide.")["reponse_correcte"]
