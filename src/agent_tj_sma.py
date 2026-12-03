
"""Agent intelligent pour les jeux de signalisation et les enchères."""

import os
from typing import Literal

from langchain.agents import create_agent as build_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

try:
    from .jeux import (
        equilibres_ebp,
        equilibria_biere_quiche,
        decision_recepteur,
        enchere,
    )
except ImportError:
    from jeux import (
        equilibres_ebp,
        equilibria_biere_quiche,
        decision_recepteur,
        enchere,
    )


DEFAULT_MODEL = "llama3.2:1b"


def nom_modele():
    return os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)


@tool
def verifier_ebp(
    types: list[str],
    prior: list[float],
    messages: list[str],
    actions: list[str],
    gains_emetteur: list[list[list[float]]],
    gains_recepteur: list[list[list[float]]],
    grille: float = 0.1,
) -> dict:
    """Recherche les EBP purs d'un jeu de signalisation fini.

    Les gains sont des tableaux indexes par type, message et action.
    Le prior contient les probabilites initiales des types.
    """

    def u_emetteur(t, m, a):
        return gains_emetteur[
            types.index(t)
        ][messages.index(m)][actions.index(a)]

    def u_recepteur(t, m, a):
        return gains_recepteur[
            types.index(t)
        ][messages.index(m)][actions.index(a)]

    try:
        resultats = equilibres_ebp(
            types,
            prior,
            messages,
            actions,
            u_emetteur,
            u_recepteur,
            grille,
        )

        return {
            "nombre_equilibres": len(resultats),
            "equilibres": resultats,
        }

    except (ValueError, IndexError, TypeError) as e:
        return {"erreur": str(e)}


@tool
def verifier_ebp_biere_quiche(
    p_fort: float = 0.9,
    p_faible_quiche: float = 0.6,
) -> dict:
    """Verifie le pooling sur Biere pour une croyance donnee."""

    if not 0 < p_fort < 1:
        return {"erreur": "p_fort doit etre dans ]0,1["}

    if not 0 <= p_faible_quiche <= 1:
        return {"erreur": "Croyance invalide"}

    # Grille contenant les croyances au centieme.
    resultats = equilibria_biere_quiche(
        p_fort=p_fort,
        grille=0.01,
    )

    valides = [
        eq for eq in resultats
        if eq["emetteur"] == {
            "Fort": "Biere",
            "Faible": "Biere",
        }
        and abs(
            eq["croyances"]["Quiche"]["Faible"]
            - p_faible_quiche
        ) < 1e-9
    ]

    return {
        "p_fort": p_fort,
        "p_faible_quiche": p_faible_quiche,
        "decision": decision_recepteur(p_faible_quiche),
        "ebp_valide": bool(valides),
        "equilibres": valides,
        "hypothese": "Gains pedagogiques du prototype S2",
        "grille": 0.01,
    }


@tool
def decision_selon_croyance(p_faible: float) -> dict:
    """Determine la meilleure reponse du recepteur."""

    try:
        return {
            "p_faible": p_faible,
            "decision": decision_recepteur(p_faible),
            "seuil": 0.5,
        }

    except ValueError as e:
        return {"erreur": str(e)}


@tool
def simuler_enchere(
    n: int,
    type_enchere: Literal["premier", "second"] = "premier",
    N: int = 100000,
    seed: int = 42,
) -> dict:
    """Simule une enchere academique a valeurs privees uniformes."""

    if not 2 <= n <= 100:
        return {"erreur": "Nombre de joueurs invalide"}

    if not 1 <= N <= 1000000:
        return {"erreur": "N doit etre entre 1 et 1000000"}

    if type_enchere not in ("premier", "second"):
        return {"erreur": "Type d'enchere invalide"}

    alpha = (n - 1) / n if type_enchere == "premier" else 1.0

    try:
        return enchere(
            n=n,
            alpha=alpha,
            N=N,
            seed=seed,
            prix=type_enchere,
        )

    except ValueError as e:
        return {"erreur": str(e)}


SYSTEM_PROMPT = """
Tu es un assistant academique specialise en theorie des jeux
et systemes multi-agents.

Tes domaines sont :
- les jeux de signalisation ;
- les equilibres bayesiens parfaits ;
- les croyances sur et hors equilibre ;
- les encheres au premier et au second prix.

Regles :
1. Utilise les outils Python pour les calculs.
2. N'invente jamais de resultat numerique.
3. Explique les resultats en francais.
4. Distingue theorie et simulation.
5. A une croyance de 0.5, le recepteur est indifferent.
6. Signale que les gains de Biere ou Quiche sont pedagogiques.
7. Demande les parametres manquants si necessaire.
"""


def create_agent(model_name=None, **kwargs):
    """Construit un agent LangChain avec Ollama."""

    llm = ChatOllama(
        model=model_name or nom_modele(),
        temperature=0,
    )

    return build_agent(
        model=llm,
        tools=[
            verifier_ebp,
            verifier_ebp_biere_quiche,
            decision_selon_croyance,
            simuler_enchere,
        ],
        system_prompt=SYSTEM_PROMPT,
        **kwargs,
    )


def interroger_agent(agent, question):
    """Envoie une question et retourne la reponse finale."""

    resultat = agent.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    return resultat["messages"][-1].content


if __name__ == "__main__":
    agent = create_agent()

    print("Agent Theorie des jeux - Semaine 3")
    print("Tapez quitter pour terminer.")

    while True:
        question = input("\nVous : ")

        if question.lower() == "quitter":
            break

        try:
            print("Agent :", interroger_agent(agent, question))
        except Exception as e:
            print("Erreur :", e)
