
"""Agent intelligent pour les jeux de signalisation et les enchères."""

import os
from typing import Literal

from langchain.agents import create_agent as build_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

try:
    from .jeux import (
        equilibres_ebp,
        equilibria_biere_quiche,
        decision_recepteur,
        enchere,
        critere_intuitif_biere_quiche,
    )
except ImportError:
    from jeux import (
        equilibres_ebp,
        equilibria_biere_quiche,
        decision_recepteur,
        enchere,
        critere_intuitif_biere_quiche,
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


# ---------------------------------------------------------------------------
# S4 - Nouveaux outils
# ---------------------------------------------------------------------------

@tool
def tester_critere_intuitif(
    p_fort: float = 0.9,
    message_poolant: Literal["Biere", "Quiche"] = "Quiche",
) -> dict:
    """Applique le critere intuitif de Cho-Kreps a l'EBP poolant de Biere ou Quiche.

    p_fort : probabilite a priori du type Fort, dans ]0,1[.
    message_poolant : "Biere" ou "Quiche", le petit-dejeuner choisi par les deux types.
    Renvoie si un EBP poolant existe et s'il survit au critere intuitif,
    avec le type qui a interet a devier.
    """
    if not 0 < p_fort < 1:
        return {"erreur": "p_fort doit etre dans ]0,1["}
    try:
        res = critere_intuitif_biere_quiche(p_fort, message_poolant, grille=0.1)
    except ValueError as e:
        return {"erreur": str(e)}
    sortie = {k: v for k, v in res.items() if k != "exemple"}
    if res.get("exemple"):
        analyse = res["exemple"]["analyse"]["messages_hors_chemin"]
        sortie["analyse"] = analyse
    sortie["hypothese"] = "Gains pedagogiques du prototype S2"
    return sortie


@tool
def comparer_encheres(
    n: int,
    N: int = 100000,
    seed: int = 42,
) -> dict:
    """Compare la recette du premier prix et du second prix (equivalence des recettes).

    n : nombre de joueurs (2 a 100) ; N : nombre d'encheres simulees (max 1 000 000) ;
    seed : graine. Renvoie les deux recettes simulees, leurs IC a 95 %,
    la recette theorique (n-1)/(n+1) et si la theorie est dans chaque IC.
    """
    if not 2 <= n <= 100:
        return {"erreur": "Nombre de joueurs invalide"}
    if not 1 <= N <= 1000000:
        return {"erreur": "N doit etre entre 1 et 1000000"}
    theorie = (n - 1) / (n + 1)
    sortie = {"n": n, "N": N, "seed": seed, "recette_theorique": theorie}
    for prix, alpha in (("premier", (n - 1) / n), ("second", 1.0)):
        r = enchere(n=n, alpha=alpha, N=N, seed=seed, prix=prix)
        sortie[prix] = {"recette_moyenne": r["recette_moyenne"], "ic95": r["ic95_recette"],
                        "theorie_dans_ic": r["ic95_recette"][0] <= theorie <= r["ic95_recette"][1]}
    sortie["ecart_premier_second"] = sortie["premier"]["recette_moyenne"] - sortie["second"]["recette_moyenne"]
    return sortie


OUTILS = [
    verifier_ebp,
    verifier_ebp_biere_quiche,
    decision_selon_croyance,
    simuler_enchere,
    tester_critere_intuitif,
    comparer_encheres,
]


class FauxModeleScripte(GenericFakeChatModel):
    """Faux modele de chat SCRIPTE : rejoue une liste de messages fixee a l'avance.

    Il prouve que la mecanique agent -> outil -> reponse fonctionne sans Ollama,
    jamais la qualite d'un LLM. Toute sortie doit etre etiquetee "scripte".
    """

    def bind_tools(self, tools, **kwargs):
        return self


def faux_modele(appels: list[tuple[str, dict]], reponse_finale: str) -> FauxModeleScripte:
    """Construit un faux modele qui appelle les outils donnes puis repond."""
    script = [AIMessage(content="", tool_calls=[{"name": nom, "args": args, "id": f"appel_{i}"}])
              for i, (nom, args) in enumerate(appels)]
    script.append(AIMessage(content=f"[scripte] {reponse_finale}"))
    return FauxModeleScripte(messages=iter(script))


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
8. Pour le critere intuitif (Cho-Kreps), utilise tester_critere_intuitif.
9. Pour comparer premier et second prix, utilise comparer_encheres.
"""


def create_agent(model_name=None, llm=None, temperature=0.0, seed=None,
                 verbose=False, **kwargs):
    """Construit un agent LangChain.

    llm : modele deja construit (par exemple FauxModeleScripte) ; sinon ChatOllama
    avec model_name (ou OLLAMA_MODEL). verbose=True affiche chaque etape
    (appels d'outils et resultats) : c'est le mode debug de LangGraph.
    """
    if llm is None:
        llm = ChatOllama(
            model=model_name or nom_modele(),
            temperature=temperature,
            seed=seed,
            base_url="http://127.0.0.1:11434",
        )

    return build_agent(
        model=llm,
        tools=OUTILS,
        system_prompt=SYSTEM_PROMPT,
        debug=verbose,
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


def journal_appels(resultat) -> list[dict]:
    """Extrait les appels d'outils (nom, arguments, sortie) d'une execution de l'agent."""
    sorties = {m.tool_call_id: m.content for m in resultat["messages"] if isinstance(m, ToolMessage)}
    journal = []
    for m in resultat["messages"]:
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                journal.append({"outil": call["name"], "arguments": call["args"],
                                "sortie": sorties.get(call["id"])})
    return journal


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
