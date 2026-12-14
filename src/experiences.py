
"""Experiences scientifiques - Semaine 3."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from .jeux import (
    equilibria_biere_quiche,
    enchere,
    analyser_deviations,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)


def preparer_experience(**parametres):
    return {
        "statut": "preparee",
        "parametres": parametres
    }


# EXPERIENCE 1 : Cartographie des EBP

def cartographie_ebp():

    priors = np.linspace(0.01, 0.99, 99)
    croyances = np.linspace(0, 1, 101)

    matrice = np.zeros(
        (len(croyances), len(priors))
    )

    for j, p_fort in enumerate(priors):

        equilibres = equilibria_biere_quiche(
            p_fort=float(p_fort),
            grille=0.01,
        )

        for eq in equilibres:

            if eq["emetteur"] == {
                "Fort": "Biere",
                "Faible": "Biere",
            }:
                mu = eq["croyances"]["Quiche"]["Faible"]
                i = int(round(mu * 100))
                matrice[i, j] = 1

    fig, ax = plt.subplots(figsize=(9, 6))

    image = ax.imshow(
        matrice,
        origin="lower",
        aspect="auto",
        extent=[0.005, 0.995, -0.005, 1.005],
        cmap=ListedColormap(["#dc2626", "#16a34a"]),
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    ax.axhline(0.5, linestyle="--", color="black")
    ax.axvline(0.5, linestyle="--", color="black")

    ax.set_xlabel("P(Fort)")
    ax.set_ylabel("P(Faible | Quiche)")
    ax.set_title("Validite du pooling sur Biere")

    colorbar = fig.colorbar(image, ticks=[0, 1])
    colorbar.ax.set_yticklabels(["Non valide", "Valide"])

    fig.tight_layout()
    fig.savefig(
        OUTPUT / "cartographie_ebp.png",
        dpi=300
    )

    plt.close(fig)

    return matrice


# EXPERIENCE 2 : Equivalence des recettes

def comparaison_encheres(N=100000, seed=42):

    resultats = []

    for n in [2, 3, 5]:

        for prix in ["premier", "second"]:

            alpha = (n - 1) / n if prix == "premier" else 1

            resultat = enchere(
                n=n,
                alpha=alpha,
                N=N,
                seed=seed,
                prix=prix,
            )

            moyenne = resultat["recette_moyenne"]
            theorie = (n - 1) / (n + 1)
            ic = resultat["ic95_recette"]

            resultats.append({
                "n": n,
                "prix": prix,
                "recette_simulee": moyenne,
                "recette_theorique": theorie,
                "ecart_absolu": abs(moyenne - theorie),
                "ic_inf": ic[0],
                "ic_sup": ic[1],
                "theorie_dans_ic": ic[0] <= theorie <= ic[1],
            })

    df = pd.DataFrame(resultats)

    df.to_csv(
        OUTPUT / "resultats_encheres.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    x = np.arange(3)
    largeur = 0.25

    for i, prix in enumerate(["premier", "second"]):

        subset = df[df["prix"] == prix]

        moyennes = subset["recette_simulee"].to_numpy()

        erreurs = [
            moyennes - subset["ic_inf"].to_numpy(),
            subset["ic_sup"].to_numpy() - moyennes,
        ]

        ax.bar(
            x + (i - 1) * largeur,
            moyennes,
            largeur,
            yerr=erreurs,
            capsize=4,
            label=f"{prix.capitalize()} prix",
        )

    ax.bar(
        x + largeur,
        [1 / 3, 1 / 2, 2 / 3],
        largeur,
        label="Theorie",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([
        "2 joueurs",
        "3 joueurs",
        "5 joueurs"
    ])

    ax.set_ylabel("Recette moyenne")
    ax.set_title("Equivalence des recettes des encheres")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "comparaison_encheres.png",
        dpi=300,
    )

    plt.close(fig)

    return df


# EXPERIENCE 3 : Analyse des deviations

def experience_deviations(N=100000, seed=42):

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5)
    )

    tableaux = []

    for ax, n in zip(axes, [2, 3, 5]):

        alpha_eq = (n - 1) / n

        alphas = sorted(set(
            np.linspace(0, 1, 41).tolist()
            + [alpha_eq]
        ))

        resultat = analyser_deviations(
            n=n,
            alphas=alphas,
            N=N,
            seed=seed,
            prix="premier",
        )

        df = pd.DataFrame(resultat["deviations"])
        df["n"] = n
        tableaux.append(df)

        ax.plot(
            df["alpha"],
            df["gain_moyen"],
            label="Gain simule",
        )

        ax.axvline(
            alpha_eq,
            linestyle="--",
            color="red",
            label="Equilibre theorique",
        )

        ax.set_title(f"n = {n}")
        ax.set_xlabel("Coefficient alpha")
        ax.set_ylabel("Gain moyen")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "analyse_deviations.png",
        dpi=300,
    )

    plt.close(fig)

    df_final = pd.concat(
        tableaux,
        ignore_index=True
    )

    df_final.to_csv(
        OUTPUT / "resultats_deviations.csv",
        index=False,
    )

    return df_final


# EXECUTION AUTOMATIQUE

if __name__ == "__main__":

    print("Experience 1 : Cartographie EBP")
    cartographie_ebp()
    print("Graphique 1 genere.")

    print("\nExperience 2 : Comparaison des encheres")
    print(comparaison_encheres().to_string(index=False))
    print("Graphique 2 genere.")

    print("\nExperience 3 : Analyse des deviations")
    experience_deviations()
    print("Graphique 3 genere.")

    print("\nToutes les experiences sont terminees.")
    print("Resultats enregistres dans :", OUTPUT)


# ===========================================================================
# S5 - Protocole complet : plusieurs graines, plusieurs parties, deux modeles
# ===========================================================================

import json
import re
import time
import unicodedata

from .jeux import critere_intuitif_biere_quiche

GRAINES = tuple(range(10))


def protocole_encheres(graines=GRAINES, ns=(2, 3, 5), N=100_000):
    """Equivalence des recettes repetee sur plusieurs graines.

    Renvoie (detail, resume). Le resume donne, pour chaque (n, prix), la moyenne
    et l'ecart-type des recettes simulees entre graines, l'ecart a la theorie
    et le taux de couverture de l'IC a 95 % (attendu : environ 95 %).
    """
    lignes = []
    for n in ns:
        theorie = (n - 1) / (n + 1)
        for prix in ("premier", "second"):
            alpha = (n - 1) / n if prix == "premier" else 1.0
            for s in graines:
                r = enchere(n=n, alpha=alpha, N=N, seed=int(s), prix=prix)
                ic = r["ic95_recette"]
                lignes.append({"n": n, "prix": prix, "seed": int(s),
                               "recette": r["recette_moyenne"], "theorie": theorie,
                               "ic_inf": ic[0], "ic_sup": ic[1],
                               "theorie_dans_ic": ic[0] <= theorie <= ic[1]})
    detail = pd.DataFrame(lignes)
    resume = (detail.groupby(["n", "prix"])
              .agg(recette_moyenne=("recette", "mean"), ecart_type_graines=("recette", "std"),
                   theorie=("theorie", "first"), couverture_ic95=("theorie_dans_ic", "mean"),
                   nb_graines=("seed", "count"))
              .reset_index())
    resume["ecart_theorie"] = resume["recette_moyenne"] - resume["theorie"]
    detail.to_csv(OUTPUT / "s5_encheres_detail.csv", index=False)
    resume.to_csv(OUTPUT / "s5_encheres_resume.csv", index=False)

    # On trace l'ecart a la theorie : a l'echelle des recettes, il serait invisible.
    fig, ax = plt.subplots(figsize=(8, 5))
    pos = np.arange(len(ns))
    for i, prix in enumerate(("premier", "second")):
        sub = resume[resume["prix"] == prix]
        ax.errorbar(pos + (i - 0.5) * 0.15, sub["ecart_theorie"],
                    yerr=1.96 * sub["ecart_type_graines"], fmt="o", capsize=5,
                    label=f"{prix} prix : moyenne sur {len(graines)} graines (+/- 1,96 et)")
    ax.axhline(0, color="black", ls="--", lw=1, label="Theorie (n-1)/(n+1)")
    ax.set_xticks(pos)
    ax.set_xticklabels([f"n = {n}\ntheorie {(n - 1) / (n + 1):.4f}" for n in ns])
    ax.set_ylabel("Recette simulee - recette theorique")
    ax.set_title(f"Equivalence des recettes - {len(graines)} graines x N = {N:,}".replace(",", " "))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT / "s5_equivalence_recettes.png", dpi=200)
    plt.close(fig)
    return detail, resume


def protocole_deviations(graines=tuple(range(5)), ns=(2, 3, 5), N=100_000, pas=0.05):
    """Deviations unilaterales au premier prix, repetees sur plusieurs graines.

    Pour chaque graine, on cherche l'alpha qui maximise le gain simule ; on compte
    la part des graines ou il est a moins d'un pas de l'equilibre (n-1)/n et on
    mesure le plus grand gain simule d'une deviation (bruit Monte-Carlo attendu).
    """
    lignes, resume = [], []
    fig, axes = plt.subplots(1, len(ns), figsize=(5 * len(ns), 4.5))
    for ax, n in zip(np.atleast_1d(axes), ns):
        alpha_eq = (n - 1) / n
        alphas = sorted(set(np.round(np.arange(0, 1 + 1e-9, pas), 4).tolist() + [alpha_eq]))
        courbes = []
        meilleurs, gains_dev = [], []
        for s in graines:
            res = analyser_deviations(n=n, alphas=alphas, N=N, seed=int(s), prix="premier")
            df = pd.DataFrame(res["deviations"])
            courbes.append(df["gain_moyen"].to_numpy())
            best = df.loc[df["gain_moyen"].idxmax()]
            meilleurs.append(float(best["alpha"]))
            gains_dev.append(float(df["ecart_vs_equilibre"].max()))
            for row in res["deviations"]:
                lignes.append({"n": n, "seed": int(s), **row})
        courbes = np.array(courbes)
        moy, et = courbes.mean(axis=0), courbes.std(axis=0, ddof=1)
        ax.plot(alphas, moy, label="gain moyen (graines)")
        ax.fill_between(alphas, moy - 1.96 * et, moy + 1.96 * et, alpha=0.3, label="+/- 1,96 et")
        ax.axvline(alpha_eq, color="red", ls="--", label=f"equilibre {alpha_eq:.3f}")
        ax.set_title(f"n = {n}")
        ax.set_xlabel("alpha (mise = alpha * v)")
        ax.set_ylabel("gain moyen du joueur 0")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        resume.append({"n": n, "alpha_equilibre": alpha_eq,
                       "gain_theorique_equilibre": 1 / (n * (n + 1)),
                       "alpha_optimal_moyen": float(np.mean(meilleurs)),
                       "part_graines_optimum_a_un_pas": float(np.mean(
                           [abs(a - alpha_eq) <= pas + 1e-9 for a in meilleurs])),
                       "gain_max_deviation_moyen": float(np.mean(gains_dev)),
                       "gain_max_deviation_max": float(np.max(gains_dev)),
                       "nb_graines": len(graines)})
    fig.suptitle(f"Deviations unilaterales au premier prix ({len(graines)} graines, N = {N})")
    fig.tight_layout()
    fig.savefig(OUTPUT / "s5_deviations.png", dpi=200)
    plt.close(fig)
    detail, resume = pd.DataFrame(lignes), pd.DataFrame(resume)
    detail.to_csv(OUTPUT / "s5_deviations_detail.csv", index=False)
    resume.to_csv(OUTPUT / "s5_deviations_resume.csv", index=False)
    return detail, resume


def cartographie_ebp_complete(pas_prior=0.02):
    """Carte des EBP poolants (Biere et Quiche) selon P(Fort) et la croyance hors chemin.

    Panneau gauche : poolant Biere, axe vertical P(Faible | Quiche).
    Panneau droit  : poolant Quiche, axe vertical P(Faible | Biere).
    Le critere intuitif est indique dans le titre de chaque panneau.
    """
    priors = np.round(np.arange(pas_prior, 1, pas_prior), 4)
    mus = np.round(np.linspace(0, 1, 101), 2)
    cartes = {"Biere": np.zeros((len(mus), len(priors))),
              "Quiche": np.zeros((len(mus), len(priors)))}
    lignes = []
    for j, p in enumerate(priors):
        eqs = equilibria_biere_quiche(p_fort=float(p), grille=0.01)
        n_sep = sum(e["nature"] == "separateur" for e in eqs)
        for e in eqs:
            msgs = set(e["emetteur"].values())
            if len(msgs) == 1:
                m = msgs.pop()
                autre = "Quiche" if m == "Biere" else "Biere"
                i = int(round(e["croyances"][autre]["Faible"] * 100))
                cartes[m][i, j] = 1
        lignes.append({"p_fort": float(p), "nb_ebp": len(eqs), "nb_separateurs": n_sep,
                       "poolant_biere": bool(cartes["Biere"][:, j].any()),
                       "poolant_quiche": bool(cartes["Quiche"][:, j].any()),
                       "mu_min_biere": float(mus[cartes["Biere"][:, j] > 0].min()) if cartes["Biere"][:, j].any() else None,
                       "mu_min_quiche": float(mus[cartes["Quiche"][:, j] > 0].min()) if cartes["Quiche"][:, j].any() else None})
    df = pd.DataFrame(lignes)
    df.to_csv(OUTPUT / "s5_cartographie_ebp.csv", index=False)

    ci = {m: critere_intuitif_biere_quiche(0.9, m)["survit"] for m in ("Biere", "Quiche")}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, m in zip(axes, ("Biere", "Quiche")):
        autre = "Quiche" if m == "Biere" else "Biere"
        ax.imshow(cartes[m], origin="lower", aspect="auto",
                  extent=[priors[0] - pas_prior / 2, priors[-1] + pas_prior / 2, -0.005, 1.005],
                  cmap=ListedColormap(["#e5e7eb", "#16a34a" if ci[m] else "#f59e0b"]),
                  vmin=0, vmax=1, interpolation="nearest")
        ax.axhline(0.5, ls="--", color="black", lw=1)
        ax.axvline(0.5, ls=":", color="black", lw=1)
        ax.set_xlabel("P(Fort)")
        ax.set_ylabel(f"croyance hors chemin P(Faible | {autre})")
        verdict = "survit au critere intuitif" if ci[m] else "elimine par le critere intuitif"
        ax.set_title(f"Poolant sur {m} : zone EBP en couleur\n({verdict})")
    fig.suptitle("Cartographie des EBP poolants de Biere ou Quiche (aucun EBP separateur pur)")
    fig.tight_layout()
    fig.savefig(OUTPUT / "s5_cartographie_ebp.png", dpi=200)
    plt.close(fig)
    return df


# ---------------------------------------------------------------------------
# Experience agent : deux modeles Ollama, plusieurs repetitions
# ---------------------------------------------------------------------------

def _normaliser(texte):
    texte = unicodedata.normalize("NFKD", str(texte)).encode("ascii", "ignore").decode()
    return texte.lower().replace(",", ".")


NEGATION = r"\b(non|pas|n'est|invalide|elimine|ne survit)"

QUESTIONS_AGENT = [
    {"id": "Q1_seuil_0.50",
     "question": "A partir de quelle croyance P(Faible | Quiche) le recepteur combat-il ? "
                 "Verifie avec une croyance de 0.5.",
     "outil": "decision_selon_croyance", "args": {"p_faible": 0.5},
     "attendu": lambda t: "indiffer" in t},
    {"id": "Q2_seuil_0.51",
     "question": "A partir de quelle croyance P(Faible | Quiche) le recepteur combat-il ? "
                 "Verifie avec une croyance de 0.51.",
     "outil": "decision_selon_croyance", "args": {"p_faible": 0.51},
     "attendu": lambda t: "combat" in t and not re.search(r"ne (pas )?combat|ne combat pas|ne_pas_combattre", t)},
    {"id": "Q3_pooling_biere_0.6",
     "question": "Le pooling sur Biere est-il un EBP pour P(Fort)=0.9 et P(Faible | Quiche)=0.6 ?",
     "outil": "verifier_ebp_biere_quiche", "args": {"p_fort": 0.9, "p_faible_quiche": 0.6},
     "attendu": lambda t: not re.search(NEGATION, t)},
    {"id": "Q4_pooling_biere_0.2",
     "question": "Le pooling sur Biere est-il un EBP pour P(Fort)=0.9 et P(Faible | Quiche)=0.2 ?",
     "outil": "verifier_ebp_biere_quiche", "args": {"p_fort": 0.9, "p_faible_quiche": 0.2},
     "attendu": lambda t: bool(re.search(NEGATION, t))},
    {"id": "Q5_critere_intuitif_quiche",
     "question": "Le pooling sur Quiche avec P(Fort)=0.9 survit-il au critere intuitif ?",
     "outil": "tester_critere_intuitif", "args": {"p_fort": 0.9, "message_poolant": "Quiche"},
     "attendu": lambda t: bool(re.search(r"ne survit pas|elimine|ne passe pas|pas .*survi", t))},
    {"id": "Q6_equivalence_n3",
     "question": "Compare la recette des encheres au premier et au second prix avec 3 joueurs, "
                 "N=100000 et graine 42.",
     "outil": "comparer_encheres", "args": {"n": 3},
     "attendu": lambda t: bool(re.search(r"0\.(49|50|5\b)", t))},
]


def _args_corrects(attendus, obtenus):
    for cle, val in attendus.items():
        if cle not in obtenus:
            return False
        try:
            if abs(float(obtenus[cle]) - float(val)) > 1e-6:
                return False
        except (TypeError, ValueError):
            if str(obtenus[cle]) != str(val):
                return False
    return True


def evaluer_execution(q, journal, reponse):
    """Note une execution : bon outil, bons arguments, reponse finale correcte."""
    appels_bons = [j for j in journal if j["outil"] == q["outil"]]
    return {"outil_appele": bool(journal),
            "bon_outil": bool(appels_bons),
            "bons_arguments": any(_args_corrects(q["args"], j["arguments"]) for j in appels_bons),
            "reponse_correcte": bool(q["attendu"](_normaliser(reponse)))}


def experience_agent(modeles=("qwen2.5:3b", "llama3.2:1b"), repetitions=3, temperature=0.5,
                     questions=None, scripte=False, fichier="s5_agent"):
    """Pose chaque question `repetitions` fois a chaque modele et note les executions.

    Chaque repetition utilise une graine Ollama differente (seed = repetition) a
    temperature > 0 : les reponses varient mais restent reproductibles.
    scripte=True utilise le faux modele (etiquete "scripte") au lieu d'Ollama.
    """
    from .agent_tj_sma import create_agent, faux_modele, journal_appels

    questions = questions or QUESTIONS_AGENT
    lignes, transcripts = [], []
    if scripte:
        modeles = ("faux_modele_scripte",)
    for modele in modeles:
        if not scripte:  # chargement du modele en memoire, exclu des mesures
            create_agent(modele, temperature=0).invoke({"messages": [{"role": "user", "content": "Bonjour"}]})
        for rep in range(repetitions):
            for q in questions:
                if scripte:
                    agent = create_agent(llm=faux_modele([(q["outil"], q["args"])], "reponse scriptee"))
                else:
                    agent = create_agent(modele, temperature=temperature, seed=rep)
                t0 = time.perf_counter()
                try:
                    res = agent.invoke({"messages": [{"role": "user", "content": q["question"]}]},
                                       {"recursion_limit": 12})
                    journal, reponse, erreur = journal_appels(res), res["messages"][-1].content, ""
                except Exception as e:  # on note l'echec sans arreter le protocole
                    journal, reponse, erreur = [], "", f"{type(e).__name__}: {e}"[:300]
                duree = time.perf_counter() - t0
                note = evaluer_execution(q, journal, reponse)
                if scripte:
                    note["reponse_correcte"] = None  # reponse scriptee : non evaluable
                lignes.append({"modele": modele, "repetition": rep, "question": q["id"],
                               "duree_s": round(duree, 2), "nb_appels": len(journal),
                               "outils": "|".join(j["outil"] for j in journal),
                               "erreur": erreur, **note,
                               "etiquette": "scripte" if scripte else "reel"})
                transcripts.append({"modele": modele, "repetition": rep, "question": q["question"],
                                    "appels": journal, "reponse": reponse, "erreur": erreur})
    df = pd.DataFrame(lignes)
    df.to_csv(OUTPUT / f"{fichier}_detail.csv", index=False)
    with open(OUTPUT / f"{fichier}_transcripts.json", "w", encoding="utf-8") as f:
        json.dump(transcripts, f, ensure_ascii=False, indent=1, default=str)
    resume = (df.groupby("modele")
              .agg(executions=("question", "count"), taux_outil_appele=("outil_appele", "mean"),
                   taux_bon_outil=("bon_outil", "mean"), taux_bons_arguments=("bons_arguments", "mean"),
                   taux_reponse_correcte=("reponse_correcte", "mean"), duree_moyenne_s=("duree_s", "mean"))
              .reset_index())
    resume.to_csv(OUTPUT / f"{fichier}_resume.csv", index=False)
    return df, resume


def figure_agent(df, fichier="s5_agent"):
    """Taux de bon outil et de reponse correcte par question et par modele."""
    reel = df[df["etiquette"] == "reel"]
    if reel.empty:
        return None
    tab = reel.groupby(["question", "modele"])[["bon_outil", "reponse_correcte"]].mean().unstack("modele")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, col, titre in zip(axes, ("bon_outil", "reponse_correcte"),
                              ("Bon outil appele", "Reponse finale correcte")):
        tab[col].plot.barh(ax=ax)
        ax.set_xlim(0, 1)
        ax.set_title(titre)
        ax.set_xlabel(f"taux sur {reel['repetition'].nunique()} repetitions")
        ax.grid(alpha=0.2, axis="x")
    fig.suptitle("Agent LangChain + Ollama : qualite des appels d'outils (resultats reels)")
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{fichier}.png", dpi=200)
    plt.close(fig)
    return tab


def protocole_complet(agent=True, repetitions=3):
    """Lance tout le protocole S5 et renvoie les tableaux de resume."""
    sorties = {"cartographie": cartographie_ebp_complete(),
               "encheres": protocole_encheres()[1],
               "deviations": protocole_deviations()[1],
               "agent_scripte": experience_agent(scripte=True, repetitions=1, fichier="s5_agent_scripte")[1]}
    if agent:
        df, resume = experience_agent(repetitions=repetitions)
        figure_agent(df)
        sorties["agent"] = resume
    return sorties


def figure_agent_notation_manuelle(fichier="s5_agent"):
    """Figure finale : bon outil, bons arguments, verdict et justification notes a la main.

    Lit docs/figures/s5_agent_notation_manuelle.csv (relecture des transcriptions).
    """
    df = pd.read_csv(OUTPUT / "s5_agent_notation_manuelle.csv")
    cols = {"bon_outil": "Bon outil", "bons_arguments": "Bons arguments",
            "reponse_correcte": "Verdict (auto, regex)", "verdict_correct_manuel": "Verdict (manuel)",
            "justification_correcte_manuel": "Justification (manuel)"}
    tab = df.groupby("modele")[list(cols)].mean().rename(columns=cols).T
    fig, ax = plt.subplots(figsize=(9, 4.6))
    tab.plot.barh(ax=ax)
    for cont in ax.containers:
        ax.bar_label(cont, labels=[f"{v:.0%}" for v in cont.datavalues], fontsize=8, padding=2)
    ax.set_xlim(0, 1.1)
    ax.invert_yaxis()
    ax.set_xlabel(f"taux sur {len(df) // df['modele'].nunique()} executions par modele")
    ax.set_title("Agent LangChain + Ollama : resultats reels (6 questions x 3 repetitions)")
    ax.grid(alpha=0.2, axis="x")
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{fichier}.png", dpi=200)
    plt.close(fig)
    return tab
