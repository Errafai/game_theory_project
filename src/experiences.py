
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
