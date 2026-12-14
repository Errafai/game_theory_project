"""Gantt previsionnel et realise du Projet 3 (PNG + source Excel editable).

Le realise est reconstitue a partir de l'historique Git (date et auteur des commits).
Semaines calendaires : S1 commence le mercredi 11/11/2026 (S2 = 18/11, S3 = 25/11,
S4 = 02/12, S5 = 09/12, S6 = 16/12, S7 = 23/12).
Mettre a jour TACHES puis lancer :  python -m src.gantt
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# (phase, tache, responsable, debut_prevu, fin_prevue, debut_reel, fin_reelle, statut, ecart)
# statut : "Fait", "En cours", "A faire", "Retard"
TACHES = [
    ("0-1 Cadrage et theorie", "Depot GitHub, structure Annexe A", "Achraf", 1, 1, 1, 1, "Fait", ""),
    ("0-1 Cadrage et theorie", "Installation Ollama + modele leger", "Achraf", 1, 1, 1, 1, "Fait", ""),
    ("0-1 Cadrage et theorie", "Fiche de lecture (Phase 0)", "Achraf", 1, 1, 1, 1, "Fait", ""),
    ("0-1 Cadrage et theorie", "Gantt previsionnel + rapport S1", "Achraf", 1, 1, 1, 1, "Fait", ""),
    ("2-3 Python", "Solveur equilibres_ebp + Biere ou Quiche", "Anas", 2, 2, 2, 2, "Fait", ""),
    ("2-3 Python", "Simulation enchere (1er/2nd prix, IC 95 %)", "Anas", 2, 2, 2, 2, "Fait", ""),
    ("2-3 Python", "Tests pytest des fonctions pures", "Anas / Wiame", 2, 3, 2, 4, "Fait",
     "S3 livree le 03/12"),
    ("4 Agents", "Outils @tool verifier_ebp, simuler_enchere (.invoke)", "Wiame", 3, 3, 3, 4, "Fait",
     "livre le 03/12 (semaine S4)"),
    ("4 Agents", "Premieres experiences (carte EBP, recettes, deviations)", "Wiame", 4, 4, 4, 4, "Fait",
     "avance sur le plan"),
    ("4 Agents", "Critere intuitif + 2 nouveaux outils", "Yassine", 4, 4, 5, 5, "Fait",
     "pousse le 14/12"),
    ("4 Agents", "Agent : faux modele scripte puis Ollama (verbose)", "Yassine", 4, 4, 5, 5, "Fait",
     "pousse le 14/12"),
    ("4 Agents", "Rotation des roles + Gantt prevu / realise", "Yassine", 4, 4, 5, 5, "Fait",
     "pousse le 14/12"),
    ("5 Experiences", "Protocole encheres (10 graines) et deviations", "Yassine", 5, 5, 5, 5, "Fait", ""),
    ("5 Experiences", "Cartographie EBP complete (Biere et Quiche)", "Yassine", 5, 5, 5, 5, "Fait", ""),
    ("5 Experiences", "Agent : 2 modeles x 6 questions x 3 repetitions", "Yassine", 5, 5, 5, 5, "Fait", ""),
    ("6-7 Tests et rapport", "Code finalise, tests complets", "A repartir", 6, 6, 6, 6, "A faire", ""),
    ("6-7 Tests et rapport", "Rapport redige a 80 % (Gantt inclus)", "A repartir", 6, 6, 6, 6, "A faire", ""),
    ("6-7 Tests et rapport", "Remise rapport + code zippe, bilan du Gantt", "A repartir", 7, 7, 7, 7, "A faire", ""),
]

JALONS = [(1, "Fiche de lecture"), (6, "Rapport a 80 %"), (7, "Remise du rapport")]
ROTATION_APRES = 4
COULEURS = {"Fait": "#2e8b57", "En cours": "#f0a030", "A faire": "#9aa5b1", "Retard": "#d64545"}
COLONNES = ["Phase", "Tache", "Responsable", "Debut prevu", "Fin prevue", "Debut reel",
            "Fin reelle", "Duree reelle (sem.)", "Statut", "Ecart (semaines)", "Commentaire"]


def taches_dataframe(taches=TACHES):
    lignes = [(ph, t, r, dp, fp, dr, fr, fr - dr + 1, s, fr - fp, c)
              for ph, t, r, dp, fp, dr, fr, s, c in taches]
    return pd.DataFrame(lignes, columns=COLONNES)


def dessiner(taches=TACHES, chemin=ROOT / "docs" / "gantt_realise.png"):
    n = len(taches)
    fig, ax = plt.subplots(figsize=(13, 0.48 * n + 2.6))
    for i, (ph, nom, resp, dp, fp, dr, fr, statut, _) in enumerate(taches):
        y = n - 1 - i
        ax.barh(y + 0.18, fp - dp + 1, left=dp - 1, height=0.28, color="#cfd6de")
        ax.barh(y - 0.12, fr - dr + 1, left=dr - 1, height=0.36, color=COULEURS[statut])
        ax.text(fr + 0.05, y - 0.12, resp, va="center", fontsize=7)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"[{t[0].split()[0]}] {t[1]}" for t in reversed(taches)], fontsize=8)
    ax.set_xticks([w + 0.5 for w in range(7)])
    ax.set_xticklabels([f"S{w + 1}\n{d}" for w, d in enumerate(
        ["11/11", "18/11", "25/11", "02/12", "09/12", "16/12", "23/12"])])
    ax.set_xlim(0, 7.9)
    for w in range(8):
        ax.axvline(w, color="#e5e9ee", lw=0.6, zorder=0)
    ax.axvline(ROTATION_APRES, color="black", ls="--", lw=1.2)
    ax.text(ROTATION_APRES + 0.05, n - 0.4, "Rotation des roles", fontsize=8)
    for w in range(1, 8):  # 7 points d'avancement hebdomadaires
        ax.plot(w - 0.5, -0.9, marker="v", color="#555", ms=5)
    for w, label in JALONS:
        ax.plot(w, -0.9, marker="D", color="black")
        ax.text(w - 0.05, -1.55, label, fontsize=7, ha="right")
    ax.set_ylim(-2, n)
    poignees = [plt.Rectangle((0, 0), 1, 1, color="#cfd6de")] + \
               [plt.Rectangle((0, 0), 1, 1, color=c) for c in COULEURS.values()]
    ax.legend(poignees, ["Prevu"] + list(COULEURS), ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.07), fontsize=8)
    ax.set_title("Projet 3 (Groupe 3) - Gantt realise : prevu (gris) et realise (couleur)\n"
                 "triangles = points d'avancement hebdomadaires, losanges = jalons")
    plt.tight_layout()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(chemin, dpi=150)
    plt.close(fig)
    return chemin


def ecrire_excel(taches=TACHES, chemin=ROOT / "docs" / "avancement" / "gantt_source.xlsx"):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    taches_dataframe(taches).to_excel(chemin, index=False)
    return chemin


if __name__ == "__main__":
    print("Image :", dessiner())
    print("Source Excel :", ecrire_excel())
