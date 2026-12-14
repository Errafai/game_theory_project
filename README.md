# Projet 3 — Information imparfaite, EBP et enchères

**Module :** Théorie des jeux et systèmes multi-agents  
**Groupe 3 :** ELATIFI Anas, ELMAHTAL Mohamed Yassine, ERRAFAI Achraf, ERRAOUI Wiame  
**Périmètre actuel :** S1 à S5 — solveur EBP, enchères, agent LangChain + Ollama (S4) et protocole d'expériences complet (S5).

## Installation

Python 3.10+ est recommandé. Sur un ordinateur peu puissant :

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Installer [Ollama](https://ollama.com), puis télécharger le modèle léger :

```bash
ollama pull llama3.2:1b
export OLLAMA_MODEL=llama3.2:1b   # Windows PowerShell : $env:OLLAMA_MODEL="llama3.2:1b"
```

Le template d'agent lit `OLLAMA_MODEL` et utilise `llama3.2:1b` par défaut.

## Tests

```bash
pytest -q
```

Les tests tournent sans Ollama : la boucle agent est testée avec un faux modèle **scripté** (`tests/test_hors_ligne.py`).

## Agent (S4)

Six outils `@tool` dans `src/agent_tj_sma.py` : `verifier_ebp`, `verifier_ebp_biere_quiche`,
`decision_selon_croyance`, `simuler_enchere`, `tester_critere_intuitif` (critère de Cho-Kreps) et
`comparer_encheres` (équivalence des recettes). Mode trace : `create_agent("qwen2.5:3b", verbose=True)`.

## Expériences (S5)

```bash
python -c "from src.experiences import protocole_complet; protocole_complet()"   # ~10 min avec Ollama
python -m src.gantt                                                               # Gantt réalisé + source Excel
```

Résultats dans `docs/figures/s5_*` (CSV + PNG) ; comptes rendus dans `docs/avancement/`.

## Structure S1

```text
docs/
├── avancement/rapport_s1.md
├── fiche_lecture.tex
├── gantt_previsionnel.mmd
├── gantt_previsionnel.png
└── rapport/
notebooks/
├── 01_theorie_prototype.ipynb
├── 02_outils_agent.ipynb
└── 03_experiences.ipynb
src/
├── agent_tj_sma.py
├── experiences.py
└── jeux.py
tests/
├── test_hors_ligne.py
└── test_jeux.py
```
