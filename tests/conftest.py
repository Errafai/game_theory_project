"""Configuration pytest : backend matplotlib sans fenetre (les tests generent des figures)."""
import matplotlib

matplotlib.use("Agg")
