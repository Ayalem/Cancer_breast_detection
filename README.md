# Détection du cancer du sein par apprentissage automatique

Projet 11 — ML en Python (SDBDIA 3).

Reproduction puis amélioration de l'article : I. Koc, W. Tashan, I. Shayea, A. Zhetpisbayeva,
*Breast Cancer Detection Based on Machine Learning*, CSNT 2024 (IEEE), DOI 10.1109/CSNT60213.2024.10545785.

## Contenu

| Dossier / fichier | Rôle |
|---|---|
| `notebooks/breast_cancer_ml.ipynb` | Notebook unique : Partie 1 baseline, Partie 2 améliorations, Partie 3 comparaison |
| `dataset/` | Wisconsin Diagnostic Breast Cancer (UCI) : `wdbc.data`, `wdbc.names` |
| `article/figures/` | Figures générées par le notebook |
| `results/` | Tableaux de résultats (CSV) générés par le notebook |
| `Projet11.pdf`, `structureETconsignes.pdf` | Sujet et consignes du cours |

## Exécution

```bash
python -m pip install -r requirements.txt
jupyter notebook notebooks/breast_cancer_ml.ipynb
```

Le notebook est déjà exécuté : ses sorties sont enregistrées, il peut être lu sans être relancé.

Durée d'exécution : environ 20 à 35 minutes sur 8 cœurs (validation croisée imbriquée).

Seed fixée à 42. Résultat de la baseline : SVM 96,6 % ± 1,2 d'accuracy en moyenne sur 10 découpages 80/20 (article : 96,7 %).
