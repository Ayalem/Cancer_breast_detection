# Notes de recherche — améliorer la baseline WDBC

**Données :** 569 lignes, 30 variables, 37,3 % de malins (1,68:1), 21 paires à |r| > 0,9, 24 VIF > 10.
**Conclusion :** la baseline est proche du plafond (AUC ≈ 0,996). Le gain réaliste porte sur le **rappel** (seuil de décision) et la **fiabilité de l'évaluation**, pas sur l'accuracy.

| Méthode | Pertinence pour WDBC | Hyperparamètres à régler | Risque de sur-apprentissage |
|---|---|---|---|
| **Régression logistique L2 / elastic-net** | Classes presque linéairement séparables ; la régularisation gère la colinéarité, L1 sélectionne des variables. AUC imbriquée 0,9956 [1] | `C` 1e-3–1e2 (log) ; `l1_ratio` {0 ; 0,5 ; 1} ; `class_weight` {None, balanced} | Low |
| **SVM RBF réglé** | Meilleur modèle de l'article ; adapté aux petits échantillons. AUC imbriquée 0,9961 [1] | `C` {0,1 ; 1 ; 10 ; 100} ; `gamma` {scale ; 0,001 ; 0,01 ; 0,03 ; 0,1} ; `class_weight` {None, balanced} | Med |
| **Yeo-Johnson** (`PowerTransformer`) | 23 variables très asymétriques ; aide surtout Naive Bayes et SVM | activé / désactivé | Low |
| **ACP** | 10 composantes = 95 % de la variance ; décorrèle les entrées de Naive Bayes et KNN | `n_components` {5, 10, 15, 17} ou sans ACP | Low |
| **Élagage par corrélation** | Retire les doublons (rayon/périmètre/aire) en gardant des variables interprétables, contrairement à l'ACP. À 0,95 : 24 variables gardées sur 30, dont 15 à VIF > 10 ; à 0,7 : 11 gardées, aucune à VIF > 10 [10]. Gain de score non attendu | seuil sur \|r\| {0,7 ; 0,9 ; 0,95} ou sans élagage | Low |
| **Filtre univarié** (information mutuelle) | Peu adapté : garde des variables redondantes. Essai sur l'apprentissage : rappel 0,892 contre 0,953 sans filtre. **Écarté** | `k` 5–25 | Med (High hors pipeline) |
| **Random Forest** | Demandé par le sujet ; robuste à l'asymétrie et à la colinéarité. AUC imbriquée 0,9900, sous le SVM [1] | `max_depth` {None, 3, 5, 8} ; `min_samples_leaf` 1–8 ; `max_features` {sqrt ; 0,3 ; 0,5} ; 300 arbres | Med |
| **Gradient Boosting** | Demandé par le sujet ; interactions non linéaires, mais 455 lignes sont peu pour du boosting | `learning_rate` 0,01–0,2 (log) ; `n_estimators` 100–400 ; `max_depth` 1–3 ; `subsample` 0,6–1 | High |
| **Vote souple** (LR + SVM + RF) | Modèles aux erreurs différentes ; moins de paramètres qu'un stacking | poids {1,1,1}, {2,2,1} | Med |
| **Stacking / TabNet** | 97,8 % ± 1,0 en CV imbriquée [2], proche de notre SVM non réglé (97,5 % ± 2,0 ; protocoles différents). Complexité non justifiée. **Écarté** | — | High |
| **Réglage du seuil** (`TunedThresholdClassifierCV`) | Réduit directement les faux négatifs. Le seuil doit être choisi en CV interne ; [3] le choisit sur le test et le signale comme exploratoire | métrique F2 ; CV interne à 5 folds | Med |
| **Pondération des classes** | Suffisante pour un déséquilibre de 1,68:1 | {None, balanced} | Low |
| **SMOTE / rééchantillonnage** | Dégrade la calibration sans gain d'AUC ; déplacer le seuil donne un résultat similaire [4, 5]. **Écarté** | — | High |
| **Calibration sigmoïde** | Utile pour lire un score comme un risque. Aide Naive Bayes (Brier 0,058 → 0,042), dégrade la régression logistique (0,020 → 0,026) : à vérifier, pas à imposer [11]. Mesures préliminaires avec le réglage par défaut de scikit-learn ; valeurs finales en section 2.4 du notebook. Isotonique déconseillée sous ~1000 échantillons [6] | `method="sigmoid"`, 5 folds | Low |
| **TabPFN** | Conçu pour les petits jeux tabulaires [7] ; résultat sur WDBC non vérifié, dépendance lourde. **Perspective** | — | Med |

**Évaluation :** CV imbriquée, car le réglage peut biaiser la performance estimée [8] ; test t corrigé de Nadeau-Bengio, car les folds répétés ne sont pas indépendants [9].

**Incertitude sur le test (114 lignes) :** bootstrap apparié [12] et test de McNemar exact [12, 13].

**Interprétation :** importance par permutation [14, 15] ; SHAP [16] en perspective, car il ajoute une dépendance. Les variables corrélées se partagent l'importance : on permute aussi par groupes.

**Attention :** [1] et [3] utilisent aussi un découpage 80/20 stratifié, seed 42 (42 malins / 72 bénins). Leurs résultats sur ce test sont connus et ne doivent pas guider nos choix.

**Références**
1. Raghav & Kumar, IRE Journals 10(5), 2026, doi:10.64388/ire1725569 (revue peu sélective)
2. Xia et al., Electronic Research Archive 34(6), 2026, doi:10.3934/era.2026172
3. Liakh et al., CEUR-WS vol. 4361, 2026, https://ceur-ws.org/Vol-4361/paper17.pdf
4. van den Goorbergh et al., JAMIA 29(9), 2022, doi:10.1093/jamia/ocac093
5. Carriero et al., arXiv:2404.19494, 2024 (prépublication)
6. scikit-learn, guide « Probability calibration », https://scikit-learn.org/stable/modules/calibration.html
7. Hollmann et al., Nature 637, 2025, doi:10.1038/s41586-024-08328-6 (résumé seulement)
8. Cawley & Talbot, JMLR 11, 2010, https://www.jmlr.org/papers/v11/cawley10a.html (résumé seulement)
9. Nadeau & Bengio, Machine Learning 52, 2003 (résumé seulement)
10. Dormann et al., Ecography 36(1), 2013, doi:10.1111/j.1600-0587.2012.07348.x (résumé seulement ; seuil discuté : 0,7)
11. Niculescu-Mizil & Caruana, ICML 2005, doi:10.1145/1102351.1102430 (extraits seulement)
12. Raschka, arXiv:1811.12808, 2018 (résumé seulement)
13. Dietterich, Neural Computation 10(7), 1998, doi:10.1162/089976698300017197 (résumé seulement)
14. Breiman, « Random Forests », Machine Learning 45, 2001 (non consulté)
15. Fisher, Rudin & Dominici, JMLR 20(177), 2019, arXiv:1801.01489 (résumé seulement)
16. Lundberg & Lee, NeurIPS 2017, arXiv:1705.07874 (résumé seulement)
