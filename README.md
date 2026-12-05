# Credit risk modeling


---

# 1. Project Information

- **Project Title:** Credit risk modeling
- **Group Name:** FMGR x GFF
- **Group Members:**  
  - Student 1 – Lino Lucas
  - Student 2 – Quentin Abherve Gueguen  
  - Student 3 – Marc Fabrègue
  - Student 4 – Melina Placide
  - Student 5 – Gabin Botrel
  - Student 6 – Antonin Lozach

- **Course Name:** Introduction to machine learning
- **Instructor:** Nicolas De Roux & Mohamed EL FAKIR
- **Submission Date:** [Insert date]

---

# 2. Project Description

Notre projet porte sur le risque de crédit : peut-on prédire le défaut de paiement d'un client d'une carte de crédit ? Nous utilisons le jeu de données Default of Credit Card Clients de l'UCI. Il décrit 30 000 clients d'une banque taïwanaise en 2005. Pour chaque client, on dispose du plafond de crédit, d'informations démographiques (sexe, âge, niveau d'études et situation familiale) ainsi que de six mois d'historique : retards de paiement, montants facturés et montants remboursés.

Le contexte est important : au milieu des années 2000, Taïwan a connu une crise des cartes de crédit. Les banques avaient distribué beaucoup de crédit sans vérifier assez la solvabilité des clients, et les impayés ont explosé. Le sujet nous intéresse parce que c'est un cas concret où une mauvaise décision coûte vite très cher, notamment avec l'augmentation significative de l'utilisation des cartes de crédit. Il pose aussi un vrai défi de machine learning : seuls 22 % des clients environ font défaut, donc les classes sont déséquilibrées. Un modèle qui prédit « pas de défaut » pour tout le monde aurait 78 % de bonnes réponses tout en étant inutile.

Plusieurs acteurs profiteraient d'une bonne solution :

- Les banques, qui pourraient repérer plus tôt les clients à risque, ajuster les plafonds et réduire leurs pertes.
- Les régulateurs, pour qui la maîtrise du risque de crédit compte pour la stabilité financière.
- Les clients eux-mêmes, qui pourraient être contactés avant de se retrouver surendettés.

---

# 3. Project Goal

Il s'agit d'un problème de classification binaire : à partir des caractéristiques du client et de son historique sur six mois, prédire s'il fera défaut le mois suivant (1 = défaut, 0 = pas de défaut). Le modèle doit aussi donner une probabilité de défaut, pour que la banque puisse classer ses clients du moins risqué au plus risqué.

Pour y arriver, nous partirons d'un modèle simple de référence, la régression logistique. Nous le comparerons ensuite à trois modèles plus flexibles : les K plus proches voisins (KNN), un random forest et un petit réseau de neurones (MLP). Pour gérer le déséquilibre des classes, nous testerons la pondération des classes et l'ajustement du seuil de décision.

Une solution réussie, c'est :

- De bonnes performances sur les bonnes métriques. On regardera l'AUC, le F1-score et la matrice de confusion plutôt que l'accuracy, et surtout un bon recall sur les défauts : rater un client qui fera défaut coûte plus cher à la banque qu'une fausse alerte.
- Des probabilités de défaut réalistes, que la banque peut utiliser directement (score de Brier, calibration).
- Une nette amélioration par rapport à la régression logistique.
- Un modèle interprétable. Grâce à l'importance des variables et à SHAP, on veut pouvoir expliquer quelles variables pèsent le plus dans le risque. On s'attend à ce que les retards de paiement récents et le taux d'utilisation du crédit ressortent en premier.

---

# 4. Task Definition

Le projet est un problème d'apprentissage supervisé : pour chaque client, on connaît son profil, ses 6 derniers mois de comportement de paiement et ce qui s'est passé ensuite (défaut ou non). Le modèle apprend à relier les deux pour prédire le risque de nouveaux clients.

- **Task Type :** classification binaire supervisée, sur des données déséquilibrées (77,9 % de non-défauts, 22,1 % de défauts).

- **Input Variables :** 23 variables explicatives décrivant chaque client (30 000 clients) :
  - *Profil* : `LIMIT_BAL` (plafond de crédit), `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`
  - *Historique de retard* : `PAY_1` à `PAY_6` (statut de paiement d'avril à septembre 2005)
  - *Montants facturés* : `BILL_AMT1` à `BILL_AMT6`
  - *Montants remboursés* : `PAY_AMT1` à `PAY_AMT6`


- **Target Variable :** `default payment next month` 
  - `1` = le client fait défaut sur son paiement du mois suivant (octobre 2005)
  - `0` = le client paie normalement
  - **Sortie du modèle :** une probabilité de défaut (PD) entre 0 et 1, transformée en décision (défaut / pas défaut) à l'aide d'un seuil : d'abord 0,5, puis le seuil qui maximise le F1.

- **Evaluation Metric(s) :**
  - **ROC-AUC** *(métrique principale)* : mesure la capacité du modèle à classer les clients du plus risqué au moins risqué, sans dépendre du seuil. Adaptée aux données déséquilibrées (0,5 = hasard, 1 = parfait).
  - **F1-score de la classe « défaut »** : moyenne harmonique de la précision (part des alertes qui sont de vrais défauts) et du recall (part des défauts détectés). Elle évalue le modèle au seuil retenu.
  - **Matrice de confusion** : montre concrètement les deux types d'erreur, les défauts manqués (FN) qui sont des pertes pour la banque et les fausses alertes (FP) qui sont de bons clients refusés, donc manque à gagner.
  - **Qualité des probabilités** : score de Brier (écart quadratique moyen entre la probabilité prédite et le résultat réel : 0 = parfait, environ 0,172 pour un modèle naïf qui prédit 22 % pour tout le monde) et courbe de calibration (les probabilités prédites correspondent-elles aux taux de défaut observés ?). Une banque utilise la probabilité elle-même, pas seulement la décision.

- **Non sélection de l'accuracy** : Un modèle qui prédit toujours « pas de défaut » obtient 77,9 % d'accuracy sans détecter un seul défaut. Elle n'est donc pas utile, voire trompeuse sur ce problème.

**Référence à battre :** la régression logistique (avec pondération des classes et seuil optimisé) obtient une ROC-AUC de 0,76 et un F1 de 0,526 sur le jeu de test. Le KNN, le random forest et le réseau de neurones devront faire mieux.


---

# 5. Dataset Description

## Dataset Overview

- **Number of samples :** 30 000 clients (29 965 après suppression des doublons)
- **Number of features :** 23 variables explicatives, 1 identifiant (`ID`) et 1 variable cible
- **Target variable :** `default payment next month`
- **Data source :** [UCI Machine Learning Repository – Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (Yeh & Lien, 2009)
- **Contexte :** clients d'une banque taïwanaise, observés d'avril à septembre 2005. Les montants sont en dollars taïwanais (NT$).

## Feature Description

Les 23 variables explicatives se répartissent en 4 familles.

### 1. Profil du client (5 variables)

| Variable | Description | Valeurs | Type |
|------|------|------|------|
| `LIMIT_BAL` | Plafond de crédit accordé au client (crédit individuel + crédit familial complémentaire) | 10 000 à 1 000 000 NT$ (médiane : 140 000) | Numérique |
| `SEX` | Genre | 1 = homme (39,6 %), 2 = femme (60,4 %) | Catégorielle |
| `EDUCATION` | Niveau d'études | 1 = master / doctorat, 2 = licence, 3 = lycée, 4 = autres ; 0, 5, 6 = non documentés | Catégorielle |
| `MARRIAGE` | Situation familiale | 1 = marié, 2 = célibataire, 3 = autres ; 0 = non documenté | Catégorielle |
| `AGE` | Âge du client | 21 à 79 ans (médiane : 34) | Numérique |

### 2. Historique de remboursement (6 variables)

`PAY_1` à `PAY_6` indiquent, pour les 6 derniers mois, si le client a payé à temps ou avec combien de mois de retard.

| Variable | Mois concerné |
|------|------|
| `PAY_1` *(appelée `PAY_0` dans le fichier d'origine)* | Septembre 2005 |
| `PAY_2` | Août 2005 |
| `PAY_3` | Juillet 2005 |
| `PAY_4` | Juin 2005 |
| `PAY_5` | Mai 2005 |
| `PAY_6` | Avril 2005 |

| Code | Signification |
|------|------|
| -2 | Aucune consommation sur le mois |
| -1 | Facture payée intégralement |
| 0 | Paiement minimum effectué (crédit renouvelable, sans retard) |
| 1 à 8 | Retard de paiement de 1 à 8 mois (9 = 9 mois ou plus) |

### 3. Montants des relevés (6 variables)

| Variable | Description | Valeurs (sept. 2005) | Type |
|------|------|------|------|
| `BILL_AMT1` … `BILL_AMT6` | Montant du relevé de carte de crédit, de septembre 2005 (`BILL_AMT1`) à avril 2005 (`BILL_AMT6`) | −165 580 à 964 511 NT$ (médiane : 22 382) | Numérique |

### 4. Montants remboursés (6 variables)

| Variable | Description | Valeurs (sept. 2005) | Type |
|------|------|------|------|
| `PAY_AMT1` … `PAY_AMT6` | Montant remboursé par le client, de septembre 2005 (`PAY_AMT1`) à avril 2005 (`PAY_AMT6`) | 0 à 873 552 NT$ (médiane : 2 100) | Numérique |

## Target Variable

- **Nom :** `default payment next month` (renommée `DEFAULT` dans le code)
- **Signification :** le client a-t-il fait défaut sur son paiement d'octobre 2005 ?
- **Valeurs :**
  - `0` = pas de défaut : 23 364 clients (77,9 %)
  - `1` = défaut : 6 636 clients (22,1 %)

Le modèle ne prédit pas seulement 0 ou 1 : il estime une probabilité de défaut transformée ensuite en décision à l'aide d'un seuil.

## Data Types

| Type | Nombre | Variables | Traitement prévu |
|------|------|------|------|
| Numériques continues | 14 | `LIMIT_BAL`, `AGE`, `BILL_AMT1–6`, `PAY_AMT1–6` | Log pour `LIMIT_BAL` et les `PAY_AMT` + standardisation (pour la LR, le KNN et le MLP) |
| Catégorielles nominales | 3 | `SEX`, `EDUCATION`, `MARRIAGE` | One-hot encoding (les codes sont des étiquettes, pas des grandeurs) |
| Ordinales | 6 | `PAY_1–6` | Conservées telles quelles (l'ordre a un sens) |
| Binaire (cible) | 1 | `default payment next month` | — |

**Structure temporelle :** les blocs `PAY`, `BILL_AMT` et `PAY_AMT` décrivent les **6 mêmes mois** pour chaque client. On n'a pas une vraie série temporelle, mais on peut en tirer des indicateurs de tendance (nombre de mois en retard, évolution du solde).

## Data Distribution   

- **Classes déséquilibrées :** 22,1 % de défauts. Un modèle qui prédit toujours « pas de défaut » atteindrait 77,9 % d'accuracy sans détecter un seul défaut.
- **Montants très asymétriques :** la plupart des clients ont des montants modestes et quelques-uns des montants très élevés. Par exemple, `PAY_AMT1` a une médiane de 2 100 NT$ mais un maximum de 873 552 NT$ (asymétrie de 14,7).
- **L'historique de retard est la variable la plus prédictive :**
  - le taux de défaut passe de **13 %** pour un client qui paie le minimum (`PAY_1` = 0) à **34 %** avec 1 mois de retard et **69 %** avec 2 mois ;
  - `PAY_1` est la variable la plus corrélée à la cible (+0,32), et l'effet diminue pour les mois plus anciens (+0,19 pour `PAY_6`).
- **Un plafond élevé est associé à moins de défauts** (corrélation −0,15) : la banque accorde plus aux clients qu'elle juge solvables.
- **Variables peu prédictives seules :** `AGE`, `SEX`, `EDUCATION`, `MARRIAGE` et les `BILL_AMT` ont des corrélations inférieures à 0,05 en valeur absolue avec la cible.
- **Forte corrélation entre variables :** les `BILL_AMT` de deux mois consécutifs sont corrélés à 0,95. Cette redondance gêne l'interprétation de la régression logistique.

## Data Quality

| Point vérifié | Constat | Décision (section 6) |
|------|------|------|
| Valeurs manquantes | Aucune | — |
| Doublons | 35 lignes identiques (avec des `ID` différents) | Supprimées |
| Codes non documentés | `EDUCATION` = 0, 5, 6 (345 clients) ; `MARRIAGE` = 0 (54 clients) | Regroupés dans « autres » |
| Codes -2 et 0 de `PAY_x` | Absents de la documentation officielle, mais expliqués ensuite par l'auteur du dataset | Conservés |
| Montants négatifs | 1 930 clients ont au moins un `BILL_AMT` négatif | Conservés : ce sont des soldes créditeurs, pas des erreurs |
| Valeurs extrêmes | Montants élevés mais plausibles au vu des plafonds | Transformés (log) plutôt que supprimés |
| Comptes inactifs | 795 clients sans aucune facture ni remboursement sur 6 mois | Conservés |



---
# 6. Data Preprocessing

Toutes les étapes sont codées dans la partie 1 du notebook [`Notebook/credit_risk_modeling.ipynb`](Notebook/credit_risk_modeling.ipynb).

## 6.1 Chargement et nettoyage

- **Lecture :** le fichier UCI a deux lignes d'en-tête, on lit les noms sur la 2ᵉ (`header=1`).
- **Renommage :** `PAY_0` → `PAY_1` (même mois que `BILL_AMT1` et `PAY_AMT1`) et la cible → `DEFAULT`.
- **Suppression de `ID` :** un numéro de client ne dit rien sur le risque.
- **Valeurs manquantes :** aucune, donc pas d'imputation.
- **Doublons :** 35 lignes supprimées (29 965 clients restants), pour qu'un même client ne soit pas à la fois dans le train et le test (fuite de données).
- **Codes non documentés :** `EDUCATION` 0, 5, 6 → 4 (« autres ») ; `MARRIAGE` 0 → 3 (« autres »). Ces catégories sont trop petites pour être bien apprises.
- **Conservés volontairement :** les codes -2 et 0 de `PAY_x` (ils ont un sens), les `BILL_AMT` négatifs (soldes créditeurs) et les valeurs extrêmes (elles restent plausibles).

## 6.2 Feature engineering

| Variable | Calcul | Ce qu'elle mesure |
|------|------|------|
| `UTIL_MEAN` | moyenne de `BILL_AMT` / `LIMIT_BAL` | utilisation moyenne du crédit |
| `PAY_RATIO` | `PAY_AMT1` / `BILL_AMT2`, borné entre 0 et 1 | part de la facture d'août remboursée en septembre |
| `N_MONTHS_LATE` | nombre de mois avec `PAY_x` > 0 | fréquence des retards |
| `MAX_DELAY` | plus grand `PAY_x` | gravité du pire retard |


## 6.3 Séparation train / test

- **80 % train (23 972 clients) / 20 % test (5 993 clients)**, `random_state=42`.
- **Split stratifié** : 22,1 % de défauts dans les deux échantillons, pour un test représentatif.
- Le test n'est utilisé qu'à la toute fin. Les hyperparamètres et le seuil de chaque modèle sont choisis par **validation croisée à 5 plis** sur le train.

## 6.4 Encodage et mise à l'échelle

1. **One-hot encoding** de `SEX`, `EDUCATION`, `MARRIAGE` : ce sont des étiquettes, pas des grandeurs.
2. **Log** (`log(1 + x)`) sur `LIMIT_BAL` et les `PAY_AMT` : ces montants sont très asymétriques (asymétrie jusqu'à 14,7). Les `BILL_AMT` pouvant être négatifs, on ne leur applique pas le log.
3. **Standardisation** (`StandardScaler`) : nécessaire pour la régression logistique, le KNN (qui repose sur des distances) et le MLP. Le random forest n'en a pas besoin : il utilise les données encodées, non standardisées.

Le scaling est ajusté sur le train uniquement, puis appliqué au test, pour éviter toute fuite de données.

## 6.5 Déséquilibre des classes

- `class_weight="balanced"` (régression logistique et random forest) : une erreur sur un défaut pèse environ 3,5 fois plus pendant l'entraînement. Le KNN n'a pas cette option et le MLP est entraîné sans pondération.
- **Ajustement du seuil de décision** pour maximiser le F1, au lieu de 0,5, pour les quatre modèles.
- Le **test n'est jamais rééquilibré** : le modèle doit être évalué sur une population réaliste (22 % de défauts).

## 6.6 Résultat

| | Avant | Après |
|------|------|------|
| Clients | 30 000 | 29 965 |
| Variables explicatives | 23 | 27 (23 + 4 construites) |
| Colonnes après one-hot encoding | — | 30 |
| Train / Test | — | 23 972 / 5 993 |

---

# 7. Modeling Approach

## Chosen Models

- **Régression logistique** : modèle linéaire simple, utilisé comme baseline. Code : modèle 1 du notebook.
- **K plus proches voisins (KNN)** : la probabilité de défaut d'un client est la part de défauts parmi ses *k* voisins les plus proches dans le train. Même prétraitement que la LR (indispensable : le KNN repose sur des distances). Code : modèle 2 du notebook.
- **Random Forest (RF)** : modèle d'ensemble combinant plusieurs arbres de décision, permettant de capturer des relations non linéaires et des interactions entre variables. Comparé à la régression logistique pour évaluer son apport prédictif. Code : modèle 3 du notebook.
- **Réseau de neurones (MLP)** : perceptron multicouche (couches de neurones avec activation ReLU), capable de capter des relations non linéaires entre les variables. Il utilise les mêmes données standardisées que la LR et le KNN. Code : modèle 4 du notebook.

Tout le code est dans un seul notebook : [`Notebook/credit_risk_modeling.ipynb`](Notebook/credit_risk_modeling.ipynb). La comparaison finale des quatre modèles est en section 17.

---

## Modeling Strategy

- Séparation train / test (80 / 20), stratifiée, identique pour les quatre modèles. Le test ne sert qu'à l'évaluation finale.
- Validation croisée à 5 plis stratifiée sur le train, avec les mêmes plis pour tous les modèles. Elle sert à choisir :
  - les hyperparamètres : nombre de voisins, distance et pondération pour le KNN (recherche sur grille) ; 8 configurations tirées au hasard parmi 96 pour le random forest (`RandomizedSearchCV`) ; architecture puis régularisation pour le MLP. La régression logistique est utilisée sans réglage, comme baseline ;
  - les variables du KNN (sélection pas à pas) ;
  - le seuil de décision de chaque modèle, celui qui maximise le F1 : 0,62 pour la LR, 0,27 pour le KNN, 0,56 pour le random forest et 0,28 pour le MLP.
- Gestion du déséquilibre : `class_weight="balanced"` pour la LR et le random forest, ajustement du seuil pour tous les modèles.
- Comparaison finale des quatre modèles sur le même jeu de test.

---

## Evaluation Metrics

- **ROC-AUC** → métrique principale, adaptée aux données déséquilibrées
- **F1-score** → moyenne harmonique de la précision et du recall
- **Matrice de confusion** → montre les défauts manqués et les fausses alertes
- **Score de Brier et courbe de calibration** → qualité des probabilités de défaut. Pour le KNN, nous utilisons aussi les deux outils du papier de Yeh & Lien (2009) : l'*area ratio* et la *Sorting Smoothing Method* ; pour le MLP, la log-loss.

L'accuracy n'est pas utilisée : prédire toujours « pas de défaut » donne 78 % sans détecter aucun défaut.

---

## Results

### Régression logistique (baseline)

- **Modèle retenu** : pondération `balanced` et seuil 0,62
- **AUC** : 0,761
- **F1** : 0,526
- **Recall** : 0,540 (716 défauts détectés sur 1 326)
- **Précision** : 0,514
- **Qualité des probabilités** : Brier 0,191. La pondération des classes gonfle les probabilités (PD moyenne 0,44 pour un taux réel de 0,22). Sans pondération, la LR donne des probabilités réalistes (Brier 0,141).

### KNN

- **Hyperparamètres** choisis par validation croisée à 5 plis sur le train (critère : ROC-AUC) : *k* = 250, distance de Manhattan, pondération uniforme.
- **Sélection des variables** pas à pas (ajout à chaque étape de la variable qui fait le plus monter l'AUC en validation croisée), nombre de variables fixé par la règle d'un écart-type : 6 variables (`N_MONTHS_LATE`, `UTIL_MEAN`, `PAY_1`, `BILL_AMT1`, `BILL_AMT5`, `MAX_DELAY`). Elles font aussi bien que les 17 variables d'un filtre par corrélation (AUC test 0,766 contre 0,769, écart non significatif).
- **Déséquilibre géré par le seuil** (pas de `class_weight` pour le KNN) : 0,27, celui qui maximise le F1 en validation croisée.
- **AUC** : 0,766
- **F1** : 0,530
- **Recall** : 0,578 (767 défauts détectés sur 1 326)
- **Précision** : 0,489
- **Qualité des probabilités** (méthodes du papier de Yeh & Lien) : area ratio 0,532 ; régression *Sorting Smoothing Method* B = 0,959, A = 0,006, R² = 0,947 ; Brier 0,137. Les PD du KNN sont réalistes, contrairement à celles de la LR `balanced`, qui les surestime (PD moyenne 0,44 pour un taux réel de 0,22).
- **Contribution des variables** (on retire la variable, on ré-entraîne et on mesure la baisse d'AUC en validation croisée) : les retards de paiement dominent (baisse de 0,13 si on les retire tous), puis le niveau de dette (0,05). Prises une à une, `PAY_1` et `UTIL_MEAN` apportent le plus d'information propre.

### Random Forest (RF)

- **Modèle optimisé** par `RandomizedSearchCV` sur le train : 200 arbres, profondeur maximale de 15, minimum de 10 observations par feuille, `max_features="sqrt"` et `class_weight="balanced"`. Meilleure AUC moyenne en validation croisée : 0,785 (8 configurations testées).
- **Seuil de décision** : 0,56, choisi pour maximiser le F1-score sur les prédictions *out-of-fold* du train.
- **AUC test** : 0,776
- **F1-score** : 0,535
- **Recall** : 0,543 (720 défauts détectés sur 1 326)
- **Précision** : 0,527
- **Matrice de confusion** : 646 fausses alertes et 606 défauts manqués, contre respectivement 678 et 610 pour la régression logistique.
- **Qualité des probabilités** : Brier Score de 0,172 contre 0,191 pour la LR pondérée, mais les probabilités surestiment nettement le risque (PD moyenne de 0,40 pour un taux réel de 0,22). Ce Brier est presque égal à celui d'un modèle naïf qui prédit 22 % pour tout le monde (0,172) et moins bon que ceux du KNN (0,137) et du MLP (0,138). En cause : la pondération des classes, qui gonfle les probabilités. Pour les utiliser comme PD, il faudrait les recalibrer ou entraîner le modèle sans pondération.
- **Interprétabilité** : Feature Importance et SHAP identifient les retards de paiement (`MAX_DELAY`, `N_MONTHS_LATE`, `PAY_1`) comme principaux facteurs prédictifs. Les variables issues du feature engineering (`MAX_DELAY`, `N_MONTHS_LATE`, `UTIL_MEAN`) figurent parmi les plus importantes.
- **Comparaison avec la baseline** : RF améliore légèrement l'AUC (+0,015) et le F1-score (+0,009) par rapport à la LR. À leurs seuils respectifs, il produit 32 fausses alertes et 4 défauts manqués de moins. L'écart reste faible, et sans connaître le coût relatif des erreurs, on ne peut pas chiffrer le gain financier.

### Réseau de neurones (MLP)

- **Modèle retenu** : une couche cachée de 32 neurones, avec les quatre variables construites et une régularisation L2 (`alpha=0.1`). Cinq architectures ont été comparées avec et sans ces variables sur les mêmes cinq plis. AUC moyenne en validation croisée après réglage de la régularisation : 0,781.
- **Seuil de décision** : 0,28, choisi pour maximiser le F1-score sur les prédictions *out-of-fold* du train. Le MLP conserve la proportion d’origine des classes à l’entraînement.
- **AUC test** : 0,770
- **F1-score** : 0,521
- **Recall** : 0,523 (694 défauts détectés sur 1 326)
- **Précision** : 0,519
- **Matrice de confusion** : 643 fausses alertes et 632 défauts manqués, contre respectivement 678 et 610 pour la régression logistique pondérée.
- **Qualité des probabilités** : score de Brier de 0,1382 et log-loss de 0,4381, contre 0,1907 et 0,5734 pour la régression logistique pondérée. La courbe de calibration du MLP est plus proche de la diagonale.
- **Contribution des variables** : les retards de paiement sont la famille la plus informative. Retirer les six statuts mensuels (`PAY_1` à `PAY_6`), `N_MONTHS_LATE` et `MAX_DELAY` fait baisser l’AUC moyenne de 0,054 en validation croisée.
- **Comparaison avec la baseline** : le MLP améliore légèrement l’AUC (+0,009), mais son F1-score est légèrement inférieur (−0,005). À leurs seuils respectifs, il produit 35 fausses alertes de moins et manque 22 défauts de plus. À nombre d’alertes égal (1 199), il détecte 652 défauts contre 647 pour la régression logistique pondérée.

---

## Conclusion

Nous comparons la version retenue de chaque modèle, à son seuil optimisé, sur les mêmes 5 993 clients du test (taux de défaut réel : 0,221). Le détail est dans la section 17 du notebook.

| Modèle | Seuil | ROC-AUC | F1 | Précision | Recall | Défauts manqués | Fausses alertes | Brier | PD moyenne |
|---|---|---|---|---|---|---|---|---|---|
| Régression logistique (`balanced`) | 0,62 | 0,761 | 0,526 | 0,514 | 0,540 | 610 | 678 | 0,191 | 0,437 |
| KNN | 0,27 | 0,766 | 0,530 | 0,489 | **0,578** | **559** | 803 | **0,137** | **0,224** |
| Random Forest (`balanced`) | 0,56 | **0,776** | **0,535** | **0,527** | 0,543 | 606 | 646 | 0,172 | 0,397 |
| MLP | 0,28 | 0,770 | 0,521 | 0,519 | 0,523 | 632 | **643** | 0,138 | 0,212 |

*En gras : la meilleure valeur de chaque colonne. Le Brier doit être le plus bas possible et la PD moyenne la plus proche possible du taux de défaut réel (0,221).*

### Ce que montre la comparaison

- **Classer les clients (ROC-AUC)** : les quatre modèles sont proches, de 0,761 à 0,776. Les trois modèles non linéaires font un peu mieux que la régression logistique, mais le plus grand écart (+0,015 pour le random forest) est du même ordre que la variation de l'AUC d'un pli à l'autre en validation croisée (écart-type d'environ 0,008).
- **Décider avec un seuil** : les F1 vont de 0,521 à 0,535. Le random forest fait le moins d'erreurs au total : 1 252 (606 défauts manqués et 646 fausses alertes), contre 1 275 pour le MLP, 1 288 pour la régression logistique et 1 362 pour le KNN. Le KNN détecte le plus de défauts, mais il génère aussi le plus de fausses alertes.
- **Estimer une probabilité de défaut (Brier, calibration)** : c'est là que les écarts sont les plus nets. Le KNN et le MLP, entraînés sans pondération des classes, donnent des PD moyennes proches du taux réel (0,224 et 0,212) et les meilleurs scores de Brier. La régression logistique et le random forest, entraînés avec `class_weight="balanced"`, surestiment le risque (PD moyenne de 0,437 et 0,397) : leur Brier n'est pas meilleur que celui d'un modèle naïf qui prédit 22 % pour tout le monde (0,172).

### Quel modèle utiliser ?

| Usage | Modèle conseillé | Pourquoi |
|---|---|---|
| **Classification simple** : accepter ou refuser un crédit, repérer les clients à surveiller | **Random Forest** (seuil 0,56) | Meilleure AUC (0,776), meilleur F1 (0,535), meilleure précision (0,527) et moins d'erreurs au total. Ses probabilités servent à classer les clients, pas à mesurer le risque. |
| **Estimation d'une probabilité de défaut** : pertes attendues, provisions, tarification du risque | **MLP**, ou **KNN** | Probabilités réalistes : PD moyenne de 0,212 et 0,224 pour un taux réel de 0,221, Brier de 0,138 et 0,137, courbes de calibration proches de la diagonale. Le MLP classe un peu mieux les clients (AUC de 0,770 contre 0,766), le KNN est plus simple (6 variables seulement). |
| **Modèle à expliquer** : justifier une décision auprès d'un régulateur ou d'un client | **Régression logistique sans pondération** | Coefficients directement lisibles et probabilités réalistes (Brier 0,141, PD moyenne 0,220), pour une AUC à peine plus faible (0,758). |

**En résumé**, aucun modèle ne domine sur tous les critères, et l'objectif d'une nette amélioration par rapport à la régression logistique n'est pas atteint : l'essentiel de l'information vient des retards de paiement, que tous les modèles exploitent. Le choix dépend donc de l'usage : le random forest pour décider, le MLP ou le KNN pour estimer une probabilité de défaut.

Deux pistes permettraient d'aller plus loin :
- recalibrer les probabilités du random forest (par exemple avec `CalibratedClassifierCV`), pour réunir les deux usages dans un seul modèle ;
- choisir le seuil à partir du coût réel d'un défaut manqué et d'une fausse alerte, plutôt qu'en maximisant le F1.

---

# 8. Project Structure

Le projet est organisé autour du notebook `credit_risk_modeling.ipynb`. Ce dernier, présent dans le dossier `Notebook`, est constitué d'une première partie consacrée au prétraitement et à l'exploration des données, au feature engineering et à la séparation train / test. La seconde partie, quant à elle, se concentre sur l'entraînement des différents modèles avec le choix des hyperparamètres, ainsi que leurs avantages et limites respectifs.

Vous trouverez dans le dossier `data` l'Excel original des données de crédit, extraites de l'UCI Machine Learning Repository. Ce même dossier contient également la liste des bibliothèques Python utilisées dans ce projet (`requirements.txt`).

Dans le dossier `docs`, vous pourrez consulter le papier de recherche à l'origine de la base de données, écrit par I-Cheng Yeh et Che-hui Lien. Ce papier sert de référence à certaines parties du code, notamment concernant l'estimation des probabilités de défaut. Dans ce même dossier, vous accéderez au PowerPoint de notre présentation, résumant les grandes étapes du projet ainsi que les résultats principaux.

Enfin, un condensé de nos travaux est présenté dans le fichier README que vous lisez actuellement.

```
ML/
├── README.md                     présentation du projet (ce fichier)
├── PROJECT_GUIDELINES.md         consignes du projet
├── Notebook/
│   └── credit_risk_modeling.ipynb    tout le code : traitement des données (partie 1) et les 4 modèles (partie 2)
├── data/
│   ├── default of credit card clients.xls    données UCI d'origine
│   └── requirements.txt          bibliothèques Python et versions utilisées
└── docs/
    ├── The comparisons of data mining techniques … .pdf    article de Yeh & Lien (2009)
    └── presentation_example.ppt  exemple de présentation
```

---

# 9. Installation

Le notebook a été exécuté avec Python 3.13 et les versions indiquées dans `data/requirements.txt` (dont scikit-learn 1.9.1). Depuis la racine du dépôt :

```bash
pip install -r data/requirements.txt
```

Si Jupyter n'est pas installé :

```bash
pip install notebook
```

Puis ouvrir le notebook et exécuter toutes les cellules :

```bash
jupyter notebook Notebook/credit_risk_modeling.ipynb
```

- Le notebook lit les données dans `data/` avec un chemin relatif (`../data/...`) : il doit être lancé depuis le dossier `Notebook/`, ce que Jupyter fait par défaut.
- L'exécution complète prend environ 20 minutes selon l'ordinateur. Les étapes les plus longues sont la sélection des variables du KNN et les recherches d'hyperparamètres du random forest et du MLP.
- Les résultats du random forest changent selon la version de scikit-learn : il faut utiliser les versions indiquées pour retrouver exactement les chiffres du notebook.
