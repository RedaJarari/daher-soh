# Challenge de prédiction du SoH

## Objectif de la tâche qui sera évaluée sur le serveur de soumission

Prévoir l'état de santé futur d'une cellule de batterie à plusieurs horizons. À chaque origine de prévision, votre modèle reçoit les observations disponibles jusqu'à cette ligne incluse et la liste des EFC auxquels il doit prédire le SoH. Il peut s'appuyer sur les mesures de capacité déjà disponibles à cette origine.

Ce document décrit les données ainsi que les métriques qui seront utilisées sur le serveur de soumission. Notez que cette soumission n'est qu'une partie de l'évaluation. Comme tout les autres sujets, vous devez effectuer fournir votre code final le dimanche à 12h et passer une soutenance orale le dimanche à 15h. Nous avons décidé avec les ingénieurs de Daher d'ajouter cette soumission en blind afin de : 

- Tester la généralisation de votre modèle sur de nouvelles données
- Avoir une métrique commune qui nous permet de comparer les équipes avec un même critère
- Tester vos solutions afin de vérifier que les résultats que vous donnerez dans vos présentations à la finale du dimanche sont reproductibles.


## Description des données

#### À l'origine, un corpus de données publiques produit par des chercheurs universitaires

Les données correspondent à des mesures relevées via un _Battery management system_ qui permet d'obtenir l'intensité, la tension et la température avec un échantillonnage de quelques secondes pendant la durée de vie de la batterie. Par exemple, certaines données ont été collectées avec un échantillonnage de 2 secondes pendant un an. Des données de plusieurs domaines et sources sont utilisées pour ce Challenge. L'une de ces sources a été publiée et vous pouvez vous référer à la publication pour mieux comprendre la production des données et les enjeux du sujet [1].

[1] Comprehensive battery aging dataset: capacity and impedance fade measurements of a lithium-ion NMC/C-SiO cell. Nature 2024.


#### Les données fournies pour le corpus correspondent à un post-traitement et à l'ingénierie de plusieurs caractéristiques considérées intéressantes

Il est possible que les données brutes doivent être transformées pour mieux capturer l'information. Bien que la théorie de l'apprentissage profond laisse supposer qu'un modèle puisse tout apprendre des données, la spécificité du domaine (il n'existe pas de LLM sur les caractéristiques des batteries) et le faible volume des données ont poussé les équipes de Daher à construire un ensemble de caractéristiques grâce à leur connaissance technique du domaine. Ainsi, pour chaque équivalent de cycle de batterie (EFC), les ingénieurs de Daher ont généré un résumé composé de 27 caractéristiques qui capturent les dynamiques physiques que l'on espère corrélées à l'état de santé de la batterie.

Les données qui vous sont fournies correspondent donc à ces résumés.

#### Données et fichiers fournis

Vous recevez `train.parquet` avec ses cibles et le code de la baseline. Le test, ses cibles et son calendrier détaillé, c’est-à-dire les points où les prédictions seront évaluées, restent sur le serveur des examinateurs. Vous pouvez évaluer vos idées localement en réservant des cellules entières du train. Pour simuler un transfert vers un corpus inédit et évaluer vos performances de généralisation, vous pouvez exploiter l'attribut `domain_id` qui correspond au corpus dont ont été extraites les données. 


### Glossaire et définition des termes

- **Parquet** est un format de fichier tabulaire. Vous pouvez lire les données avec `pandas.read_parquet("train.parquet")`.

- **SoH**, ou *State of Health*, désigne la capacité disponible rapportée à la capacité de référence utilisée pour la cellule. Il est exprimé en pourcentage. Un SoH de 90 % correspond à 90 % de cette capacité de référence.
- **EFC**, ou *Equivalent Full Cycle*, mesure l’usage cumulé en nombre de cycles complets équivalents. C’est un nombre sans dimension. Une valeur de 120,5 correspond à un usage cumulé équivalent à 120,5 cycles complets. Les résumés visent un pas de 1 EFC. Des intervalles partiels existent. L'horizon exact d'une prévision est l'EFC cible moins l'EFC à l'origine.
- **CU**, ou *check-up*, désigne ici un essai périodique de capacité. La capacité mesurée s’exprime en ampères-heures (Ah). Le SoH calculé à partir de cette mesure s’exprime en pourcentage. Les trois colonnes CU décrivent la dernière mesure disponible à la fin du résumé. La capacité restante n'est réellement connue qu'aux CU, elle est inconnue entre deux CU (il en va donc de même pour le SoH).
- **PCHIP** est l'interpolation cubique par morceaux utilisée pour construire la cible entre deux CU successifs. Elle passe par les valeurs de SoH de référence aux CU. La cible interpolée représente une estimation entre les mesures, et l'export conserve les lignes qui disposent d'une cible valide. Comme elle utilise l'information des CU futurs, l'interpolation courante entre deux CU ne peut pas être utilisée comme donnée d'entrée causale. 

- **SoC**, ou *State of Charge*, désigne l’état de charge. Dans les colonnes du fichier, il est exprimé sous forme de fraction. Une valeur de 0,8 correspond à 80 %.

### Colonnes du fichier `train.parquet`

Chaque ligne est un résumé d’un intervalle de la vie d’une cellule. Les intervalles visent un cycle complet équivalent, avec des intervalles partiels possibles. 

| Colonne | Signification |
|---|---|
| `cell_id` | Identifiant pseudonymisé de la cellule |
| `domain_id` | Identifiant opaque du corpus, utile pour constituer des groupes de validation |
| `point_index` | Position dans la série fusionnée avant filtrage PCHIP. Des sauts sont possibles |
| `soh_pct` | Cible de SoH interpolée, en pourcentage (%) |
| `EFC` | Usage cumulé à la fin du résumé, exprimé en nombre de cycles complets équivalents |
| `age_days` | Âge calendaire cumulé, en jours |
| `delta_EFC` | Nombre de cycles complets équivalents ajoutés pendant le résumé |
| `duration_hours` | Durée du résumé, en heures |
| `v_mean`, `v_std` | Moyenne et écart-type de la tension, en volts (V) |
| `i_mean`, `i_std`, `i_rms` | Moyenne, écart-type et valeur efficace du courant, en ampères (A) |
| `t_mean`, `t_min`, `t_max` | Moyenne, minimum et maximum de température, en degrés Celsius (°C) |
| `t_delta` | Variation de température sur le résumé, en degrés Celsius (°C) |
| `soc_mean`, `soc_std`, `soc_delta` | Moyenne, écart-type et variation de l'état de charge, exprimés en fraction |
| `rest_fraction` | Fraction du résumé passée au repos |
| `charge_Ah`, `discharge_Ah` | Quantités de charge et de décharge du résumé, en ampères-heures (Ah) |
| `max_rest_hours` | Durée maximale de repos représentée dans le résumé, en heures |
| `high_soc_hours_cumulative` | Durée cumulée à état de charge élevé, en heures |
| `hot_hours_cumulative`, `cold_hours_cumulative` | Durées cumulées en conditions chaudes et froides, en heures |
| `high_c_rate_hours_cumulative` | Durée cumulée à courant élevé rapporté à la capacité, en heures |
| `has_cu` | Au moins un CU est disponible à la fin de ce résumé |
| `soh_last_cu` | SoH au dernier CU accessible, en pourcentage (%) |
| `EFC_last_cu` | Nombre de cycles complets équivalents au dernier CU accessible |

Les 27 caractéristiques vont de `EFC` à `EFC_last_cu` dans ce tableau. Avant le premier CU, `soh_last_cu` et `EFC_last_cu` sont manquants car aucune mesure de capacité n’est encore disponible. Prévoyez leur traitement dans le modèle. À l'inférence, le tableau d'historique comporte les 27 caractéristiques. Les métadonnées et `soh_pct` restent sur le serveur.

## Soumettre un modèle

#### Envoyer votre soumission

Entraînez votre modèle sur le `train.parquet` public avant votre soumission. Remettez un dossier avec `submission.py` et `requirements.txt` à sa racine, ainsi que les fichiers utilisés par votre modèle. Ce code doit pouvoir fonctionner de manière autonome sur le serveur GPU utilisé pour l'évaluation. Il peut s'agir de plusieurs fichiers de poids ou de modules Python auxiliaires. Chargez ces fichiers à partir du dossier de `submission.py`.

Dans `requirements.txt`, indiquez une dépendance d'inférence par ligne, idéalement avec la version validée. Le fichier peut être vide si votre modèle n'a aucune dépendance externe. Choisissez des versions disponibles sous forme de paquets binaires pour le système et la version de Python des examinateurs. Le mode d'évaluation local installe automatiquement les dépendances déclarées avant de charger le modèle.

Dans le répertoire `submissions/` les sous-répertoire `gru_simple`  et `mean_rate` vous donnent deux exemples de soumissions valides, et sont détaillés dans la section suivante.


Les créneaux envisagés sont le samedi à 20 h et le dimanche à 9 h, avec un modèle par soumission, et chaque équipe soumet une seule soumission sur chaque créneau. Les résultats vous seront renvoyés par mail après l’évaluation. Vous devrez envoyer votre lien de téléchargement ou le lien de votre repo github à cloner à l'adresse paul.gay@univ-pau.fr avec l'objet "Soumission DC DAHER- NOM ÉQUIPE"


Voici les caractéristiques du serveur utilisé pour l'évaluation : 

- Deux cartes NVIDIA L40S avec 46Gb de RAM
- 31 coeurs CPU totalisant 252Gb de RAM

#### Interface du modèle

```python
def load_model():
    # Charger les fichiers nécessaires et retourner le modèle prêt à prédire.
    ...

def predict(model, history_df, target_efc):
    # Retourner un tableau 1D, un SoH en % par cible dans le même ordre.
    ...
```

`load_model()` est appelé une fois. Le worker reçoit le code et les poids, puis les requêtes de prédiction. L'objet chargé doit accepter `copy.deepcopy`, car le worker en crée une copie au début de chaque cellule. Les variables globales persistent entre les cellules. Gardez l'état de prédiction propre à une cellule dans l'objet modèle.

Dans `predict`, les lignes de `history_df` sont classées par ordre chronologique et la dernière ligne définit l'origine. `target_efc` contient les EFC cibles absolus. Retournez des valeurs finies et exprimez 90 % par le nombre `90.0`. Les fichiers auxiliaires peuvent être localisés par rapport à `Path(__file__).resolve().parent`.

Les exemples séparent l'entraînement du dépôt. `train_mean_rate.py` écrit le taux moyen dans `submissions/mean_rate/weights.json`. `train_gru_simple.py` écrit les poids du GRU et ses statistiques de normalisation dans `submissions/gru_simple/weights.pt`. Chaque dossier contient déjà son `submission.py`. Pour vérifier votre interface localement, appelez `load_model()` puis `predict` sur un historique issu de votre validation.

Les examinateurs lancent l'évaluation à partir du dossier soumis en utilisant le script `evaluate_submissions.py`. Pour vérifier votre dépôt avant de le remettre, vous pouvez utiliser le même script avec votre propre jeu de validation que vous aurez extrait de vos données d'entraînement, avec le même contrat `load_model()` et `predict()`.

## Note de soumission

Joignez une courte documentation dans le format de votre choix, par exemple Markdown, PDF ou HTML. Expliquez votre méthode, les étapes d’entraînement, le rôle des principaux fichiers et les résultats de validation. Incluez les instructions utiles pour comprendre et exécuter le modèle.

Vous pouvez aussi présenter toute analyse complémentaire que vous jugez utile pour la prévision du vieillissement des batteries ou pour les usages du challenge. L’effet de la quantité de données d’entraînement, la fréquence des CU disponibles et l’explicabilité des prévisions sont quelques exemples. Expliquez la question étudiée, votre protocole et ce que vos résultats permettent de conclure.

En bonus, vous pouvez proposer une interface visuelle pour explorer les prévisions de votre modèle, par exemple en choisissant une cellule et une origine de prévision, puis en visualisant le SoH prévu aux différents horizons.

## Score

En mode local, le délai maximal de l'exécution de votre programme par défaut est d'une heure pour chacune de ces étapes : création de l'environnement Python, installation des dépendances et évaluation. L'heure d'évaluation comprend le chargement des poids, les prédictions et le calcul du score. Si une étape dépasse son délai, la tentative échoue. Les examinateurs pourront modifier cette limite avec `--timeout`.

Par défaut, le code d’évaluation lance une prévision toutes les 8 lignes. À chaque origine, il demande les prédictions à 8, 16, 24 lignes après l’origine, et ainsi de suite jusqu’à la fin de la série. Il garde les cibles dont l’EFC dépasse celui de l’origine.

Le score compare les prédictions au SoH interpolé par PCHIP, y compris entre deux CU. Cela permet d’évaluer davantage de points et d’horizons qu’avec les seuls CU. L’interpolation passe par les valeurs de référence et préserve leur forme locale. Elle donne une trajectoire plausible entre les essais, avec l’incertitude liée à l’absence de mesure directe entre deux CU. À l’origine, le modèle reçoit le dernier CU disponible. Le SoH interpolé reste côté examinateurs pour calculer le score.

Le score est la **MAE de SoH futur macro cellule**, en points de pourcentage.

$$
\mathrm{MAE}_{\mathrm{macro}} = \frac{1}{N}\sum_{c=1}^{N}\frac{1}{|P_c|}\sum_{(o,t)\in P_c}\left|\widehat{s}_{c,o,t}-s_{c,t}\right|.
$$

- $N$ est le nombre de cellules évaluées.
- $P_c$ est l’ensemble des paires origine $o$ et cible $t$ évaluées pour la cellule $c$.
- $\widehat{s}_{c,o,t}$ est le SoH prédit à la cible $t$ depuis l’origine $o$.
- $s_{c,t}$ est le SoH de référence interpolé à cette cible.

Le serveur moyenne les erreurs absolues sur les paires de chaque cellule puis donne le même poids à chaque cellule. Un score plus faible est meilleur. Le serveur mesure aussi le temps de réponse cumulé des appels de prédiction, hors entraînement.

Voici un exemple Python sur trois prédictions fictives. Chaque ligne représente une paire origine-cible de validation. Les deux dernières colonnes contiennent le SoH de référence et le SoH prédit, tous deux en pourcentage.

```python
import pandas as pd

predictions = pd.DataFrame(
    [
        ("A", 90, 88),
        ("A", 85, 81),
        ("B", 92, 91),
    ],
    columns=["cell_id", "soh_reference", "soh_predit"],
)
predictions["erreur_absolue"] = (
    predictions["soh_predit"] - predictions["soh_reference"]
).abs()
mae_par_cellule = predictions.groupby("cell_id")["erreur_absolue"].mean()
mae_macro = mae_par_cellule.mean()
print(f"MAE macro cellule : {mae_macro:.1f} points")  # 2.0 points
```


