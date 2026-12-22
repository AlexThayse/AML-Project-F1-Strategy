# Simulation de stratégies de course en F1

## 1. Installer le projet

Sous Linux ou WSL, ouvrez un terminal à la racine du projet, dans le dossier qui contient `requirements.txt`. Avec Python 3.12 et le module `venv` installés, exécutez ces commandes une seule fois.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

À chaque nouveau terminal, revenez à la racine du projet et activez l’environnement avec `source .venv/bin/activate`.

## 2. Simuler une course

Les deux simulations peuvent être lancées indépendamment.

| Commande | Objectif |
| --- | --- |
| `python main_racesim_basic.py` | Chercher la stratégie d’arrêts la plus rapide sur piste libre à Yas Marina en 2017. |
| `python main_racesim.py` | Simuler la course de Spielberg 2019 avec les autres pilotes pour étudier les temps au tour et les positions. |

Pour changer de course, modifiez `race_pars_file_` à la fin du script choisi avec un nom de fichier de `racesim_basic/input/parameters/` pour la simulation simplifiée ou de `racesim/input/parameters/` pour la simulation complète.

## 3. Entraîner et comparer les agents

Par défaut, les scripts utilisent Hamilton (`HAM`) à Spa en 2019 (`Spa_2019`). Pour changer de scénario, réglez `race` et `controlled_driver` au début des trois scripts avant l’entraînement.

| Commande | Objectif |
| --- | --- |
| `python main_train_rl_agent_dqn.py` | Entraîner puis évaluer un agent DQN qui choisit son action à partir de l’état courant de la course. |
| `python main_train_rl_agent_drqn.py` | Entraîner puis évaluer un agent DRQN qui tient aussi compte des tours précédents. |
| `python main_compare_dqn_drqn.py` | Comparer les retours cumulés, les positions finales et les temps de course des deux agents sur les mêmes scénarios. |

Pour comparer les agents, lancez d’abord les deux entraînements si leurs modèles `.pt` sont absents de `machine_learning_rl_training/output/`. Ce dossier contient aussi les préprocesseurs `.pkl` et les courbes d’entraînement.

Les graphiques d’évaluation se trouvent dans `Results/dqn/` et `Results/drqn/`, et le graphique comparatif dans `Results/dqn_vs_drqn/`.

## 4. Expliquer une décision du DRQN

Pour cet exemple, seul l’entraînement du DRQN sur `Spa_2019` est nécessaire. Vérifiez que `nn_reinforcement_drqn_Spa_2019.pt` et `preprocessor_reinforcement_drqn_Spa_2019.pkl` sont présents dans `machine_learning_rl_training/output/`.

```bash
python -m explainability.run --race Spa_2019 --driver HAM --lap 25
```

Cette commande explique la décision prise au tour 25 avec les contributions TimeSHAP, les règles de l’arbre VIPER et les changements qui pourraient modifier la décision.

Consultez les graphiques et les résumés dans `Results/explainability/Spa_2019_HAM_lap25/`. Pour choisir un autre tour, modifiez `--lap`. Pour afficher toutes les options, lancez `python -m explainability.run --help`.
