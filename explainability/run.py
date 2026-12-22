"""Explain a saved single-driver DRQN. Run with python -m explainability.run."""
import argparse
from pathlib import Path
import pickle
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.tree import export_text
from .reading import counterfactual_summary, describe_counterfactuals

from machine_learning.src.recurrent_q_network import load_recurrent_q_network
from machine_learning_rl_training.src.rl_environment_single_agent import RaceSimulation
from .attribution import FEATURES, SequenceScore, audit_current_features, current_features, reference_event
from .counterfactual import audit_counterfactuals, closest, domains, leaf_boxes
from .oracle import rollout
from .viper import decision_path, fit, metrics
from .viper_output import export_results as export_viper_results

ROOT = Path(__file__).resolve().parents[1]


def plot_timeshap(output, features, report):
    """Export signed current-lap attributions without changing their values."""
    from matplotlib.patches import Patch

    ordered = features.iloc[np.argsort(-features['Shapley Value'].abs().to_numpy(), kind='stable')]
    values = ordered['Shapley Value'].to_numpy()
    colors = ['#16806A' if value > 0 else '#C34F57' if value < 0 else '#8B96A5' for value in values]
    action = report['actions'][report['oracle_action']]
    settings = report['settings']
    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    ax.barh(ordered['Feature'], values, color=colors)
    ax.invert_yaxis()
    ax.axvline(0, color='#334155', linewidth=1)
    ax.set(xlabel=f'Contribution signée à Q (« {action} »)',
           title=f"TimeSHAP — {settings['race']}, {settings['driver']}, tour {settings['lap']}\n"
                 f'Action expliquée : {action}')
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=0.2)
    ax.legend(handles=[Patch(color='#16806A', label='Augmente la q-valeur'),
                       Patch(color='#C34F57', label='Diminue la q-valeur')],
              loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.savefig(output / 'timeshap.png', dpi=180)
    plt.close(fig)


def timeshap_summary(report):
    """Format the current decision scores and perturbation MAE."""
    settings, result = report['settings'], report['timeshap']
    action = report['actions'][report['oracle_action']]
    relative_mae = (f"{result['mae_over_q_std']:.6f}" if result['mae_over_q_std'] is not None
                    else 'Non calculable (scores constants)')
    return '\n'.join([
        'TimeSHAP',
        f"Course : {settings['race']} ; pilote : {settings['driver']} ; tour : {settings['lap']}",
        f"Action expliquée : {action} (code {report['oracle_action']})",
        '',
        f"Score Q réel : {result['q_value']:.6f}",
        f"Score Q de référence (tour actuel) : {result['current_reference_q']:.6f}",
        '',
        f"MAE du test de perturbations : {result['perturbation_mae']:.6f}",
        f"Nombre de décisions évaluées : {result['benchmark_decisions']}",
        f"Scores Q du DRQN sur les observations modifiées : min {result['benchmark_q_min']:.6f} ; max {result['benchmark_q_max']:.6f}",
        f"Écart-type de ces scores : {result['benchmark_q_std']:.6f}",
        f"Rapport MAE / écart-type de ces scores : {relative_mae}",
        '',
    ])


def run(args):
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    folder = ROOT / 'machine_learning_rl_training/output'
    model = args.model or folder / f'nn_reinforcement_drqn_{args.race}.pt'
    prep = args.preprocessor or folder / f'preprocessor_reinforcement_drqn_{args.race}.pkl'
    network = load_recurrent_q_network(model)
    with prep.open('rb') as stream:
        processor = pickle.load(stream)
    env = RaceSimulation(f'pars_{args.race}.ini', 'pars_mcs.ini', controlled_driver=args.driver)
    if (env.observation_spec().shape != (network.observation_size,) or
            network.no_actions != len(env.available_compounds) + 1 or
            env.cat_preprocessor.cat_dict != processor.cat_dict or
            any(not np.array_equal(processor.col_info[i]['bins'], env.cat_preprocessor.col_info[i]['bins'])
                for i in range(7))):
        raise ValueError('Checkpoint et préprocesseur incompatibles avec la course.')
    score = SequenceScore(network, processor, action=0)
    train_rng, sampling, val_rng, test_rng, bg_rng, audit_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(6)]
    local = rollout(env, score, args.seed, until=args.lap)
    score.action = int(local.labels[-1])
    history = local.states
    q_value = float(score(history[None])[0, 0])
    np.testing.assert_allclose(q_value, local.q[-1, score.action], atol=1e-5)
    background = [rollout(env, score, s, until=args.lap).states
                  for s in bg_rng.integers(2**32, size=args.background_races)]
    reference = reference_event(background)
    current, baseline, residual = current_features(score, history, reference, args.samples, args.seed)
    if not np.isfinite([q_value, baseline, residual]).all():
        raise RuntimeError('TimeSHAP a produit des valeurs non finies.')
    validation = [rollout(env, score, s) for s in val_rng.integers(2**32, size=args.validation_races)]
    test = [rollout(env, score, s) for s in test_rng.integers(2**32, size=args.test_races)]
    tree, log, depth_log = fit(env, score, train_rng, sampling, args.iterations, args.races_per_iteration,
                               args.depth, validation, test, args.max_study_depth)
    errors, audit_scores = audit_current_features(network, processor, test, reference, args.samples, audit_rng)
    mae, q_std = float(np.mean(errors)), float(np.std(audit_scores))
    boxes, grids = list(leaf_boxes(tree)), domains(env)
    labels = ['Rester'] + list(env.available_compounds)
    student = int(tree.predict(history[-1:])[0])
    alternatives = []
    for action in range(len(labels)):
        if action == student:
            continue
        cf = closest(tree, boxes, history[-1], action, grids)
        if cf is None:
            alternatives.append(dict(target=action, reachable=False))
            continue
        perturbed = history.copy()
        perturbed[-1] = cf['state']
        with torch.inference_mode():
            q, _ = network(torch.from_numpy(score.encode(perturbed[None])))
        cf.update(reachable=True, oracle_action=int(q[0, -1].argmax()))
        alternatives.append(cf)

    counterfactual_test = audit_counterfactuals(tree, boxes, grids, test, len(labels), audit_rng)

    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / f'{args.race}_{args.driver}_lap{args.lap}'
    output.mkdir(exist_ok=True)
    timeshap_output = output / 'timeshap'
    viper_output = output / 'viper'
    counterfactual_output = output / 'contrefactuels'
    for folder in (timeshap_output, viper_output, counterfactual_output):
        folder.mkdir(exist_ok=True)
    report = dict(settings=dict(race=args.race, driver=args.driver, lap=args.lap, depth=args.depth),
                  actions=labels, category_codes=processor.cat_dict,
                  oracle_action=score.action, tree_action=student,
                  timeshap=dict(q_value=q_value, current_reference_q=baseline,
                                perturbation_mae=mae,
                                benchmark_decisions=len(errors),
                                benchmark_q_min=float(np.min(audit_scores)),
                                benchmark_q_max=float(np.max(audit_scores)),
                                benchmark_q_std=q_std,
                                mae_over_q_std=mae / q_std if q_std > 0 else None),
                  best_iteration=max(log, key=lambda x: x['validation_accuracy'])['iteration'],
                  test=metrics(tree, test, len(labels)), path=decision_path(tree, history[-1]),
                  counterfactuals=alternatives, counterfactual_test=counterfactual_test)
    for name in ('current_features.csv', 'timeshap_audit.csv'):
        (timeshap_output / name).unlink(missing_ok=True)
    (counterfactual_output / 'counterfactual_audit.csv').unlink(missing_ok=True)
    (counterfactual_output / 'counterfactual_summary.txt').write_text(
        counterfactual_summary(report), encoding='utf-8')
    for name in ('history.csv', 'summary.json'):
        (output / name).unlink(missing_ok=True)
    (viper_output / 'tree.txt').write_text(export_text(tree, feature_names=FEATURES, max_depth=tree.get_depth(),
                                                 decimals=6), encoding='utf-8')
    laps, drivers = env.race.race_pars['tot_no_laps'], env.race.no_drivers
    (counterfactual_output / 'decision.txt').write_text(
        'Arbre utilisé : ../viper/tree.txt\n'
        'Règles de la décision initiale : ../viper/decision_path.png\n\n'
        + describe_counterfactuals(report, laps, drivers), encoding='utf-8')
    (timeshap_output / 'timeshap_summary.txt').write_text(timeshap_summary(report), encoding='utf-8')
    plot_timeshap(timeshap_output, current, report)
    export_viper_results(viper_output, log, depth_log, report, laps, drivers)
    print(output, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--race', default='Spa_2019')
    parser.add_argument('--driver', default='HAM')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--preprocessor', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=ROOT / 'Results' / 'explainability')
    for name, default in [('lap', 10), ('samples', 512), ('iterations', 50), ('races-per-iteration', 2),
                          ('depth', 5), ('max-study-depth', 20), ('background-races', 3),
                          ('validation-races', 10), ('test-races', 100)]:
        parser.add_argument('--' + name, type=int, default=default)
    args = parser.parse_args()
    if any(v < 1 for k, v in vars(args).items() if isinstance(v, int) and k != 'seed') or not 0 <= args.seed < 2**32:
        parser.error('Paramètres entiers positifs et graine entre 0 et 2**32 - 1 attendus.')
    if args.samples < 2:
        parser.error('--samples doit être au moins égal à 2.')
    run(args)


if __name__ == '__main__':
    main()
