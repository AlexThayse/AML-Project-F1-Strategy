"""VIPER figures and tables."""
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from .reading import decision_rules


def agreement_axis(ax, values, baseline=None):
    values = list(values)
    if baseline is not None:
        values.append(baseline)
    margin = max(0.002, 0.15 * max(max(values) - min(values), 0.01))
    ax.set_ylim(max(0, min(values) - margin), min(1, max(values) + margin))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.set_ylabel('Accord (%)')
    if baseline is not None:
        label = f'Toujours rester (test : {100 * baseline:.2f} %)'
        ax.axhline(baseline, color='#64748B', linestyle='--', linewidth=1.2, label=label)
    ax.grid(axis='y', alpha=0.2)
    ax.legend()


def export_results(output, log, depths, report, laps, drivers):
    # Replace the former combined figure and its single-curve export on reruns.
    for name in ('explanations.png', 'viper_iterations.csv', 'decision.txt', 'tree.pkl'):
        (output / name).unlink(missing_ok=True)
    labels = report['actions']
    matrix = np.asarray(report['test']['confusion'])
    baseline = float(matrix[0].sum() / matrix.sum())

    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    for key, label in [('train_accuracy', 'Apprentissage'), ('test_accuracy', 'Test')]:
        ax.plot([row['iteration'] for row in log], [row[key] for row in log], label=label)
    ax.set(xlabel='Itération VIPER', title='Accord de l’arbre avec le DRQN')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    agreement_axis(ax, [row[key] for row in log for key in ('train_accuracy', 'test_accuracy')])
    fig.savefig(output / 'learning_curves.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    ax.plot([row['depth'] for row in depths], [row['test_accuracy'] for row in depths], marker='o')
    ax.set(xlabel='Profondeur maximale de l’arbre',
           xticks=[row['depth'] for row in depths], title='Accord selon la profondeur de l’arbre')
    agreement_axis(ax, [row['test_accuracy'] for row in depths], baseline)
    fig.savefig(output / 'depth_accuracy.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, max(2.4, 0.4 * len(labels) + 1)), layout='constrained')
    ax.axis('off')
    ax.set_title('Matrice de confusion\nLignes : DRQN ; colonnes : arbre')
    table = ax.table(cellText=matrix, rowLabels=labels, colLabels=labels, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.8)
    fig.savefig(output / 'confusion_matrix.png', dpi=180)
    plt.close(fig)

    rules = decision_rules(report, laps, drivers)
    rows = [[row['formal'], row['translation']] for row in rules]
    if not rows:
        rows = [['Aucune condition', 'L’arbre ne contient qu’une feuille']]
    # Wrap long categorical alternatives without changing the displayed rule.
    from textwrap import fill
    rows = [[fill(formal, 45), fill(translation, 65)] for formal, translation in rows]
    heights = [max(cell.count('\n') + 1 for cell in row) for row in rows]
    fig, ax = plt.subplots(figsize=(13, max(1.6, 0.8 + 0.38 * (1 + sum(heights)))), layout='constrained')
    ax.axis('off')
    settings = report['settings']
    action = report['actions'][report['tree_action']]
    ax.set_title(f"{settings['race']}, {settings['driver']}, tour {settings['lap']} : {action}")
    table = ax.table(cellText=rows,
                     colLabels=['Définition formelle (valeurs du modèle)', 'Traduction en unités de course'],
                     colWidths=[0.4, 0.6], loc='center', cellLoc='left')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    unit_height = 0.85 / (1 + sum(heights))
    for (row, column), cell in table.get_celld().items():
        cell.set_height(unit_height * (1 if row == 0 else heights[row - 1]))
    fig.savefig(output / 'decision_path.png', dpi=180)
    plt.close(fig)

    result = report['test']
    lines = ['VIPER',
             f"Course : {settings['race']} ; pilote : {settings['driver']} ; tour : {settings['lap']}",
             f"Itérations : {len(log)} ; meilleure itération sur validation : {report['best_iteration']}",
             f"Profondeur maximale de l’arbre retenu : {settings['depth']}",
             f"Courses de test : {result['test_races']} ; décisions : {result['decisions']}", '',
             f"Accuracy : {result['accuracy']:.6f}",
             f"F1 pondéré par le nombre d’exemples : {result['weighted_f1']:.6f}",
             f"Macro-F1 : {result['macro_f1']:.6f}", '', 'F1 par action :']
    lines.extend(f'{label} : {value:.6f}' for label, value in zip(labels, result['f1_by_action']))
    (output / 'viper_summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
