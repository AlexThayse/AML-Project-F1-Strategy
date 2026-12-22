"""Readable local tree rules and counterfactual changes in race units."""
from .attribution import FEATURES


def category_labels(report):
    maps = report['category_codes']
    categories = {
        4: {v: k for k, v in maps['cur_compound'].items()},
        6: dict(enumerate(['vert', 'VSC récente', 'VSC prolongée', 'SC récente', 'SC prolongée'])),
        10: {v: k for k, v in maps['driver_initials'].items()},
    }
    for i in [5, 7, 8, 9]:
        categories[i] = {0: 'non', 1: 'oui'}
    return categories


def display_value(i, value, laps, drivers, categories):
    if i in categories:
        return categories[i][int(value)]
    physical = [value * laps, 1 + value * (drivers - 1), value * (drivers - 1), value * laps][i]
    unit = ['tour', 'rang', 'places', 'tours de dégradation'][i]
    return f'{physical:.4f} ({unit})'


def decision_rules(report, laps, drivers):
    """Formal conditions use model values; translations restore race units."""
    categories = category_labels(report)
    symbols = ['s_progress', 's_position', 's_pitloss', 's_tyre_age', 's_compound',
               's_two_compounds', 's_sc', 's_ahead', 's_behind', 's_undercut', 's_driver']
    rows = []
    for rule in report['path']:
        name, op, threshold = rule['feature'], rule['operator'], rule['threshold']
        i = FEATURES.index(name)
        if i in categories:
            allowed = [label for code, label in categories[i].items()
                       if (code <= threshold) == (op == '<=')]
            condition = 'parmi ' + ', '.join(allowed)
        else:
            condition = f'{op} {display_value(i, threshold, laps, drivers, categories)}'
        rows.append(dict(formal=f'{symbols[i]} {op} {threshold:.6f}',
                         translation=f'{name} {condition}'))
    return rows


def describe_counterfactuals(report, laps, drivers):
    names = report['actions']
    categories = category_labels(report)

    lines = [f"Décision du DRQN : {names[report['oracle_action']]}",
             f"Décision de l’arbre : {names[report['tree_action']]}"]
    for cf in report['counterfactuals']:
        lines.extend(['', f"Alternative de l’arbre : {names[cf['target']]}"])
        if not cf['reachable']:
            lines.append('Aucune feuille admissible pour cette action.')
            continue
        for change in cf['changes']:
            i = FEATURES.index(change['feature'])
            lines.append(f"{change['feature']} : {display_value(i, change['before'], laps, drivers, categories)}"
                         f" → {display_value(i, change['after'], laps, drivers, categories)}")
        lines.append(f"Distance : {cf['distance']:.5f}. DRQN sur le dernier état modifié : {names[cf['oracle_action']]}.")
    return '\n'.join(lines)


def counterfactual_summary(report):
    settings, result = report['settings'], report['counterfactual_test']
    def number(value):
        return f'{value:.6f}' if value is not None else 'Non calculable (aucune solution)'
    rate = f"{100 * result['success_rate']:.2f} %" if result['success_rate'] is not None else 'Non calculable'
    return '\n'.join([
        'Contrefactuels',
        f"Course : {settings['race']} ; pilote : {settings['driver']} ; tour : {settings['lap']}",
        f"Courses de test : {result['test_races']}",
        f"Recherches : {result['attempts']}",
        f"Solutions trouvées : {result['found']}",
        f"Alternatives introuvables : {result['unreachable']}",
        f'Taux de solutions trouvées : {rate}',
        '',
        f"Variables modifiées (moyenne sur {result['found']} solutions) : {number(result['mean_changes'])}",
        f"Distance (moyenne sur {result['found']} solutions) : {number(result['mean_distance'])}",
        '',
    ])
