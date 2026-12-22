"""Q-weighted dataset aggregation and held-out oracle imitation metrics."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.tree import DecisionTreeClassifier

from .attribution import FEATURES
from .oracle import rollout


def examples(trajectories):
    return np.concatenate([r.states for r in trajectories]), np.concatenate([r.q for r in trajectories])


def fit(env, score, seed_rng, sampling_rng, iterations, races, depth, validation, test, max_study_depth=20):
    valid_x, valid_q = examples(validation)
    valid_y = valid_q.argmax(axis=1)
    test_x, test_q = examples(test)
    test_y = test_q.argmax(axis=1)
    dataset, log = [], []
    student = best = None
    best_accuracy = -1
    for i in range(iterations):
        for seed in seed_rng.integers(2**32, size=races):
            dataset.append(rollout(env, score, seed, tree=student))
        x, q = examples(dataset)
        # VIPER's state importance is the worst cost of disagreeing with the oracle.
        weights = np.ptp(q, axis=1)
        p = weights / weights.sum() if weights.sum() > 0 else None
        sample = sampling_rng.choice(len(x), len(x), replace=True, p=p)
        student = DecisionTreeClassifier(max_depth=depth, random_state=i)
        y = q.argmax(axis=1)
        student.fit(x[sample], y[sample])
        accuracy = float(accuracy_score(valid_y, student.predict(valid_x)))
        log.append(dict(iteration=i + 1,
                        train_accuracy=float(accuracy_score(y, student.predict(x))),
                        test_accuracy=float(accuracy_score(test_y, student.predict(test_x))),
                        validation_accuracy=accuracy))
        if accuracy > best_accuracy:
            best, best_accuracy = student, accuracy
            best_x, best_y, best_seed = x[sample], y[sample], i
    # Hold the selected training sample and seed fixed: only maximum depth varies.
    depth_log = []
    for candidate_depth in range(1, max_study_depth + 1):
        candidate = DecisionTreeClassifier(max_depth=candidate_depth, random_state=best_seed)
        candidate.fit(best_x, best_y)
        depth_log.append(dict(depth=candidate_depth,
                              test_accuracy=float(accuracy_score(test_y, candidate.predict(test_x)))))
    return best, log, depth_log


def metrics(tree, races, n_actions):
    x, q = examples(races)
    labels = list(range(n_actions))
    y, pred = q.argmax(axis=1), tree.predict(x)
    return dict(accuracy=float(accuracy_score(y, pred)),
                weighted_f1=float(f1_score(y, pred, labels=labels, average='weighted', zero_division=0)),
                macro_f1=float(f1_score(y, pred, labels=labels, average='macro', zero_division=0)),
                f1_by_action=f1_score(y, pred, labels=labels, average=None, zero_division=0).tolist(),
                confusion=confusion_matrix(y, pred, labels=labels).tolist(),
                test_races=len(races), decisions=len(x))


def decision_path(tree, state):
    rules = []
    for node in tree.decision_path(state[None]).indices:
        f = tree.tree_.feature[node]
        if f >= 0:
            limit = float(tree.tree_.threshold[node])
            rules.append(dict(feature=FEATURES[f], threshold=limit,
                              operator='<=' if float(np.float32(state[f])) <= limit else '>'))
    return rules
