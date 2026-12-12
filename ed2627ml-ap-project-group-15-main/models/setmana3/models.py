"""Model factories and hyperparameter grids.

Each family has a factory that receives a parameter dict and a class-weight
setting, and a grid of values to try on the validation set. KNN has no
class-weight option in sklearn, so it ignores that argument.
"""

import itertools
from typing import Any, Callable, Dict, List, Optional, Tuple

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB


SEED = 42


def make_logreg(params: Dict[str, Any], class_weight: Optional[str]) -> Any:
    """Build a standardised logistic regression.

    Args:
        params: Must contain ``C`` (inverse regularisation strength).
        class_weight: ``"balanced"`` or ``None``.

    Returns:
        Unfitted sklearn pipeline.
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=params["C"], class_weight=class_weight, max_iter=2000),
    )


def make_knn(params: Dict[str, Any], class_weight: Optional[str]) -> Any:
    """Build a standardised k-nearest-neighbours classifier.

    Args:
        params: Must contain ``n_neighbors``.
        class_weight: Ignored, KNN has no class-weight option.

    Returns:
        Unfitted sklearn pipeline.
    """
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=params["n_neighbors"]))


def make_random_forest(params: Dict[str, Any], class_weight: Optional[str]) -> Any:
    """Build a random forest classifier.

    Args:
        params: Must contain ``min_samples_leaf`` and ``max_depth``.
        class_weight: ``"balanced"`` or ``None``.

    Returns:
        Unfitted RandomForestClassifier.
    """
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=params["min_samples_leaf"],
        max_depth=params["max_depth"],
        class_weight=class_weight,
        n_jobs=-1,
        random_state=SEED,
    )


def make_gradient_boosting(params: Dict[str, Any], class_weight: Optional[str]) -> Any:
    """Build a histogram-based gradient boosting classifier.

    Args:
        params: Must contain ``max_iter``, ``learning_rate`` and ``max_leaf_nodes``.
        class_weight: ``"balanced"`` or ``None``.

    Returns:
        Unfitted HistGradientBoostingClassifier.
    """
    return HistGradientBoostingClassifier(
        max_iter=params["max_iter"],
        learning_rate=params["learning_rate"],
        max_leaf_nodes=params["max_leaf_nodes"],
        l2_regularization=1.0,
        class_weight=class_weight,
        early_stopping=False,
        random_state=SEED,
    )
    
def make_svm(params, class_weight):
    return make_pipeline(StandardScaler(), SVC(
        C=params["C"], kernel="rbf", gamma="scale", class_weight=class_weight,
        probability=True, random_state=SEED))

def make_decision_tree(params, class_weight):
    return DecisionTreeClassifier(
        max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
        class_weight=class_weight, random_state=SEED)

def make_naive_bayes(params, class_weight):   # no té class_weight
    return make_pipeline(StandardScaler(), GaussianNB(var_smoothing=params["var_smoothing"]))

GRIDS: Dict[str, Tuple[Callable[..., Any], Dict[str, List[Any]]]] = {
    "logreg": (make_logreg, {"C": [0.01, 0.1, 1.0, 10.0]}),
    "knn": (make_knn, {"n_neighbors": [25, 50, 100, 200]}),
    "random_forest": (
        make_random_forest,
        {"min_samples_leaf": [10, 30], "max_depth": [4, 8]},
    ),
    "gradient_boosting": (
        make_gradient_boosting,
        {"max_iter": [100, 300], "learning_rate": [0.03, 0.1], "max_leaf_nodes": [8, 16]},
    ),
        "svm": (make_svm, {"C": [0.1, 1.0, 10.0]}),
    "decision_tree": (make_decision_tree, {"max_depth": [3, 5], "min_samples_leaf": [20, 50]}),
    "naive_bayes": (make_naive_bayes, {"var_smoothing": [1e-9, 1e-6, 1e-3]}),
}


def expand_grid(grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """Expand a hyperparameter grid into a list of parameter dicts.

    Args:
        grid: Mapping from parameter name to the values to try.

    Returns:
        One dict per combination of values.
    """
    keys = list(grid.keys())
    combinations = []
    for values in itertools.product(*grid.values()):
        combinations.append(dict(zip(keys, values)))
    return combinations
