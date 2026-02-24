"""Train RF, GBM, and XGBoost models on mixed feature types without manual encoding.

Usage:
    1) Define `df`, `x_vars`, and `y_var` in your notebook/script.
    2) Import and call `run_tree_model_workflow(df, x_vars, y_var)`.

Notes:
- Categorical columns are used as-is (converted to pandas 'category' dtype only).
- No one-hot/label encoding is applied by this script.
- Models:
    * Random Forest style model: LightGBM with boosting_type='rf'
    * GBM model: LightGBM with boosting_type='gbdt'
    * XGBoost model: XGBoost with native categorical support
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier, XGBRegressor


@dataclass
class ModelArtifacts:
    model_name: str
    model: object
    y_pred: np.ndarray
    y_pred_proba: Optional[np.ndarray]
    metrics: Dict[str, float]


@dataclass
class WorkflowResult:
    artifacts: Dict[str, ModelArtifacts]
    comparison_df: pd.DataFrame
    split_data: Dict[str, pd.DataFrame]
    rule_paths: Dict[str, List[str]]


# ------------------------------
# Data prep
# ------------------------------
def _prepare_xy(df: pd.DataFrame, x_vars: List[str], y_var: str) -> Tuple[pd.DataFrame, pd.Series]:
    missing_cols = [c for c in x_vars + [y_var] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in df: {missing_cols}")

    X = df[x_vars].copy()
    y = df[y_var].copy()

    # Keep categorical vars "as-is" while ensuring model compatibility.
    # This is not encoding; it only marks dtype for native categorical handling.
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].astype("category")

    return X, y


def _infer_problem_type(y: pd.Series) -> str:
    # Classification if binary/non-numeric low-cardinality target, else regression.
    if str(y.dtype) in {"object", "category", "bool"}:
        return "classification"

    unique_count = y.nunique(dropna=True)
    if unique_count <= 10 and np.all(np.isfinite(pd.to_numeric(y, errors="coerce"))):
        return "classification"

    return "regression"


# ------------------------------
# Model builders
# ------------------------------
def _build_models(problem_type: str, random_state: int = 42) -> Dict[str, object]:
    if problem_type == "classification":
        return {
            "RF": LGBMClassifier(
                boosting_type="rf",
                n_estimators=250,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
            ),
            "GBM": LGBMClassifier(
                boosting_type="gbdt",
                n_estimators=250,
                learning_rate=0.05,
                random_state=random_state,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=250,
                learning_rate=0.05,
                max_depth=6,
                tree_method="hist",
                enable_categorical=True,
                eval_metric="logloss",
                random_state=random_state,
            ),
        }

    return {
        "RF": LGBMRegressor(
            boosting_type="rf",
            n_estimators=250,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
        ),
        "GBM": LGBMRegressor(
            boosting_type="gbdt",
            n_estimators=250,
            learning_rate=0.05,
            random_state=random_state,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=6,
            tree_method="hist",
            enable_categorical=True,
            objective="reg:squarederror",
            random_state=random_state,
        ),
    }


# ------------------------------
# Evaluation
# ------------------------------
def _compute_metrics(problem_type: str, y_true: pd.Series, y_pred: np.ndarray, y_pred_proba: Optional[np.ndarray]) -> Dict[str, float]:
    if problem_type == "classification":
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
            "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        }

        # ROC-AUC only for binary classification with probabilities available.
        if y_pred_proba is not None and y_pred_proba.ndim == 2 and y_pred_proba.shape[1] == 2:
            metrics["roc_auc"] = roc_auc_score(y_true, y_pred_proba[:, 1])
        return metrics

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": rmse,
        "r2": r2_score(y_true, y_pred),
    }


# ------------------------------
# Rule extraction
# ------------------------------
def _extract_lgb_rules(model: object, tree_index: int = 0) -> List[str]:
    booster = model.booster_
    tree_info = booster.dump_model()["tree_info"][tree_index]["tree_structure"]
    rules: List[str] = []

    def walk(node: dict, conditions: List[str]) -> None:
        if "leaf_index" in node:
            rules.append(f"IF {' AND '.join(conditions) if conditions else 'TRUE'} THEN leaf={node['leaf_index']}")
            return

        split_feature = node["split_feature"]
        threshold = node["threshold"]
        decision_type = node.get("decision_type", "<=")
        feature_name = booster.feature_name()[split_feature]

        if decision_type in {"<=", "<="}:
            left_cond = f"df['{feature_name}'] <= {threshold}"
            right_cond = f"df['{feature_name}'] > {threshold}"
        else:
            left_cond = f"df['{feature_name}'] == {json.dumps(str(threshold))}"
            right_cond = f"df['{feature_name}'] != {json.dumps(str(threshold))}"

        walk(node["left_child"], conditions + [left_cond])
        walk(node["right_child"], conditions + [right_cond])

    walk(tree_info, [])
    return rules


def _extract_xgb_rules(model: object, tree_index: int = 0) -> List[str]:
    booster = model.get_booster()
    tree_json = booster.get_dump(dump_format="json")[tree_index]
    tree = json.loads(tree_json)
    rules: List[str] = []

    def walk(node: dict, conditions: List[str]) -> None:
        if "leaf" in node:
            rules.append(f"IF {' AND '.join(conditions) if conditions else 'TRUE'} THEN leaf={node['leaf']}")
            return

        split = node["split"]
        split_condition = node["split_condition"]
        # XGBoost children order: yes branch = left, no branch = right
        yes_id = node["yes"]
        no_id = node["no"]

        children = {child["nodeid"]: child for child in node["children"]}

        left_cond = f"df['{split}'] < {split_condition}"
        right_cond = f"df['{split}'] >= {split_condition}"

        walk(children[yes_id], conditions + [left_cond])
        walk(children[no_id], conditions + [right_cond])

    walk(tree, [])
    return rules


# ------------------------------
# Plots
# ------------------------------
def _plot_metrics(comparison_df: pd.DataFrame, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_path = output_dir / "model_metric_comparison.png"

    ax = comparison_df.plot(kind="bar", figsize=(11, 5))
    ax.set_title("Model comparison")
    ax.set_ylabel("Metric value")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=140)
    plt.close()
    return fig_path


def _plot_feature_importance(artifacts: Dict[str, ModelArtifacts], feature_names: List[str], output_dir: Path) -> List[Path]:
    paths: List[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for model_name, art in artifacts.items():
        model = art.model
        if not hasattr(model, "feature_importances_"):
            continue

        importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)

        fig, ax = plt.subplots(figsize=(8, 4))
        importances.head(20).plot(kind="bar", ax=ax)
        ax.set_title(f"{model_name} - Feature Importance")
        ax.set_ylabel("Importance")
        plt.tight_layout()

        out = output_dir / f"{model_name.lower()}_feature_importance.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        paths.append(out)

    return paths


def _plot_problem_specific(problem_type: str, y_test: pd.Series, artifacts: Dict[str, ModelArtifacts], output_dir: Path) -> Optional[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    if problem_type == "classification":
        # confusion matrix for first model
        first_name = next(iter(artifacts))
        y_pred = artifacts[first_name].y_pred
        cm = confusion_matrix(y_test, y_pred)

        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set_title(f"Confusion Matrix ({first_name})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        plt.tight_layout()

        out = output_dir / "classification_confusion_matrix.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        return out

    # regression scatter for first model
    first_name = next(iter(artifacts))
    y_pred = artifacts[first_name].y_pred
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_test, y_pred, alpha=0.5)
    ax.set_title(f"Actual vs Predicted ({first_name})")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    plt.tight_layout()

    out = output_dir / "regression_actual_vs_pred.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def run_tree_model_workflow(
    df: pd.DataFrame,
    x_vars: List[str],
    y_var: str,
    test_size: float = 0.2,
    random_state: int = 42,
    output_dir: str = "artifacts",
) -> WorkflowResult:
    """Main end-to-end workflow.

    Returns a WorkflowResult with fitted models, evaluation metrics, and extracted tree rules.
    """
    X, y = _prepare_xy(df, x_vars, y_var)
    problem_type = _infer_problem_type(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if problem_type == "classification" and y.nunique() > 1 else None,
    )

    models = _build_models(problem_type=problem_type, random_state=random_state)

    artifacts: Dict[str, ModelArtifacts] = {}
    rules: Dict[str, List[str]] = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

        metrics = _compute_metrics(problem_type, y_test, y_pred, y_pred_proba)
        artifacts[model_name] = ModelArtifacts(
            model_name=model_name,
            model=model,
            y_pred=y_pred,
            y_pred_proba=y_pred_proba,
            metrics=metrics,
        )

        if model_name in {"RF", "GBM"}:
            rules[model_name] = _extract_lgb_rules(model, tree_index=0)
        else:
            rules[model_name] = _extract_xgb_rules(model, tree_index=0)

    comparison_df = pd.DataFrame({name: a.metrics for name, a in artifacts.items()}).T

    out_dir = Path(output_dir)
    _plot_metrics(comparison_df, out_dir)
    _plot_feature_importance(artifacts, x_vars, out_dir)
    _plot_problem_specific(problem_type, y_test, artifacts, out_dir)

    # Save extracted rules to file for direct reuse in code.
    rule_file = out_dir / "tree_rules.txt"
    with rule_file.open("w", encoding="utf-8") as f:
        for model_name, rlist in rules.items():
            f.write(f"\n=== {model_name} : Tree 0 Rules ===\n")
            for r in rlist:
                f.write(r + "\n")

    return WorkflowResult(
        artifacts=artifacts,
        comparison_df=comparison_df,
        split_data={
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
        },
        rule_paths=rules,
    )


if __name__ == "__main__":
    print(
        "This module defines run_tree_model_workflow(df, x_vars, y_var). "
        "Import it and pass your own dataframe/variables."
    )
