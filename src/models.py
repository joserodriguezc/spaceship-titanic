import numpy as np
import pandas as pd
import json
import os
import torch

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier, Pool
from pytorch_tabnet.tab_model import TabNetClassifier
import lightgbm as lgb
import xgboost as xgb
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED     = 42
N_MODELS = 4


# ── OPTUNA ───────────────────────────────────────────────────────────────────

def optimize_lgbm(X: np.ndarray, y: np.ndarray, col_names: list, n_trials: int = 60) -> dict:
    def objective(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 300, 1500),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves":        trial.suggest_int("num_leaves", 20, 150),
            "max_depth":         trial.suggest_int("max_depth", 3, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 80),
            "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "random_state": SEED, "verbose": -1,
        }
        X_df = pd.DataFrame(X, columns=col_names)
        cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        return cross_val_score(
            lgb.LGBMClassifier(**params), X_df, y,
            cv=cv, scoring="accuracy", n_jobs=-1
        ).mean()

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"  LGBM best CV: {study.best_value:.5f}")
    return study.best_params


def optimize_xgb(X: np.ndarray, y: np.ndarray, n_trials: int = 40) -> dict:
    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 300, 1200),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "gamma":            trial.suggest_float("gamma", 0.0, 5.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "tree_method": "hist", "random_state": SEED,
        }
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        return cross_val_score(
            xgb.XGBClassifier(**params), X, y,
            cv=cv, scoring="accuracy", n_jobs=-1
        ).mean()

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"  XGB  best CV: {study.best_value:.5f}")
    return study.best_params


def optimize_catboost(
    train_cat_df: pd.DataFrame, y: np.ndarray, cat_cols: list, n_trials: int = 40
) -> dict:
    def objective(trial):
        params = {
            "iterations":          trial.suggest_int("iterations", 300, 1500),
            "learning_rate":       trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "depth":               trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg":         trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "random_strength":     trial.suggest_float("random_strength", 0.0, 1.0),
            "border_count":        trial.suggest_int("border_count", 32, 255),
            "random_seed": SEED, "verbose": False,
        }
        cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        scores = []
        for tr_idx, val_idx in cv.split(train_cat_df, y):
            tr_pool  = Pool(train_cat_df.iloc[tr_idx],  y[tr_idx],  cat_features=cat_cols)
            val_pool = Pool(train_cat_df.iloc[val_idx], y[val_idx], cat_features=cat_cols)
            m = CatBoostClassifier(**params)
            m.fit(tr_pool, eval_set=val_pool, early_stopping_rounds=50, verbose=False)
            scores.append(accuracy_score(y[val_idx], m.predict(val_pool)))
        return np.mean(scores)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print(f"  CAT  best CV: {study.best_value:.5f}")
    return study.best_params


# ── TABNET ───────────────────────────────────────────────────────────────────

def train_tabnet(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    X_test: np.ndarray, n_splits: int
) -> tuple:
    scaler     = StandardScaler()
    X_tr_tab   = scaler.fit_transform(X_tr).astype(np.float32)
    X_val_tab  = scaler.transform(X_val).astype(np.float32)
    X_test_tab = scaler.transform(X_test).astype(np.float32)

    m_tab = TabNetClassifier(
        n_d=32, n_a=32, n_steps=4, gamma=1.3,
        n_independent=2, n_shared=2, lambda_sparse=1e-4,
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": 2e-3, "weight_decay": 1e-5},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params={"step_size": 10, "gamma": 0.9},
        mask_type="entmax", verbose=0, seed=SEED,
        device_name="cuda" if torch.cuda.is_available() else "cpu",
    )
    m_tab.fit(
        X_tr_tab, y_tr,
        eval_set=[(X_val_tab, y_val)],
        eval_metric=["accuracy"],
        max_epochs=100, patience=15,
        batch_size=1024, virtual_batch_size=256,
    )
    oof_proba  = m_tab.predict_proba(X_val_tab)[:, 1]
    test_proba = m_tab.predict_proba(X_test_tab)[:, 1] / n_splits
    return oof_proba, test_proba


# ── STACKING ─────────────────────────────────────────────────────────────────

def run_stacking(
    X_num: np.ndarray, y_train: np.ndarray, X_test_num: np.ndarray,
    train_cat_df: pd.DataFrame, test_cat_df: pd.DataFrame, cat_cols: list,
    lgbm_params: dict, xgb_params: dict, cat_params: dict,
    col_names: list, n_splits: int = 10
) -> tuple:

    kf         = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof        = np.zeros((len(X_num), N_MODELS))
    test_preds = np.zeros((len(X_test_num), N_MODELS))

    print(f"\n[Stacking] {n_splits}-Fold | {N_MODELS} modelos: LGBM, XGB, CAT, TAB")

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_num, y_train), 1):
        X_tr,  X_val  = X_num[tr_idx],   X_num[val_idx]
        y_tr,  y_val  = y_train[tr_idx], y_train[val_idx]

        # LightGBM
        X_tr_df   = pd.DataFrame(X_tr,       columns=col_names)
        X_val_df  = pd.DataFrame(X_val,      columns=col_names)
        X_test_df = pd.DataFrame(X_test_num, columns=col_names)
        m_lgbm = lgb.LGBMClassifier(**lgbm_params, random_state=SEED, verbose=-1)
        m_lgbm.fit(X_tr_df, y_tr, eval_set=[(X_val_df, y_val)],
                   callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
        oof[val_idx, 0]   = m_lgbm.predict_proba(X_val_df)[:, 1]
        test_preds[:, 0] += m_lgbm.predict_proba(X_test_df)[:, 1] / n_splits

        # XGBoost
        m_xgb = xgb.XGBClassifier(**xgb_params, random_state=SEED, tree_method="hist")
        m_xgb.fit(X_tr, y_tr)
        oof[val_idx, 1]   = m_xgb.predict_proba(X_val)[:, 1]
        test_preds[:, 1] += m_xgb.predict_proba(X_test_num)[:, 1] / n_splits

        # CatBoost
        tr_pool  = Pool(train_cat_df.iloc[tr_idx],  y_train[tr_idx],  cat_features=cat_cols)
        val_pool = Pool(train_cat_df.iloc[val_idx], y_train[val_idx], cat_features=cat_cols)
        t_pool   = Pool(test_cat_df, cat_features=cat_cols)
        m_cat = CatBoostClassifier(**cat_params, random_seed=SEED,
                                    early_stopping_rounds=50, verbose=False)
        m_cat.fit(tr_pool, eval_set=val_pool, verbose=False)
        oof[val_idx, 2]   = m_cat.predict_proba(val_pool)[:, 1]
        test_preds[:, 2] += m_cat.predict_proba(t_pool)[:, 1] / n_splits

        # TabNet
        oof_tab, test_tab  = train_tabnet(X_tr, y_tr, X_val, y_val, X_test_num, n_splits)
        oof[val_idx, 3]    = oof_tab
        test_preds[:, 3]  += test_tab

        a = [accuracy_score(y_val, (oof[val_idx, i] > 0.5).astype(int)) for i in range(N_MODELS)]
        print(f"  Fold {fold:2d} → LGBM: {a[0]:.4f} | XGB: {a[1]:.4f} | CAT: {a[2]:.4f} | TAB: {a[3]:.4f}")

    for i, name in enumerate(["LGBM", "XGB ", "CAT ", "TAB "]):
        print(f"  OOF {name}: {accuracy_score(y_train, (oof[:, i] > 0.5).astype(int)):.5f}")

    meta      = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    meta.fit(oof, y_train)
    stack_acc = accuracy_score(y_train, meta.predict(oof))
    print(f"  Stack OOF: {stack_acc:.5f}")
    w = meta.coef_[0]
    print(f"  Pesos → LGBM: {w[0]:.3f} | XGB: {w[1]:.3f} | CAT: {w[2]:.3f} | TAB: {w[3]:.3f}")

    return meta.predict(test_preds), meta.predict_proba(test_preds)[:, 1], stack_acc


# ── PARAMS I/O ───────────────────────────────────────────────────────────────

def save_params(lgbm_params: dict, xgb_params: dict, cat_params: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump({"lgbm": lgbm_params, "xgb": xgb_params, "cat": cat_params}, f, indent=2)
    print(f"  ✅ Params guardados en {path}")


def load_params(path: str) -> tuple:
    with open(path) as f:
        p = json.load(f)
    return p["lgbm"], p["xgb"], p.get("cat", {
        "iterations": 800, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 3.0
    })