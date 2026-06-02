import warnings
warnings.filterwarnings("ignore")

import os
import pandas as pd

from src.features import feature_engineering, impute_remaining
from src.models   import (optimize_lgbm, optimize_xgb, optimize_catboost,
                           run_stacking, save_params, load_params)
from src.utils    import CAT_COLS, DROP_COLS, prepare_matrices, make_submission

# ── CONFIGURACIÓN ─────────────────────────────────────────────────────────────
TRAIN_PATH   = "data/raw/train.csv"
TEST_PATH    = "data/raw/test.csv"
PARAMS_PATH  = "data/best_params.json"
OUTPUT_PATH  = "data/submission.csv"

OPTIMIZE     = True   # False = carga best_params.json
N_LGBM      = 60
N_XGB       = 40
N_CAT       = 40
N_FOLDS     = 10


def main():
    print("=" * 62)
    print("  SPACESHIP TITANIC — GRANDMASTER SOLUTION")
    print("  LGBM + XGB + CatBoost (Optuna x3) + TabNet + Stack")
    print("=" * 62)

    # ── Carga
    print("\n[1] Cargando datos...")
    train = pd.read_csv(TRAIN_PATH)
    test  = pd.read_csv(TEST_PATH)
    print(f"    Train: {train.shape} | Test: {test.shape}")

    passenger_ids = test["PassengerId"]
    y             = train["Transported"].astype(int)

    # ── Feature Engineering
    print("\n[2] Feature Engineering...")
    train_fe = impute_remaining(feature_engineering(train))
    test_fe  = impute_remaining(feature_engineering(test))

    feature_cols = [c for c in train_fe.columns if c not in DROP_COLS]
    cat_cols     = [c for c in CAT_COLS if c in feature_cols]
    num_cols     = [c for c in feature_cols if c not in cat_cols]
    print(f"    Features: {len(feature_cols)} | Categóricas: {len(cat_cols)}")

    # ── Matrices
    print("\n[3] Preparando matrices...")
    m = prepare_matrices(train_fe, test_fe, y, feature_cols, cat_cols, num_cols)

    # ── Optimización
    if OPTIMIZE:
        print("\n[4] Optimización Bayesiana (Optuna)...")
        print("  → LightGBM...")
        lgbm_params = optimize_lgbm(m["X_num"], m["y_train"], m["col_names"], N_LGBM)
        print("  → XGBoost...")
        xgb_params  = optimize_xgb(m["X_num"], m["y_train"], N_XGB)
        print("  → CatBoost...")
        cat_params  = optimize_catboost(m["train_cat_df"], m["y_train"], cat_cols, N_CAT)
        save_params(lgbm_params, xgb_params, cat_params, PARAMS_PATH)
    else:
        print(f"\n[4] Cargando params desde {PARAMS_PATH}...")
        lgbm_params, xgb_params, cat_params = load_params(PARAMS_PATH)

    # ── Stacking
    print(f"\n[5] Stacking ({N_FOLDS}-Fold)...")
    predictions, proba, stack_acc = run_stacking(
        m["X_num"], m["y_train"], m["X_test_num"],
        m["train_cat_df"], m["test_cat_df"], cat_cols,
        lgbm_params, xgb_params, cat_params,
        m["col_names"], n_splits=N_FOLDS,
    )

    # ── Submission
    print("\n[6] Generando submission...")
    make_submission(passenger_ids, predictions, OUTPUT_PATH)
    print(f"\n    Stack OOF final: {stack_acc:.5f}")
    print("=" * 62)


if __name__ == "__main__":
    main()