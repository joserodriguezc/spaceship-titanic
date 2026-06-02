import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

CAT_COLS = [
    "HomePlanet", "Destination", "CryoSleep", "VIP",
    "Deck", "Side", "Deck_Side", "Planet_Dest"
]

DROP_COLS = ["PassengerId", "Name", "Transported", "Cabin", "LastName"]


def encode_categoricals(
    train: pd.DataFrame, test: pd.DataFrame, cat_cols: list
) -> tuple:
    for col in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([train[col].astype(str), test[col].astype(str)])
        le.fit(combined)
        train[col] = le.transform(train[col].astype(str))
        test[col]  = le.transform(test[col].astype(str))
    return train, test


def prepare_matrices(
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    y: pd.Series,
    feature_cols: list,
    cat_cols: list,
    num_cols: list,
) -> dict:
    """
    Devuelve todos los arrays y DataFrames que necesitan
    el stacking y Optuna, listos para usar.
    """
    train_enc, test_enc = encode_categoricals(
        train_fe[feature_cols].copy(),
        test_fe[feature_cols].copy(),
        cat_cols,
    )

    X_num      = train_enc.values.astype(float)
    X_test_num = test_enc.values.astype(float)
    y_train    = y.values
    col_names  = list(train_enc.columns)

    # DataFrames para CatBoost (cat=str, num=float)
    def prep_cat(fe_df: pd.DataFrame) -> pd.DataFrame:
        df2 = fe_df[feature_cols].copy()
        for c in cat_cols:
            df2[c] = df2[c].astype(str)
        for c in num_cols:
            df2[c] = pd.to_numeric(df2[c], errors="coerce").fillna(0)
        return df2

    return {
        "X_num":        X_num,
        "X_test_num":   X_test_num,
        "y_train":      y_train,
        "col_names":    col_names,
        "train_cat_df": prep_cat(train_fe),
        "test_cat_df":  prep_cat(test_fe),
    }


def make_submission(passenger_ids: pd.Series, predictions: np.ndarray, path: str) -> pd.DataFrame:
    sub = pd.DataFrame({
        "PassengerId": passenger_ids,
        "Transported": predictions.astype(bool),
    })
    sub.to_csv(path, index=False)
    print(f"  ✅ Submission guardada: {path} ({len(sub)} rows)")
    return sub