import numpy as np
import pandas as pd

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # PassengerId
    df["GroupId"]     = df["PassengerId"].str.split("_").str[0].astype(int)
    df["MemberNum"]   = df["PassengerId"].str.split("_").str[1].astype(int)

    # Cabin
    cab               = df["Cabin"].str.split("/", expand=True)
    df["Deck"]        = cab[0]
    df["CabinNum"]    = pd.to_numeric(cab[1], errors="coerce")
    df["Side"]        = cab[2]

    # Name
    df["LastName"]    = df["Name"].str.split().str[-1].fillna("Unknown")

    # Grupo
    df["GroupSize"]   = df.groupby("GroupId")["GroupId"].transform("count")
    df["IsAlone"]     = (df["GroupSize"] == 1).astype(int)
    df["CabinNumBin"] = (df["CabinNum"] % 2).fillna(-1).astype(int)

    # Imputación domain-aware: CryoSleep → gasto = 0
    cryo_true = df["CryoSleep"] == True
    for col in SPEND_COLS:
        df.loc[cryo_true & df[col].isna(), col] = 0.0
    df.loc[df[SPEND_COLS].fillna(0).sum(axis=1) > 0, "CryoSleep"] = False

    # Imputar por grupo
    for col in ["HomePlanet", "Side", "Deck"]:
        by_group = df.groupby("GroupId")[col].apply(
            lambda x: x.mode()[0] if x.notna().any() else np.nan
        )
        df[col] = df[col].fillna(df["GroupId"].map(by_group))

    # Spend features
    df["TotalSpend"]      = df[SPEND_COLS].fillna(0).sum(axis=1)
    df["LogTotalSpend"]   = np.log1p(df["TotalSpend"])
    df["HasSpend"]        = (df["TotalSpend"] > 0).astype(int)
    df["NumServicesUsed"] = (df[SPEND_COLS].fillna(0) > 0).sum(axis=1)
    df["SpendPerService"] = df["TotalSpend"] / (df["NumServicesUsed"] + 1)
    for col in SPEND_COLS:
        df[f"Log{col}"]    = np.log1p(df[col].fillna(0))
        df[f"{col}_ratio"] = df[col].fillna(0) / (df["TotalSpend"] + 1)

    # Edad
    df["Age"]     = df["Age"].fillna(df["Age"].median())
    df["AgeBin"]  = pd.cut(
        df["Age"], bins=[0, 12, 18, 25, 35, 50, 65, 200], labels=[0,1,2,3,4,5,6]
    ).astype(float)
    df["IsChild"] = (df["Age"] < 13).astype(int)

    # Interacciones
    df["Deck_Side"]     = df["Deck"].astype(str) + "_" + df["Side"].astype(str)
    df["Planet_Dest"]   = df["HomePlanet"].astype(str) + "_" + df["Destination"].astype(str)
    df["CryoSleep_num"] = df["CryoSleep"].map({True: 1.0, False: 0.0}).fillna(0.5)
    df["Cryo_x_Spend"]  = df["CryoSleep_num"] * df["TotalSpend"]

    return df


def impute_remaining(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include=["float64", "float32", "int64"]).columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        mode = df[col].mode()
        df[col] = df[col].fillna(mode[0] if len(mode) > 0 else "Unknown")
    for col in ["CryoSleep", "VIP"]:
        if col in df.columns:
            df[col] = df[col].fillna(False)
    return df