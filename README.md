# 🚀 Spaceship Titanic — Kaggle

Solución de clasificación binaria para la competencia
[Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) de Kaggle.

**Target:** predecir qué pasajeros fueron transportados a otra dimensión.  
**Métrica:** Accuracy | **Score OOF:** ~0.820

---

## 🧠 Estrategia

### 1. Feature Engineering (38 features desde 13 originales)
| Fuente | Features |
|---|---|
| `PassengerId` | `GroupId`, `MemberNum`, `GroupSize`, `IsAlone` |
| `Cabin` | `Deck`, `CabinNum`, `Side`, `CabinNumBin`, `Deck_Side` |
| `Name` | `LastName` (proxy de familia) |
| Amenidades | `TotalSpend`, `LogSpend`, ratios por servicio |
| `Age` | `AgeBin`, `IsChild` |
| Dominio | CryoSleep → gasto = 0, imputación por grupo |

### 2. Optimización Bayesiana (Optuna)
- **LightGBM:** 60 trials — CV best: 0.81629
- **XGBoost:** 40 trials — CV best: 0.81502
- **CatBoost:** 40 trials — optimizado con Pool nativo

### 3. Ensemble — Stacking 10-Fold

```
[LightGBM OOF] ─┐
[XGBoost  OOF] ─┤→ LogisticRegression → Predicción final
[CatBoost OOF] ─┤
[TabNet   OOF] ─┘
```

---

## 📁 Estructura del Proyecto

```
spaceship-titanic/
├── data/
│   ├── raw/          ← train.csv y test.csv (no incluidos)
│   └── submission.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_solution.ipynb
├── src/
│   ├── __init__.py
│   ├── features.py   ← feature_engineering(), impute_remaining()
│   ├── models.py     ← Optuna, TabNet, Stacking
│   └── utils.py      ← encode, prepare_matrices, make_submission
├── main.py
├── pyproject.toml
└── README.md
```

---

## ⚙️ Instalación

Requiere [`uv`](https://docs.astral.sh/uv/getting-started/installation/).

```bash
# Clonar repositorio
git clone https://github.com/joserodriguezc/spaceship-titanic.git
cd spaceship-titanic

# Instalar dependencias
uv sync
```

---

## 🚀 Uso

```bash
# 1. Descarga los datos desde Kaggle y colócalos en data/raw/
#    Necesitas: train.csv y test.csv

# 2. Pipeline completo con Optuna (~60 min con GPU)
uv run python main.py

# 3. Sin re-correr Optuna (usa best_params.json ya generado)
#    Cambia OPTIMIZE = False en main.py y ejecuta:
uv run python main.py
```

---

## 📊 Resultados

| Modelo | OOF Accuracy |
|---|---|
| LightGBM | 0.81422 |
| XGBoost | 0.81468 |
| CatBoost | 0.81882 |
| TabNet | ~0.810 |
| **Stack Final** | **~0.820** |

---

## 🛠️ Stack Tecnológico

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-latest-green)
![XGBoost](https://img.shields.io/badge/XGBoost-latest-orange)
![CatBoost](https://img.shields.io/badge/CatBoost-latest-yellow)
![TabNet](https://img.shields.io/badge/TabNet-4.1.0-purple)
![Optuna](https://img.shields.io/badge/Optuna-latest-red)
![uv](https://img.shields.io/badge/uv-0.11.11-black)

---

## 👤 Autor

**José Ignacio Rodríguez** - Data Scientist
[GitHub](https://github.com/joserodriguezc)