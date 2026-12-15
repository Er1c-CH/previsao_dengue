"""
Modelos Hierárquicos com validação rolling-origin (5 janelas de teste).

Modelos-base (ajustados em TODOS os níveis da hierarquia: Estado, Mesorregião,
Município):
  - SeasonalNaive  (baseline - repete o mesmo mês do ano anterior)
  - Naive          (baseline - repete o último valor observado)
  - AutoARIMA
  - AutoETS

Reconciliação (literatura clássica - Hyndman & Athanasopoulos; Wickramasuriya
et al. 2019):
  - BottomUp
  - TopDown (forecast_proportions)
  - MiddleOut (a partir do nível Mesorregião)
  - MinTrace: ols, wls_struct, mint_shrink
"""
import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings("ignore")

from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, SeasonalNaive, Naive

from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import BottomUp, TopDown, MiddleOut, MinTrace

import importlib.util
spec = importlib.util.spec_from_file_location("config", "/home/claude/dengue_forecast/00_config.py")
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

OUT_DIR = config.OUT_DIR
H = config.H
SEASON_LENGTH = config.SEASON_LENGTH
ORIGINS = config.ORIGINS


def run_origin(Y_df, S_df, tags, origin):
    train_end = origin["train_end"]
    test_start = origin["test_start"]
    test_end = origin["test_end"]

    Y_train = Y_df[Y_df["ds"] <= train_end].copy()
    Y_test = Y_df[(Y_df["ds"] >= test_start) & (Y_df["ds"] <= test_end)].copy()

    models = [
        SeasonalNaive(season_length=SEASON_LENGTH),
        Naive(),
        AutoARIMA(season_length=SEASON_LENGTH),
        AutoETS(season_length=SEASON_LENGTH),
    ]
    sf = StatsForecast(models=models, freq="ME", n_jobs=-1)
    Y_hat_df = sf.forecast(df=Y_train[["unique_id", "ds", "y"]], h=H, fitted=True)
    Y_fitted_df = sf.forecast_fitted_values()

    reconcilers = [
        BottomUp(),
        TopDown(method="forecast_proportions"),
        MiddleOut(middle_level="estado/mesorregiao", top_down_method="forecast_proportions"),
        MinTrace(method="ols"),
        MinTrace(method="wls_struct"),
        MinTrace(method="mint_shrink"),
    ]
    hrec = HierarchicalReconciliation(reconcilers=reconcilers)
    Y_rec_df = hrec.reconcile(Y_hat_df=Y_hat_df, Y_df=Y_fitted_df, S_df=S_df, tags=tags)

    Y_rec_df["origin"] = origin["name"]
    Y_test = Y_test.copy()
    Y_test["origin"] = origin["name"]
    Y_train_out = Y_train.copy()
    Y_train_out["origin"] = origin["name"]

    return Y_rec_df, Y_test, Y_train_out


def main():
    Y_df = pd.read_parquet(f"{OUT_DIR}/Y_df.parquet").sort_values(["unique_id", "ds"]).reset_index(drop=True)
    S_df = pd.read_parquet(f"{OUT_DIR}/S_df.parquet")
    with open(f"{OUT_DIR}/tags.pkl", "rb") as f:
        tags = pickle.load(f)

    all_rec, all_test, all_train = [], [], []
    for origin in ORIGINS:
        print(f"\n=== Janela: {origin['name']} | treino até {origin['train_end'].date()} | "
              f"teste {origin['test_start'].date()} a {origin['test_end'].date()} ===")
        Y_rec_df, Y_test, Y_train_out = run_origin(Y_df, S_df, tags, origin)
        all_rec.append(Y_rec_df)
        all_test.append(Y_test)
        all_train.append(Y_train_out)
        print(f"  Pernambuco (topo) - previsões geradas: {Y_rec_df[Y_rec_df['unique_id']=='Pernambuco'].shape[0]} linhas")

    Y_rec_all = pd.concat(all_rec, ignore_index=True)
    Y_test_all = pd.concat(all_test, ignore_index=True)
    Y_train_all = pd.concat(all_train, ignore_index=True)

    Y_rec_all.to_parquet(f"{OUT_DIR}/Y_rec_all_origins.parquet")
    Y_test_all.to_parquet(f"{OUT_DIR}/Y_test_all_origins.parquet")
    Y_train_all.to_parquet(f"{OUT_DIR}/Y_train_all_origins.parquet")

    print("\nColunas de previsão disponíveis:")
    print([c for c in Y_rec_all.columns if c not in ("unique_id", "ds", "origin")])
    print("\nSalvo: Y_rec_all_origins.parquet, Y_test_all_origins.parquet, Y_train_all_origins.parquet")


if __name__ == "__main__":
    main()
