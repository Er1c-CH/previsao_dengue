"""
Consolidação e avaliação final — validação rolling-origin (5 janelas) e toda a
hierarquia (Estado / Mesorregião / Município).

Métricas:
  - MAE, RMSE (escala absoluta, útil para leitura direta em nº de casos)
  - MASE  (Mean Absolute Scaled Error - Hyndman & Koehler, 2006)
  - RMSSE (Root Mean Squared Scaled Error - usado na competição M5)

MASE/RMSSE escalam o erro pelo erro do SeasonalNaive (m=12) *dentro da
amostra de treino* daquela mesma janela/série — por isso não sofrem o
problema de MAPE explodir com valores próximos de zero, e permitem comparar
erro entre séries de escalas muito diferentes (Estado vs. município pequeno).
Um valor < 1 indica que o modelo é melhor que a sazonalidade ingênua.
"""
import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings("ignore")

import importlib.util
spec = importlib.util.spec_from_file_location("config", "/home/claude/dengue_forecast/00_config.py")
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

OUT_DIR = config.OUT_DIR
SEASON_LENGTH = config.SEASON_LENGTH


def seasonal_naive_scale(y_train, m=12):
    y_train = np.asarray(y_train, dtype=float)
    if len(y_train) <= m:
        return np.nan, np.nan
    diffs = y_train[m:] - y_train[:-m]
    mae_scale = np.mean(np.abs(diffs))
    mse_scale = np.mean(diffs ** 2)
    return mae_scale, mse_scale


def main():
    with open(f"{OUT_DIR}/tags.pkl", "rb") as f:
        tags = pickle.load(f)

    level_of_id = {}
    for uid in tags["estado"]:
        level_of_id[uid] = "Estado"
    for uid in tags["estado/mesorregiao"]:
        level_of_id[uid] = "Mesorregião"
    for uid in tags["estado/mesorregiao/municipio_uid"]:
        level_of_id[uid] = "Município"

    Y_rec = pd.read_parquet(f"{OUT_DIR}/Y_rec_all_origins.parquet")
    Y_glob = pd.read_parquet(f"{OUT_DIR}/Y_hat_global_all_origins.parquet")
    Y_test = pd.read_parquet(f"{OUT_DIR}/Y_test_all_origins.parquet")[["unique_id", "ds", "y", "origin"]]
    Y_train = pd.read_parquet(f"{OUT_DIR}/Y_train_all_origins.parquet")[["unique_id", "ds", "y", "origin"]]

    hier_model_cols = [c for c in Y_rec.columns if c not in ("unique_id", "ds", "origin")]
    glob_model_cols = [c for c in Y_glob.columns if c not in ("unique_id", "ds", "origin")]

    Y_all = Y_rec.merge(Y_glob, on=["unique_id", "ds", "origin"], how="outer")
    Y_all = Y_all.merge(Y_test, on=["unique_id", "ds", "origin"], how="inner")

    model_cols = hier_model_cols + glob_model_cols

    name_map = {
        "SeasonalNaive": "SNaive (bruto)",
        "Naive": "Naive (bruto)",
        "AutoARIMA": "ARIMA (bruto)",
        "AutoETS": "ETS (bruto)",
        "SeasonalNaive/BottomUp": "SNaive-Hier (BottomUp)",
        "Naive/BottomUp": "Naive-Hier (BottomUp)",
        "AutoARIMA/BottomUp": "ARIMA-Hier (BottomUp)",
        "AutoETS/BottomUp": "ETS-Hier (BottomUp)",
        "SeasonalNaive/TopDown_method-forecast_proportions": "SNaive-Hier (TopDown)",
        "Naive/TopDown_method-forecast_proportions": "Naive-Hier (TopDown)",
        "AutoARIMA/TopDown_method-forecast_proportions": "ARIMA-Hier (TopDown)",
        "AutoETS/TopDown_method-forecast_proportions": "ETS-Hier (TopDown)",
        "SeasonalNaive/MiddleOut_middle_level-estado/mesorregiao_top_down_method-forecast_proportions": "SNaive-Hier (MiddleOut)",
        "Naive/MiddleOut_middle_level-estado/mesorregiao_top_down_method-forecast_proportions": "Naive-Hier (MiddleOut)",
        "AutoARIMA/MiddleOut_middle_level-estado/mesorregiao_top_down_method-forecast_proportions": "ARIMA-Hier (MiddleOut)",
        "AutoETS/MiddleOut_middle_level-estado/mesorregiao_top_down_method-forecast_proportions": "ETS-Hier (MiddleOut)",
        "SeasonalNaive/MinTrace_method-ols": "SNaive-Hier (MinTrace-OLS)",
        "Naive/MinTrace_method-ols": "Naive-Hier (MinTrace-OLS)",
        "AutoARIMA/MinTrace_method-ols": "ARIMA-Hier (MinTrace-OLS)",
        "AutoETS/MinTrace_method-ols": "ETS-Hier (MinTrace-OLS)",
        "SeasonalNaive/MinTrace_method-wls_struct": "SNaive-Hier (MinTrace-WLS)",
        "Naive/MinTrace_method-wls_struct": "Naive-Hier (MinTrace-WLS)",
        "AutoARIMA/MinTrace_method-wls_struct": "ARIMA-Hier (MinTrace-WLS)",
        "AutoETS/MinTrace_method-wls_struct": "ETS-Hier (MinTrace-WLS)",
        "SeasonalNaive/MinTrace_method-mint_shrink": "SNaive-Hier (MinTrace-Shrink)",
        "Naive/MinTrace_method-mint_shrink": "Naive-Hier (MinTrace-Shrink)",
        "AutoARIMA/MinTrace_method-mint_shrink": "ARIMA-Hier (MinTrace-Shrink)",
        "AutoETS/MinTrace_method-mint_shrink": "ETS-Hier (MinTrace-Shrink)",
        "LightGBM_Global": "LightGBM-Global",
        "NHITS_Global": "NHITS-Global",
        "SARIMA_Global": "SARIMA-Global",
        "ETS_Global": "ETS-Global",
        "Naive_Global": "Naive-Global (baseline)",
        "SNaive_Global": "SNaive-Global (baseline)",
        "Prophet_Global": "Prophet-Global",
    }

    def friendly_name(col):
        return name_map.get(col, col)

    def model_tipo(col):
        if col in ("Naive_Global", "SNaive_Global", "SeasonalNaive", "Naive"):
            return "Baseline"
        if col in hier_model_cols:
            return "Hierárquico"
        return "Global"

    scales = (
        Y_train.groupby(["unique_id", "origin"])["y"]
        .apply(lambda s: seasonal_naive_scale(s.values, m=SEASON_LENGTH))
        .reset_index()
    )
    scales[["mae_scale", "mse_scale"]] = pd.DataFrame(scales["y"].tolist(), index=scales.index)
    scales = scales.drop(columns="y")

    Y_all = Y_all.merge(scales, on=["unique_id", "origin"], how="left")
    Y_all["nivel"] = Y_all["unique_id"].map(level_of_id)

    records = []
    for col in model_cols:
        if col not in Y_all.columns:
            continue
        sub = Y_all[["unique_id", "ds", "origin", "nivel", "y", "mae_scale", "mse_scale", col]].dropna(subset=[col, "y"])
        if sub.empty:
            continue
        err = sub["y"] - sub[col]
        sub = sub.assign(
            abs_err=err.abs(),
            sq_err=err ** 2,
            ase=err.abs() / sub["mae_scale"],
            sse_scaled=(err ** 2) / sub["mse_scale"],
            modelo=friendly_name(col),
            tipo=model_tipo(col),
        )
        records.append(sub)

    long_df = pd.concat(records, ignore_index=True)
    long_df = long_df.replace([np.inf, -np.inf], np.nan)
    long_df.to_parquet(f"{OUT_DIR}/erros_long_format.parquet")

    agg_level = (
        long_df.groupby(["modelo", "tipo", "nivel"])
        .agg(
            MAE=("abs_err", "mean"),
            RMSE=("sq_err", lambda x: np.sqrt(np.mean(x))),
            MASE=("ase", "mean"),
            RMSSE=("sse_scaled", lambda x: np.sqrt(np.mean(x))),
            n_obs=("abs_err", "size"),
        )
        .reset_index()
    )
    agg_level.to_csv(f"{OUT_DIR}/metricas_por_nivel.csv", index=False)

    state_by_origin = (
        long_df[long_df["nivel"] == "Estado"]
        .groupby(["modelo", "tipo", "origin"])
        .agg(MAE=("abs_err", "mean"), RMSE=("sq_err", lambda x: np.sqrt(np.mean(x))),
             MASE=("ase", "mean"), RMSSE=("sse_scaled", lambda x: np.sqrt(np.mean(x))))
        .reset_index()
    )
    state_by_origin.to_csv(f"{OUT_DIR}/metricas_estado_por_janela.csv", index=False)

    state_summary = (
        state_by_origin.groupby(["modelo", "tipo"])
        .agg(
            MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
            MASE_mean=("MASE", "mean"), MASE_std=("MASE", "std"),
            RMSSE_mean=("RMSSE", "mean"), RMSSE_std=("RMSSE", "std"),
        )
        .reset_index()
        .sort_values("RMSSE_mean")
    )
    state_summary.to_csv(f"{OUT_DIR}/metricas_estado_resumo.csv", index=False)

    print("=== RESUMO Estado (média ± desvio-padrão entre as 5 janelas), ordenado por RMSSE ===")
    print(state_summary.round(3).to_string(index=False))

    print("\n=== Métricas por nível hierárquico (Estado / Mesorregião / Município) ===")
    print(agg_level.sort_values(["nivel", "RMSSE"]).round(3).to_string(index=False))

    return long_df, agg_level, state_summary, state_by_origin


if __name__ == "__main__":
    main()
