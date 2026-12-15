"""
Busca sistemática de hiperparâmetros — VERSÃO CORRIGIDA.

Correções em relação à versão anterior, seguindo recomendações da
literatura de avaliação de forecasting (Cerqueira, Torgo & Mozetič, 2020,
"Evaluating time series forecasting models", Machine Learning; Hewamalage,
Ackermann & Bergmeir, 2023, "Forecast evaluation for data scientists:
common pitfalls and best practices", Data Mining and Knowledge Discovery):

  1) ROTINAS NATIVAS DE CV: em vez de loop manual, usa
     `MLForecast.cross_validation` (LightGBM) e
     `NeuralForecast.cross_validation` (NHITS) — implementações testadas das
     próprias bibliotecas, com `refit=True` (reestima o modelo a cada
     janela, não só reprevê).
  2) MAIS DOBRAS INTERNAS: 3 dobras (antes: 2), non-overlapping,
     expanding window (`step_size=h`).
  3) RE-TUNING POR JANELA EXTERNA: a busca é refeita para CADA uma das 5
     janelas externas (2021 a 2025), usando somente os dados de treino
     disponíveis até aquela janela — em vez de uma única busca "congelada"
     em 2020 e aplicada a todas. Isso é o desenho de nested rolling-origin
     CV recomendado por Tashman (2000) e retomado por Hewamalage et al.
     (2023).

Prophet não tem rotina de cross_validation compatível com essa API (é uma
biblioteca à parte), então mantém loop manual — mas também com 3 dobras e
também refeito por janela externa.

AutoARIMA/AutoETS continuam fora da busca: já fazem seleção automática de
ordem/componentes via menor AICc.
"""
import pandas as pd
import numpy as np
import pickle
import json
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import ParameterSampler

import importlib.util
spec = importlib.util.spec_from_file_location("config", "/home/claude/dengue_forecast/00_config.py")
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

OUT_DIR = config.OUT_DIR
SEASON_LENGTH = config.SEASON_LENGTH
H = config.H
ORIGINS = config.ORIGINS

INTERNAL_N_WINDOWS = 3   # dobras internas (antes: 2)
N_ITER_LGBM = 6
N_ITER_NHITS = 2          # reduzido por custo/memória computacional (refit=True x 3 dobras x 5 janelas externas)
N_ITER_PROPHET = 5
RANDOM_STATE = 42


def mase_from_cv(cv_df, model_col, train_bottom_or_state, id_col="unique_id"):
    """Calcula o MASE médio entre as dobras de um resultado de cross_validation
    (nativo mlforecast/neuralforecast), agregando ao nível Estado (soma das
    séries de município por ds/cutoff) e escalando pelo SeasonalNaive dentro
    do treino disponível em cada dobra (dados < cutoff)."""
    scores = []
    for cutoff, cv_fold in cv_df.groupby("cutoff"):
        state_pred = cv_fold.groupby("ds")[model_col].sum()
        state_real = cv_fold.groupby("ds")["y"].sum()
        train_hist = train_bottom_or_state[train_bottom_or_state["ds"] <= cutoff]
        train_state = train_hist.groupby("ds")["y"].sum().sort_index().values
        if len(train_state) <= SEASON_LENGTH:
            continue
        scale = np.mean(np.abs(train_state[SEASON_LENGTH:] - train_state[:-SEASON_LENGTH]))
        if scale == 0 or np.isnan(scale):
            continue
        common = state_pred.index.intersection(state_real.index)
        err = np.mean(np.abs(state_real.loc[common].values - state_pred.loc[common].values))
        scores.append(err / scale)
    return np.nanmean(scores) if scores else np.nan


# ============================================================
# LightGBM Global — via MLForecast.cross_validation (nativo)
# ============================================================
def search_lgbm_for_origin(Y_train_bottom):
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean, RollingStd
    from mlforecast.target_transforms import GlobalSklearnTransformer
    from sklearn.preprocessing import FunctionTransformer
    from lightgbm import LGBMRegressor

    log1p_t = GlobalSklearnTransformer(FunctionTransformer(func=np.log1p, inverse_func=np.expm1))
    param_space = {
        "num_leaves": [15, 31, 63],
        "learning_rate": [0.02, 0.05, 0.1],
        "n_estimators": [200, 400, 600],
        "min_child_samples": [5, 10, 20],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
    }
    sampler = list(ParameterSampler(param_space, n_iter=N_ITER_LGBM, random_state=RANDOM_STATE))

    results = []
    for i, params in enumerate(sampler):
        fcst = MLForecast(
            models={"m": LGBMRegressor(
                n_estimators=int(params["n_estimators"]), num_leaves=int(params["num_leaves"]),
                learning_rate=params["learning_rate"], min_child_samples=int(params["min_child_samples"]),
                subsample=params["subsample"], colsample_bytree=params["colsample_bytree"],
                objective="tweedie", tweedie_variance_power=1.3, verbosity=-1, random_state=RANDOM_STATE,
            )},
            freq="ME", lags=[1, 2, 3, 6, 12],
            lag_transforms={1: [RollingMean(window_size=3), RollingMean(window_size=6), RollingStd(window_size=3)],
                             12: [RollingMean(window_size=12)]},
            date_features=["month"], target_transforms=[log1p_t],
        )
        cv_df = fcst.cross_validation(
            Y_train_bottom, n_windows=INTERNAL_N_WINDOWS, h=H, step_size=H,
            id_col="unique_id", time_col="ds", target_col="y",
            refit=True, validate_data=False,
        )
        cv_df["m"] = cv_df["m"].clip(lower=0)
        score = mase_from_cv(cv_df, "m", Y_train_bottom)
        print(f"    LGBM [{i+1}/{len(sampler)}] {params} -> MASE={score:.4f}")
        results.append({**params, "mase": score})

    results_df = pd.DataFrame(results).sort_values("mase").reset_index(drop=True)
    return results_df.iloc[0].to_dict(), results_df


# ============================================================
# NHITS Global — via NeuralForecast.cross_validation (nativo)
# ============================================================
def search_nhits_for_origin(Y_train_bottom):
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NHITS
    import torch
    torch.set_float32_matmul_precision("medium")

    param_space = {
        "learning_rate": [1e-3, 5e-3, 1e-2],
        "input_size": [12, 24, 36],
        "max_steps": [100, 150],
    }
    sampler = list(ParameterSampler(param_space, n_iter=N_ITER_NHITS, random_state=RANDOM_STATE))

    results = []
    for i, params in enumerate(sampler):
        max_steps = int(params["max_steps"])
        model = NHITS(
            h=H, input_size=int(params["input_size"]), max_steps=max_steps,
            learning_rate=params["learning_rate"], val_check_steps=max_steps,
            early_stop_patience_steps=-1, scaler_type="robust", random_seed=RANDOM_STATE,
            accelerator="cpu", logger=False, enable_progress_bar=False,
        )
        nf = NeuralForecast(models=[model], freq="ME")
        cv_df = nf.cross_validation(
            df=Y_train_bottom[["unique_id", "ds", "y"]],
            n_windows=INTERNAL_N_WINDOWS, step_size=H, refit=True,
        )
        cv_df["NHITS"] = cv_df["NHITS"].clip(lower=0)
        score = mase_from_cv(cv_df, "NHITS", Y_train_bottom)
        print(f"    NHITS [{i+1}/{len(sampler)}] {params} -> MASE={score:.4f}")
        results.append({**params, "mase": score})

    results_df = pd.DataFrame(results).sort_values("mase").reset_index(drop=True)
    return results_df.iloc[0].to_dict(), results_df


# ============================================================
# Prophet (Estado) — loop manual (sem CV nativo compatível), 3 dobras
# ============================================================
def make_cutoffs(train_end, n_windows, h):
    return [train_end - pd.DateOffset(months=h * k) for k in range(n_windows, 0, -1)]


def search_prophet_for_origin(Y_train_state, train_end):
    from prophet import Prophet

    cutoffs = make_cutoffs(train_end, INTERNAL_N_WINDOWS, H)
    param_space = {
        "changepoint_prior_scale": [0.01, 0.05, 0.1, 0.5],
        "seasonality_prior_scale": [1, 5, 10],
    }
    sampler = list(ParameterSampler(param_space, n_iter=N_ITER_PROPHET, random_state=RANDOM_STATE))

    results = []
    for i, params in enumerate(sampler):
        scores = []
        for cutoff in cutoffs:
            train = Y_train_state[Y_train_state["ds"] <= cutoff][["ds", "y"]]
            val = Y_train_state[(Y_train_state["ds"] > cutoff) & (Y_train_state["ds"] <= cutoff + pd.DateOffset(months=H))]
            if len(train) <= SEASON_LENGTH or val.empty:
                continue
            m = Prophet(
                growth="flat", yearly_seasonality=8, weekly_seasonality=False, daily_seasonality=False,
                seasonality_mode="multiplicative",
                changepoint_prior_scale=params["changepoint_prior_scale"],
                seasonality_prior_scale=params["seasonality_prior_scale"],
            )
            m.fit(train)
            future = m.make_future_dataframe(periods=H, freq="ME")
            fcst_p = m.predict(future)
            pred = fcst_p[["ds", "yhat"]].tail(H).set_index("ds")["yhat"].clip(lower=0)
            real = val.set_index("ds")["y"]
            common = pred.index.intersection(real.index)
            train_arr = train["y"].values
            scale = np.mean(np.abs(train_arr[SEASON_LENGTH:] - train_arr[:-SEASON_LENGTH]))
            if scale == 0 or len(common) == 0:
                continue
            err = np.mean(np.abs(real.loc[common].values - pred.loc[common].values))
            scores.append(err / scale)
        score = np.nanmean(scores) if scores else np.nan
        print(f"    Prophet [{i+1}/{len(sampler)}] {params} -> MASE={score:.4f}")
        results.append({**params, "mase": score})

    results_df = pd.DataFrame(results).sort_values("mase").reset_index(drop=True)
    return results_df.iloc[0].to_dict(), results_df


def main():
    import sys
    Y_df = pd.read_parquet(f"{OUT_DIR}/Y_df.parquet").sort_values(["unique_id", "ds"]).reset_index(drop=True)
    with open(f"{OUT_DIR}/tags.pkl", "rb") as f:
        tags = pickle.load(f)
    municipio_ids = tags["estado/mesorregiao/municipio_uid"]
    Y_bottom_all = Y_df[Y_df["unique_id"].isin(municipio_ids)].copy()
    Y_state_all = Y_df[Y_df["unique_id"] == "Pernambuco"].copy()

    # Se um nome de janela for passado por linha de comando, processa SÓ essa
    # janela (isola em processo próprio -- evita acúmulo de memória do
    # PyTorch Lightning entre janelas observado ao rodar tudo num único
    # processo longo). Sem argumento, roda todas sequencialmente (modo antigo).
    target_origins = ORIGINS
    if len(sys.argv) > 1:
        target_origins = [o for o in ORIGINS if o["name"] == sys.argv[1]]
        if not target_origins:
            raise ValueError(f"Janela '{sys.argv[1]}' não encontrada em ORIGINS")

    all_best = {}
    all_search_logs = []

    for origin in target_origins:
        train_end = origin["train_end"]
        print(f"\n=== Busca de hiperparâmetros | Janela externa: {origin['name']} (treino até {train_end.date()}) ===")

        Y_train_bottom = Y_bottom_all[Y_bottom_all["ds"] <= train_end][["unique_id", "ds", "y"]].reset_index(drop=True)
        Y_train_state = Y_state_all[Y_state_all["ds"] <= train_end][["unique_id", "ds", "y"]].reset_index(drop=True)

        print("  [LightGBM]")
        best_lgbm, res_lgbm = search_lgbm_for_origin(Y_train_bottom)
        print("  [NHITS]")
        best_nhits, res_nhits = search_nhits_for_origin(Y_train_bottom)
        print("  [Prophet]")
        best_prophet, res_prophet = search_prophet_for_origin(Y_train_state, train_end)

        all_best[origin["name"]] = {
            "lgbm": {k: v for k, v in best_lgbm.items() if k != "mase"},
            "nhits": {k: v for k, v in best_nhits.items() if k != "mase"},
            "prophet": {k: v for k, v in best_prophet.items() if k != "mase"},
            "inner_cv_mase": {"lgbm": best_lgbm["mase"], "nhits": best_nhits["mase"], "prophet": best_prophet["mase"]},
        }

        for name, df_ in [("lgbm", res_lgbm), ("nhits", res_nhits), ("prophet", res_prophet)]:
            df_ = df_.copy()
            df_["modelo"] = name
            df_["origin"] = origin["name"]
            all_search_logs.append(df_)

        print(f"  Melhor LightGBM: {all_best[origin['name']]['lgbm']}")
        print(f"  Melhor NHITS: {all_best[origin['name']]['nhits']}")
        print(f"  Melhor Prophet: {all_best[origin['name']]['prophet']}")

        # Checkpoint por janela (não perde progresso se o processo cair)
        checkpoint_path = f"{OUT_DIR}/checkpoint_{origin['name']}.json"
        with open(checkpoint_path, "w") as f:
            json.dump(all_best[origin["name"]], f, indent=2, default=float)
        print(f"  [checkpoint salvo: {checkpoint_path}]")

    log_df = pd.concat(all_search_logs, ignore_index=True) if all_search_logs else pd.DataFrame()
    if len(target_origins) == 1:
        log_df.to_csv(f"{OUT_DIR}/search_log_{target_origins[0]['name']}.csv", index=False)
    else:
        with open(f"{OUT_DIR}/best_hyperparams_per_origin.json", "w") as f:
            json.dump(all_best, f, indent=2, default=float)
        log_df.to_csv(f"{OUT_DIR}/search_log_per_origin.csv", index=False)

    print("\n=== Hiperparâmetros selecionados ===")
    print(json.dumps(all_best, indent=2, default=float))


if __name__ == "__main__":
    main()
