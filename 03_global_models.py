"""
Modelos Globais com validação rolling-origin (5 janelas de teste).

  - LightGBM Global (painel de 185 municípios, log1p + objetivo tweedie,
    features de lag/rolling/calendário)
  - NHITS Global (neuralforecast — rede neural treinada sobre o painel de
    185 séries simultaneamente; literatura de "global deep learning models",
    Challu et al. 2023)
  - SARIMA / ETS / Prophet ajustados DIRETAMENTE na série do Estado
    (benchmark univariado clássico, sem informação da hierarquia)
  - Naive / SeasonalNaive diretos no Estado (baseline)

Correção do Prophet: o modelo estava zerando previsões nos meses finais do
horizonte. Causa: crescimento linear padrão sem amortecimento, com forte
sazonalidade multiplicativa em série de contagem esparsa. Ajuste: usa
crescimento 'flat' (sem tendência extrapolada) e sazonalidade multiplicativa,
mais adequado para séries de contagem sem tendência estrutural de longo prazo.

Hiperparâmetros de LightGBM, NHITS e Prophet: selecionados via busca
sistemática re-executada PARA CADA JANELA EXTERNA (nested rolling-origin CV,
3 dobras internas) em 03a_hyperparam_search.py, carregados de
best_hyperparams_per_origin.json (um conjunto de hiperparâmetros por janela,
não mais um único fixo para todas). Caso o arquivo não exista, cai para
valores-padrão e avisa no console.
AutoARIMA/AutoETS não usam busca externa: já fazem seleção automática de
ordem/componentes via menor AICc.
"""
import pandas as pd
import numpy as np
import pickle
import json
import os
import warnings
warnings.filterwarnings("ignore")

from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean, RollingStd
from mlforecast.target_transforms import GlobalSklearnTransformer
from sklearn.preprocessing import FunctionTransformer
from lightgbm import LGBMRegressor

from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, Naive, SeasonalNaive

import importlib.util
spec = importlib.util.spec_from_file_location("config", "/home/claude/dengue_forecast/00_config.py")
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

OUT_DIR = config.OUT_DIR
H = config.H
SEASON_LENGTH = config.SEASON_LENGTH
ORIGINS = config.ORIGINS

log1p_transformer = GlobalSklearnTransformer(
    FunctionTransformer(func=np.log1p, inverse_func=np.expm1)
)

DEFAULT_PARAMS = {
    "lgbm": {"num_leaves": 31, "learning_rate": 0.04, "n_estimators": 400,
              "min_child_samples": 10, "subsample": 0.8, "colsample_bytree": 0.8},
    "nhits": {"input_size": 24, "max_steps": 200, "learning_rate": 1e-3},
    "prophet": {"changepoint_prior_scale": 0.05, "seasonality_prior_scale": 10},
}

params_per_origin_path = f"{OUT_DIR}/best_hyperparams_per_origin.json"
if os.path.exists(params_per_origin_path):
    with open(params_per_origin_path) as f:
        BEST_PARAMS_PER_ORIGIN = json.load(f)
    print(f"[hiperparâmetros] Carregados por janela de {params_per_origin_path} "
          f"(busca sistemática re-executada por janela externa)")
else:
    BEST_PARAMS_PER_ORIGIN = None
    print("[hiperparâmetros] best_hyperparams_per_origin.json não encontrado — "
          "usando valores-padrão fixos para todas as janelas. Rode "
          "03a_hyperparam_search.py antes para busca sistemática por janela.")


def get_params(origin_name):
    if BEST_PARAMS_PER_ORIGIN is not None and origin_name in BEST_PARAMS_PER_ORIGIN:
        return BEST_PARAMS_PER_ORIGIN[origin_name]
    return DEFAULT_PARAMS


def fit_lgbm_global(Y_train_bottom, H, lgbm_params):
    fcst = MLForecast(
        models={
            "LightGBM_Global": LGBMRegressor(
                n_estimators=int(lgbm_params["n_estimators"]),
                num_leaves=int(lgbm_params["num_leaves"]),
                learning_rate=lgbm_params["learning_rate"],
                min_child_samples=int(lgbm_params["min_child_samples"]),
                objective="tweedie",
                tweedie_variance_power=1.3,
                subsample=lgbm_params["subsample"],
                colsample_bytree=lgbm_params["colsample_bytree"],
                verbosity=-1,
                random_state=42,
            )
        },
        freq="ME",
        lags=[1, 2, 3, 6, 12],
        lag_transforms={
            1: [RollingMean(window_size=3), RollingMean(window_size=6), RollingStd(window_size=3)],
            12: [RollingMean(window_size=12)],
        },
        date_features=["month"],
        target_transforms=[log1p_transformer],
    )
    fcst.fit(
        Y_train_bottom, id_col="unique_id", time_col="ds", target_col="y",
        validate_data=False,
    )
    Y_hat = fcst.predict(H)
    Y_hat["LightGBM_Global"] = Y_hat["LightGBM_Global"].clip(lower=0)
    return Y_hat


def fit_nhits_global(Y_train_bottom, H, nhits_params):
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NHITS
    import torch
    torch.set_float32_matmul_precision("medium")

    max_steps = int(nhits_params["max_steps"])
    model = NHITS(
        h=H,
        input_size=int(nhits_params["input_size"]),
        max_steps=max_steps,
        learning_rate=nhits_params["learning_rate"],
        val_check_steps=max_steps,
        early_stop_patience_steps=-1,
        scaler_type="robust",
        random_seed=42,
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
    )
    nf = NeuralForecast(models=[model], freq="ME")
    df = Y_train_bottom.rename(columns={"unique_id": "unique_id", "ds": "ds", "y": "y"})
    nf.fit(df=df[["unique_id", "ds", "y"]])
    Y_hat = nf.predict()
    Y_hat = Y_hat.rename(columns={"NHITS": "NHITS_Global"})
    Y_hat["NHITS_Global"] = Y_hat["NHITS_Global"].clip(lower=0)
    return Y_hat


def fit_prophet_state(Y_train_state, H, prophet_params):
    from prophet import Prophet
    dfp = Y_train_state[["ds", "y"]].copy()
    m = Prophet(
        growth="flat",
        yearly_seasonality=8,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=prophet_params["changepoint_prior_scale"],
        seasonality_prior_scale=prophet_params["seasonality_prior_scale"],
    )
    m.fit(dfp)
    future = m.make_future_dataframe(periods=H, freq="ME")
    fcst_p = m.predict(future)
    out = fcst_p[["ds", "yhat"]].tail(H).reset_index(drop=True)
    out["unique_id"] = "Pernambuco"
    out = out.rename(columns={"yhat": "Prophet_Global"})
    out["Prophet_Global"] = out["Prophet_Global"].clip(lower=0)
    return out


def run_origin(Y_df, municipio_ids, mesorregiao_map, origin):
    train_end = origin["train_end"]

    Y_bottom = Y_df[Y_df["unique_id"].isin(municipio_ids)].copy()
    Y_train_bottom = Y_bottom[Y_bottom["ds"] <= train_end][["unique_id", "ds", "y"]].reset_index(drop=True)

    Y_state = Y_df[Y_df["unique_id"] == "Pernambuco"].copy()
    Y_train_state = Y_state[Y_state["ds"] <= train_end][["unique_id", "ds", "y"]].reset_index(drop=True)

    full_level_frames = []  # previsões em TODOS os níveis (LightGBM, NHITS)
    state_level_frames = []  # previsões só no Estado (SARIMA, ETS, Naive, SNaive, Prophet)

    def expand_to_hierarchy(df_municipio, value_col):
        """A partir de previsões no nível município, gera também os níveis
        mesorregião (soma) e estado (soma total), retornando um único df
        long com unique_id cobrindo os 3 níveis."""
        df_municipio = df_municipio.copy()
        df_mun = df_municipio[["unique_id", "ds", value_col]].copy()

        df_meso = df_municipio.copy()
        df_meso["unique_id"] = df_meso["unique_id"].map(mesorregiao_map)
        df_meso = df_meso.groupby(["unique_id", "ds"], as_index=False)[value_col].sum()

        df_est = df_municipio.groupby("ds", as_index=False)[value_col].sum()
        df_est["unique_id"] = "Pernambuco"

        return pd.concat([df_est, df_meso, df_mun], ignore_index=True)[["unique_id", "ds", value_col]]

    # 1) LightGBM Global -> todos os níveis
    print("  [LightGBM Global]")
    params = get_params(origin["name"])
    Y_hat_lgbm = fit_lgbm_global(Y_train_bottom, H, params["lgbm"])
    full_level_frames.append(expand_to_hierarchy(Y_hat_lgbm, "LightGBM_Global").set_index(["unique_id", "ds"]))

    # 2) NHITS Global -> todos os níveis
    print("  [NHITS Global]")
    try:
        Y_hat_nhits = fit_nhits_global(Y_train_bottom, H, params["nhits"])
        full_level_frames.append(expand_to_hierarchy(Y_hat_nhits, "NHITS_Global").set_index(["unique_id", "ds"]))
    except Exception as e:
        print(f"    NHITS falhou: {e}")

    # 3) SARIMA / ETS / Naive / SeasonalNaive direto no estado (só nível Estado)
    print("  [SARIMA/ETS/Naive/SNaive - Estado]")
    sf = StatsForecast(
        models=[AutoARIMA(season_length=SEASON_LENGTH), AutoETS(season_length=SEASON_LENGTH),
                Naive(), SeasonalNaive(season_length=SEASON_LENGTH)],
        freq="ME", n_jobs=1,
    )
    Y_hat_state = sf.forecast(df=Y_train_state, h=H)
    Y_hat_state = Y_hat_state.rename(columns={
        "AutoARIMA": "SARIMA_Global", "AutoETS": "ETS_Global",
        "Naive": "Naive_Global", "SeasonalNaive": "SNaive_Global",
    }).set_index(["unique_id", "ds"])
    state_level_frames.append(Y_hat_state)

    # 4) Prophet direto no estado (só nível Estado)
    print("  [Prophet - Estado]")
    try:
        prophet_out = fit_prophet_state(Y_train_state, H, params["prophet"])
        state_level_frames.append(prophet_out.set_index(["unique_id", "ds"]))
    except Exception as e:
        print(f"    Prophet falhou: {e}")

    full_combined = pd.concat(full_level_frames, axis=1) if full_level_frames else pd.DataFrame()
    state_combined = pd.concat(state_level_frames, axis=1) if state_level_frames else pd.DataFrame()
    combined = full_combined.join(state_combined, how="outer").reset_index()
    combined["origin"] = origin["name"]
    return combined


def main():
    Y_df = pd.read_parquet(f"{OUT_DIR}/Y_df.parquet").sort_values(["unique_id", "ds"]).reset_index(drop=True)
    with open(f"{OUT_DIR}/tags.pkl", "rb") as f:
        tags = pickle.load(f)
    municipio_ids = tags["estado/mesorregiao/municipio_uid"]
    mesorregiao_map = {uid: uid.rsplit("/", 1)[0] for uid in municipio_ids}

    all_results = []
    for origin in ORIGINS:
        print(f"\n=== Janela: {origin['name']} | treino até {origin['train_end'].date()} ===")
        combined = run_origin(Y_df, municipio_ids, mesorregiao_map, origin)
        all_results.append(combined)
        print(f"  linhas geradas: {len(combined)} | níveis: {combined['unique_id'].apply(lambda x: x.count('/')).nunique()}")

    Y_hat_global_all = pd.concat(all_results, ignore_index=True)
    Y_hat_global_all.to_parquet(f"{OUT_DIR}/Y_hat_global_all_origins.parquet")
    print("\nSalvo: Y_hat_global_all_origins.parquet")
    print(Y_hat_global_all.columns.tolist())
    print(f"Total linhas: {len(Y_hat_global_all)}")


if __name__ == "__main__":
    main()
