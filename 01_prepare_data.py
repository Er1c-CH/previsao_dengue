"""
Preparação dos dados de dengue - Pernambuco
Monta a estrutura hierárquica: Total (Estado) -> Mesorregião -> Município
"""
import pandas as pd
import numpy as np
from hierarchicalforecast.utils import aggregate

RAW_PATH = "/mnt/user-data/uploads/dataset.csv"
OUT_DIR = "/home/claude/dengue_forecast"

def main():
    df = pd.read_csv(RAW_PATH)
    df["data"] = pd.to_datetime(df["data"])

    print(f"Linhas brutas: {len(df)}")

    # Remove 2008 (ano sem notificação - todos os valores zerados) e 2026 (dados
    # incompletos por atraso de notificação - cauda direita truncada)
    antes = len(df)
    df = df[(df["data"].dt.year != 2008) & (df["data"].dt.year != 2026)]
    print(f"Linhas após remover 2008 e 2026: {len(df)} (removidas: {antes - len(df)})")

    # Agrega duplicatas (mesmo municipio+data com múltiplos registros -> soma dos casos)
    df = (
        df.groupby(["data", "municipio", "mesorregiao"], as_index=False)["casos"]
        .sum()
    )
    print(f"Linhas após dedup (soma por data+municipio): {len(df)}")

    # Checagem de consistência: todo municipio deve ter mesma mesorregiao sempre
    check = df.groupby("municipio")["mesorregiao"].nunique()
    assert (check == 1).all(), "Município associado a mais de uma mesorregião!"

    # Checagem de cobertura temporal completa
    n_dates = df["data"].nunique()
    counts = df.groupby("municipio")["data"].nunique()
    assert (counts == n_dates).all(), "Há município com meses faltantes!"
    print(f"Meses: {n_dates} | Municípios: {df['municipio'].nunique()} | Mesorregiões: {df['mesorregiao'].nunique()}")

    # Formato exigido pelo hierarchicalforecast: bottom level = municipio (unique_id), ds, y
    df_bottom = df.rename(columns={"municipio": "municipio_uid", "data": "ds", "casos": "y"})
    df_bottom["estado"] = "Pernambuco"
    df_bottom = df_bottom[["estado", "mesorregiao", "municipio_uid", "ds", "y"]]

    # Inclui nível "estado" (Total) explicitamente para termos o nó de topo da hierarquia
    spec = [
        ["estado"],
        ["estado", "mesorregiao"],
        ["estado", "mesorregiao", "municipio_uid"],
    ]

    Y_df, S_df, tags = aggregate(df=df_bottom, spec=spec)
    # Y_df: colunas unique_id, ds, y -- todos os níveis (Total, Mesorregiao, Mesorregiao/Municipio)
    # S_df: matriz de soma (summing matrix)
    # tags: dict com os unique_ids de cada nível

    print("\nNíveis da hierarquia (tags):")
    for k, v in tags.items():
        print(f"  {k}: {len(v)} séries")

    Y_df.to_parquet(f"{OUT_DIR}/Y_df.parquet")
    S_df.to_parquet(f"{OUT_DIR}/S_df.parquet")
    import pickle
    with open(f"{OUT_DIR}/tags.pkl", "wb") as f:
        pickle.dump(tags, f)

    print("\nSalvo: Y_df.parquet, S_df.parquet, tags.pkl")
    print(Y_df.head())
    print(Y_df["unique_id"].nunique(), "séries totais na hierarquia")

if __name__ == "__main__":
    main()
