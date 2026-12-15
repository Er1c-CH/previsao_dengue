"""
Configuração central do pipeline de previsão de dengue - PE.

Validação: rolling-origin (expanding window), 5 origens não sobrepostas,
horizonte H=12 meses cada — padrão de avaliação em forecasting comparativo
(Hyndman & Athanasopoulos, cap. 5.10; Bergmeir & Benítez, 2012).

    Origem 1: treino ...-2020-12 | teste 2021-01 a 2021-12
    Origem 2: treino ...-2021-12 | teste 2022-01 a 2022-12
    Origem 3: treino ...-2022-12 | teste 2023-01 a 2023-12
    Origem 4: treino ...-2023-12 | teste 2024-01 a 2024-12
    Origem 5: treino ...-2024-12 | teste 2025-01 a 2025-12 (mesma janela usada antes)
"""
import pandas as pd

OUT_DIR = "/home/claude/dengue_forecast"
H = 12
SEASON_LENGTH = 12

ORIGINS = [
    {"name": "origin_2021", "train_end": "2020-12-31", "test_start": "2021-01-31", "test_end": "2021-12-31"},
    {"name": "origin_2022", "train_end": "2021-12-31", "test_start": "2022-01-31", "test_end": "2022-12-31"},
    {"name": "origin_2023", "train_end": "2022-12-31", "test_start": "2023-01-31", "test_end": "2023-12-31"},
    {"name": "origin_2024", "train_end": "2023-12-31", "test_start": "2024-01-31", "test_end": "2024-12-31"},
    {"name": "origin_2025", "train_end": "2024-12-31", "test_start": "2025-01-31", "test_end": "2025-12-31"},
]

for o in ORIGINS:
    o["train_end"] = pd.Timestamp(o["train_end"])
    o["test_start"] = pd.Timestamp(o["test_start"])
    o["test_end"] = pd.Timestamp(o["test_end"])
