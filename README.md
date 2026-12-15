# Previsão hierárquica de casos de dengue em Pernambuco
 
Código do Trabalho de Conclusão de Curso *[PREENCHER: título oficial]* (UPE, Garanhuns), de Eric Carvalho Herculano, orientado pelo Prof. Eraylson Galdino da Silva.
 
O trabalho compara três estratégias de previsão dos casos mensais de dengue em Pernambuco, organizados em uma hierarquia de três níveis: **Estado (1) → mesorregiões (5) → municípios (185)**, num total de 191 séries.
 
| Estratégia | Modelos | Como se obtêm os níveis superiores |
| --- | --- | --- |
| Locais com reconciliação | ETS, ARIMA, Naive, Seasonal Naive (uma série por vez) | Bottom-Up, Top-Down, Middle-Out e MinT (OLS, WLS estrutural e shrinkage) |
| Globais | LightGBM e NHITS, treinados no painel dos 185 municípios | Soma das previsões municipais (coerente por construção) |
| Diretos no Estado | Prophet, SARIMA e ETS aplicados só à série estadual | Não há previsão nos níveis inferiores |
 
## Dados
 
- **Fonte:** casos de dengue do DATASUS, de 2007 a 2025. *[PREENCHER: sistema e tabela consultados, filtros, definição de caso, variável de data e data da consulta]*
- **Arquivo de entrada:** `data/dataset.csv`, com as colunas `data` (mês), `municipio`, `mesorregiao` e `casos`, uma linha por município e mês. O arquivo já traz todos os pares município-mês, com zero onde não houve notificação.
- **Tratamento** (`01_prepare_data.py`): remove 2008 (sem notificação, zero em todas as linhas) e 2026 (registros incompletos por atraso de notificação); soma os casos de linhas repetidas com a mesma data, município e mesorregião; verifica que cada município pertence a uma única mesorregião e que não faltam meses.
- *[PREENCHER: se os dados puderem ser redistribuídos, indique onde ficam; caso contrário, explique como recriar o `dataset.csv`.]*
 
## Requisitos
 
- Python 3.12 (execução em CPU)
- Bibliotecas principais, nas versões usadas:
 
| Biblioteca | Versão |
| --- | --- |
| StatsForecast | 2.1.1 |
| MLForecast | 1.1.0 |
| HierarchicalForecast | 1.5.1 |
| NeuralForecast | 3.2.2 |
 
- Também são usados `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `lightgbm`, `prophet`, `scipy` e `matplotlib`. As versões exatas estão em `requirements.txt`. *[PREENCHER: gere com `pip freeze > requirements.txt`]*
 
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
 
## Configuração de caminhos
 
Antes de executar, ajuste estes caminhos, que estão escritos no código:
 
| Arquivo | O que alterar |
| --- | --- |
| `00_config.py` | `OUT_DIR`: pasta onde os resultados são gravados |
| `01_prepare_data.py` | `RAW_PATH`: caminho do `dataset.csv`; `OUT_DIR` |
| `02_hierarchical_models.py`, `03_global_models.py`, `04_consolidate_evaluate.py` | caminho do `00_config.py` na chamada `spec_from_file_location` |
| `05_plots.py`, `06_erro_mensal.py` | `OUT_DIR` |
 
## Como executar
 
Rode os scripts nesta ordem, a partir da pasta do projeto. O `00_config.py` é importado pelos demais e não é executado.
 
```bash
python 01_prepare_data.py          # limpeza e construção da hierarquia
python 03a_hyperparam_search.py    # busca de hiperparâmetros por janela
python 02_hierarchical_models.py   # modelos locais e reconciliação
python 03_global_models.py         # modelos globais e diretos no Estado
python 04_consolidate_evaluate.py  # métricas
python 05_plots.py                 # figuras
python 06_erro_mensal.py           # correlações e viés no Estado
```
 
A busca de hiperparâmetros (`03a`) precisa rodar antes do `03_global_models.py`, porque ele lê o arquivo `best_hyperparams_per_origin.json` que ela gera. Sem esse arquivo, o `03` usa valores-padrão e avisa no console.
 
## Validação
 
Origem móvel com janela expansiva, cinco janelas de teste, horizonte de 12 meses.
 
| Janela | Treino até | Teste |
| --- | --- | --- |
| origin_2021 | dez/2020 | jan a dez/2021 |
| origin_2022 | dez/2021 | jan a dez/2022 |
| origin_2023 | dez/2022 | jan a dez/2023 |
| origin_2024 | dez/2023 | jan a dez/2024 |
| origin_2025 | dez/2024 | jan a dez/2025 |
 
Os hiperparâmetros de LightGBM, NHITS e Prophet são escolhidos em cada janela por busca aleatória aninhada, com 3 dobras internas. AutoARIMA e AutoETS escolhem ordem e componentes por AICc.
 
## Métricas
 
MAE, RMSE, MASE e RMSSE, em cada nível e em cada janela. O MASE e o RMSSE usam como escala o erro do Seasonal Naive (período 12) dentro do treino da mesma série e janela.
 
- **Estado:** métricas calculadas por janela, depois média e desvio-padrão entre as cinco janelas.
- **Mesorregiões e municípios:** valores agrupados sobre todas as séries, meses e janelas.
- **Denominador zero:** quando a escala de uma série no treino é zero (série sem variação sazonal), o erro escalado vira NaN e a observação é ignorada nas médias. *[PREENCHER: número de séries afetadas por janela]*
- MAPE e sMAPE não são usadas, porque 49,6% das observações municipais são zero.
 
## Saídas
 
Gravadas em `OUT_DIR`:
 
| Arquivo | Conteúdo |
| --- | --- |
| `Y_df.parquet`, `S_df.parquet`, `tags.pkl` | séries, matriz de soma S (191 × 185) e níveis da hierarquia |
| `best_hyperparams_per_origin.json` | hiperparâmetros por janela |
| `Y_rec_all_origins.parquet` | previsões dos modelos locais, reconciliadas e não reconciliadas |
| `Y_hat_global_all_origins.parquet` | previsões dos modelos globais e diretos |
| `Y_test_all_origins.parquet`, `Y_train_all_origins.parquet` | observações de teste e treino por janela |
| `erros_long_format.parquet` | erro de cada observação, modelo e janela |
| `metricas_por_nivel.csv` | métricas por modelo e nível |
| `metricas_estado_por_janela.csv`, `metricas_estado_resumo.csv` | métricas do Estado por janela e média ± desvio-padrão |
| `fig*.png` | figuras |
 
## Reprodutibilidade
 
- Semente aleatória 42 em todas as etapas.
- A execução é em CPU. Os modelos neurais (NHITS) podem variar ligeiramente entre máquinas ou versões de bibliotecas. *[PREENCHER: confirmar]*
- Tempo aproximado de execução: *[PREENCHER]*.
 
## Estrutura do projeto
 
```
.
├── 00_config.py
├── 01_prepare_data.py
├── 02_hierarchical_models.py
├── 03_global_models.py
├── 03a_hyperparam_search.py
├── 04_consolidate_evaluate.py
├── 05_plots.py
├── 06_erro_mensal.py
├── data/
│   └── dataset.csv
├── requirements.txt
└── README.md
```
