# Protocolo Experimental — Previsão de Casos de Dengue em Pernambuco
## Estudo Comparativo: Modelos Globais vs. Sistemas Hierárquicos

---

## 1. Objetivo

Comparar, sob validação temporal robusta, o desempenho preditivo de duas
abordagens da literatura de forecasting para séries temporais em painel:

- **Modelos globais**: ajustados diretamente sobre a série agregada do
  Estado, ou treinados conjuntamente sobre o painel de séries de município
  sem impor restrições de coerência hierárquica explícitas.
- **Sistemas hierárquicos**: previsões-base geradas em múltiplos níveis de
  agregação geográfica e reconciliadas estatisticamente para garantir
  coerência entre os níveis (soma dos municípios = mesorregião; soma das
  mesorregiões = estado).

---

## 2. Dados

| Item | Descrição |
|---|---|
| Fonte | Base fornecida pelo usuário (`dataset.csv`), registros de casos de dengue por município/mês |
| Colunas originais | `data` (último dia do mês), `municipio`, `mesorregiao`, `casos` |
| Período bruto | 2007-01 a 2026-04 |
| Granularidade | Mensal |
| Cobertura espacial | 185 municípios, agrupados em 5 mesorregiões, agregando ao total do Estado de Pernambuco |

### 2.1 Pré-processamento

1. **Deduplicação**: registros com a mesma combinação `(data, município)` e
   múltiplas linhas foram somados (`groupby().sum()`), assumindo que
   representam contagens adicionais reportadas na mesma competência.
2. **Remoção do ano de 2008**: os 12 meses de 2008 apresentavam exatamente
   zero casos em **todos** os municípios simultaneamente — indicativo de
   ausência de notificação (não de ausência real de dengue). Removido
   integralmente.
3. **Remoção do ano de 2026** (jan–abr): queda monotônica e implausível
   para o início da temporada chuvosa (348 → 70 → 3 → 1 casos), atribuída a
   **atraso de notificação / right-censoring** típico de dados de
   vigilância epidemiológica (SINAN e sistemas correlatos). Removido
   integralmente.
4. **Consequência de (2) e (3)**: a série resultante trata dezembro/2007 e
   janeiro/2009 como períodos cronologicamente consecutivos (a lacuna de
   2008 é comprimida, não interpolada). Isso é uma limitação conhecida e
   documentada — decomposições sazonais e modelos sazonais (m=12) tratam a
   série como se não houvesse hiato, o que pode introduzir leve distorção
   de fase logo na transição 2007→2009.
5. **Base final**: 2007-01 a 2025-12, **216 meses**, sem valores faltantes
   por município (cobertura de 100% dos meses em todos os 185 municípios).

---

## 3. Estrutura Hierárquica

Construída via `hierarchicalforecast.utils.aggregate` (biblioteca Nixtla),
com especificação:

```
spec = [["estado"], ["estado", "mesorregiao"], ["estado", "mesorregiao", "municipio_uid"]]
```

| Nível | Nº de séries | Identificador (`unique_id`) |
|---|---|---|
| Estado | 1 | `Pernambuco` |
| Mesorregião | 5 | `Pernambuco/<mesorregião>` |
| Município | 185 | `Pernambuco/<mesorregião>/<município>` |
| **Total** | **191 séries** | — |

A matriz de somação **S** (191×185) e o dicionário de tags por nível foram
gerados automaticamente pela mesma função e usados tanto na reconciliação
quanto na avaliação por nível.

---

## 4. Desenho de Validação: Rolling-Origin (Expanding Window)

Validação de janela única foi descartada por não sustentar conclusão
estatística (um resultado pode refletir apenas a sorte/azar de um ano
específico). Adotou-se validação com **5 origens externas não sobrepostas**,
horizonte fixo de **H = 12 meses** cada, com janela de treino em expansão:

| Origem externa | Treino (até) | Teste |
|---|---|---|
| `origin_2021` | 2020-12 | 2021-01 a 2021-12 |
| `origin_2022` | 2021-12 | 2022-01 a 2022-12 |
| `origin_2023` | 2022-12 | 2023-01 a 2023-12 |
| `origin_2024` | 2023-12 | 2024-01 a 2024-12 |
| `origin_2025` | 2024-12 | 2025-01 a 2025-12 |

Cada origem é tratada como um experimento independente: todos os modelos
(base, reconciliados e globais) são reajustados do zero em cada uma, sem
vazamento de informação futura.

---

## 5. Modelos

### 5.1 Baseline (ingênuos)

| Modelo | Definição |
|---|---|
| `Naive` | ŷ(t+h) = y(t) — repete o último valor observado |
| `SeasonalNaive` (m=12) | ŷ(t+h) = y(t+h−12) — repete o valor do mesmo mês do ano anterior |

Ajustados em **todos os níveis** da hierarquia via `statsforecast`, e
usados tanto como referência isolada quanto como entrada para reconciliação
(para checar consistência matemática do processo de reconciliação).

### 5.2 Modelos-base estatísticos (usados nos sistemas hierárquicos)

| Modelo | Biblioteca | Configuração |
|---|---|---|
| `AutoARIMA` | `statsforecast` | `season_length=12`; ordem (p,d,q)(P,D,Q) selecionada automaticamente por menor AICc (busca stepwise) |
| `AutoETS` | `statsforecast` | `season_length=12`; forma do erro/tendência/sazonalidade selecionada automaticamente por menor AICc |

**Fine-tuning**: restrito à seleção automática de ordem/componentes
intrínseca ao algoritmo "Auto*"; não passam pela busca sistemática da
seção 5.5 por já incorporarem seleção automática própria.

Ajustados nas **191 séries** de cada janela de treino (frequência mensal,
`freq="ME"`).

### 5.3 Reconciliação Hierárquica

Biblioteca `hierarchicalforecast` (Nixtla), aplicada sobre as previsões-base
de `AutoARIMA`, `AutoETS`, `Naive` e `SeasonalNaive`:

| Método | Classe | Parâmetros |
|---|---|---|
| Bottom-Up | `BottomUp()` | — |
| Top-Down | `TopDown()` | `method='forecast_proportions'` |
| Middle-Out | `MiddleOut()` | `middle_level='estado/mesorregiao'`, `top_down_method='forecast_proportions'` |
| MinTrace (OLS) | `MinTrace()` | `method='ols'` |
| MinTrace (WLS estrutural) | `MinTrace()` | `method='wls_struct'` |
| MinTrace (shrinkage) | `MinTrace()` | `method='mint_shrink'` |

Resultando em até **4 modelos-base × 6 métodos = 24 combinações**
hierárquicas, mais as 4 versões não-reconciliadas ("brutas").

### 5.4 Modelos Globais

| Modelo | Escopo | Configuração |
|---|---|---|
| `SARIMA` (AutoARIMA) | Direto na série do Estado | `season_length=12` |
| `ETS` (AutoETS) | Direto na série do Estado | `season_length=12` |
| `Prophet` | Direto na série do Estado | Hiperparâmetros selecionados por busca (seção 5.5); `growth='flat'`, `yearly_seasonality=8`, `seasonality_mode='multiplicative'` fixos |
| `LightGBM Global` | Painel de 185 municípios (1 modelo único, treinado em conjunto) | Hiperparâmetros selecionados por busca (seção 5.5); `objective='tweedie'`, `tweedie_variance_power=1.3` fixos; alvo transformado por `log1p`; *lags* [1,2,3,6,12] + médias/desvios móveis (3, 6, 12 meses) + mês do ano |
| `NHITS Global` | Painel de 185 municípios (1 rede neural única) | Hiperparâmetros selecionados por busca (seção 5.5); `scaler_type='robust'`, `accelerator='cpu'` fixos |

Previsões de `LightGBM` e `NHITS` são geradas nativamente no nível
município e agregadas por soma para mesorregião e estado (agregação
simples, sem reconciliação estatística) — por isso são avaliáveis em toda a
hierarquia, diferente dos modelos univariados (`SARIMA`, `ETS`, `Prophet`),
que só existem no nível Estado.

### 5.5 Busca Sistemática de Hiperparâmetros

Aplicada a `LightGBM Global`, `NHITS Global` e `Prophet` — os três modelos
que usam configuração não-intrinsecamente-automática. `AutoARIMA` e
`AutoETS` foram excluídos por já realizarem seleção automática de
ordem/componentes via AICc.

**Método**: Random Search (Bergstra & Bengio, 2012), com validação cruzada
temporal interna (**nested rolling-origin CV**), seguindo as recomendações
de Bergmeir & Benítez (2012) e Hewamalage, Ackermann & Bergmeir (2023):

- **3 dobras internas** por busca (não-sobrepostas, expanding window,
  `step_size = h = 12`).
- **Rotinas nativas de cross-validation** das próprias bibliotecas —
  `MLForecast.cross_validation(n_windows=3, h=12, step_size=12, refit=True)`
  para LightGBM e `NeuralForecast.cross_validation(n_windows=3, step_size=12,
  refit=True)` para NHITS — em vez de loop manual, reduzindo risco de erro
  de implementação e garantindo reestimação completa do modelo em cada
  dobra (`refit=True`). Prophet não possui rotina de CV nativa compatível
  com essa API e manteve loop manual, também com 3 dobras.
- **Busca refeita separadamente para CADA uma das 5 janelas externas**
  (nested rolling-origin CV completo): os hiperparâmetros usados para
  prever 2022, por exemplo, são buscados usando somente dados disponíveis
  até 2021-12 — nunca um único conjunto de hiperparâmetros "congelado" e
  aplicado a todas as janelas.

Critério de seleção: menor **MASE médio** (nível Estado, agregado por soma
dos municípios) entre as 3 dobras internas daquela janela externa.

| Modelo | Espaço de busca | Nº de amostras (random search) |
|---|---|---|
| LightGBM | `num_leaves`∈{15,31,63}, `learning_rate`∈{0.02,0.05,0.1}, `n_estimators`∈{200,400,600}, `min_child_samples`∈{5,10,20}, `subsample`∈{0.7,0.8,1.0}, `colsample_bytree`∈{0.7,0.8,1.0} | 6 |
| NHITS | `learning_rate`∈{1e-3,5e-3,1e-2}, `input_size`∈{12,24,36}, `max_steps`∈{100,150} | 2–3 (reduzido na janela `origin_2025` por limitação de memória, ver nota abaixo) |
| Prophet | `changepoint_prior_scale`∈{0.01,0.05,0.1,0.5}, `seasonality_prior_scale`∈{1,5,10} | 5 |

**Nota operacional**: a busca completa (5 janelas × 3 candidatos NHITS × 3
dobras, cada uma com `refit=True`) excede a memória disponível do ambiente
de execução (4 GB) quando rodada em um único processo Python de longa
duração — sintoma consistente de acúmulo de memória do PyTorch
Lightning/NeuralForecast entre ajustes sucessivos sem reinicialização do
processo. A solução adotada foi isolar cada janela externa em um processo
Python independente (`python3 03a_hyperparam_search.py <nome_da_janela>`),
o que eliminou o problema; a última janela (`origin_2025`, com o maior
volume de dados de treino) rodou com `N_ITER_NHITS=2` em vez de 3 para
manter a margem de segurança de memória.

**Hiperparâmetros selecionados por janela externa** (arquivo completo:
`best_hyperparams_per_origin.json`):

| Janela | LightGBM (resumo) | NHITS (resumo) | Prophet (resumo) |
|---|---|---|---|
| origin_2021 | `num_leaves=63, lr=0.05, n_estimators=600` | `max_steps=100, lr=0.005, input_size=24` | `changepoint=0.5, seasonality=1` |
| origin_2022 | idem | idem | idem |
| origin_2023 | idem | idem | idem |
| origin_2024 | idem | idem | `changepoint=0.1, seasonality=10` |
| origin_2025 | idem | `max_steps=100, lr=0.001, input_size=12` | `changepoint=0.5, seasonality=1` |

**Resultado observado nas janelas externas (2021–2025), frente à versão
anterior do protocolo (busca única, congelada, 2 dobras)**: melhora
modesta e consistente — RMSSE médio do LightGBM no Estado caiu de 0,230
para 0,225; RMSSE médio do NHITS caiu de 0,251 (versão com busca única
malfeita) para 0,241. Nenhum dos dois superou o melhor modelo hierárquico
(ETS-Hier BottomUp, RMSSE médio 0,215). Isso reforça que o achado central
do estudo — reconciliação hierárquica superando modelos globais no nível
Estado, mesmo após tuning mais robusto — não é artefato de comparação
injusta por falta de ajuste.

---

## 6. Métricas de Avaliação

| Métrica | Fórmula | Uso |
|---|---|---|
| MAE | média(\|y − ŷ\|) | leitura direta em nº de casos |
| RMSE | raiz(média((y − ŷ)²)) | leitura direta, penaliza mais erros grandes |
| **MASE** | média(\|y_teste − ŷ\|) / escala_MAE | métrica principal — comparável entre séries de escalas diferentes |
| **RMSSE** | raiz[ média((y_teste − ŷ)²) / escala_MSE ] | métrica principal — usada na competição M5 |

Onde, para cada série e cada janela:

```
escala_MAE = média[ |y_treino(t) − y_treino(t−12)| ]
escala_MSE = média[ (y_treino(t) − y_treino(t−12))² ]
```

calculadas **dentro da amostra de treino** daquela janela específica
(convenção de Hyndman & Koehler, 2006). MAPE foi descartado como métrica
principal por instabilidade em meses de baixa incidência (divisão por
valores próximos de zero).

**Nota sobre interpretação**: como a escala é fixada pelo treino e o erro
avaliado é do teste (períodos diferentes), mesmo o `SeasonalNaive` avaliado
no teste não produz RMSSE=1 exatamente — o valor de referência 1
representa "desempenho médio histórico do naive dentro do treino", não uma
identidade auto-referente. Comparações entre janelas diferentes devem
priorizar o *ranking* dos modelos dentro de cada janela, não apenas o valor
absoluto agregado entre janelas.

---

## 7. Níveis de Avaliação

Métricas calculadas separadamente em:
1. **Estado** (1 série) — nível de interesse primário para vigilância estadual
2. **Mesorregião** (5 séries, médias)
3. **Município** (185 séries, médias)

Agregação final: média (e desvio-padrão, quando aplicável) entre séries do
mesmo nível e entre as 5 janelas de teste.

---

## 8. Ambiente e Reprodutibilidade

| Item | Detalhe |
|---|---|
| Linguagem | Python 3.12 |
| Bibliotecas principais | `statsforecast` 2.1.1, `mlforecast` 1.1.0, `hierarchicalforecast` 1.5.1, `neuralforecast` 3.2.2, `lightgbm`, `prophet`, `pandas`, `numpy`, `scikit-learn` (ParameterSampler) |
| Sementes aleatórias | `random_state=42` (LightGBM), `random_seed=42` (NHITS), `random_state=42` (ParameterSampler) |
| Paralelismo | `n_jobs=-1` no ajuste em painel (statsforecast); execução observada em ambiente de 1 CPU / 4 GB RAM |
| Scripts | `00_config.py` → `01_prepare_data.py` → `02_hierarchical_models.py` → `03a_hyperparam_search.py` (por janela) → `03_global_models.py` → `04_consolidate_evaluate.py` → `05_plots.py` |

---

## 9. Limitações Conhecidas do Protocolo Atual

1. A janela externa `origin_2025` usou `N_ITER_NHITS=2` (em vez de 3) na
   busca de hiperparâmetros, por restrição de memória do ambiente —
   levemente menos exaustiva que as demais janelas.
2. Compressão cronológica do hiato de 2008 (tratada como ano ausente, não
   interpolada), podendo introduzir leve distorção sazonal na transição
   2007→2009.
3. Ausência de testes de significância estatística formal entre modelos
   (ex.: Diebold-Mariano par-a-par, ou Friedman + post-hoc Nemenyi entre
   todos os modelos) — as 5 janelas já permitiriam esse teste, mas ele
   ainda não foi implementado.
4. Nenhuma variável exógena (clima, ex.: precipitação/temperatura) foi
   incluída, apesar de sua relevância documentada na literatura
   epidemiológica de dengue.
5. Reconciliação aplicada apenas com covariância residual estimada por
   `mint_shrink`/`wls_struct`/`ols`; não foi testada a variante
   `mint_cov` (covariância completa, mais custosa computacionalmente).
6. O espaço de busca de hiperparâmetros (random search) é relativamente
   pequeno (2–6 amostras por modelo/janela) por restrição de tempo/memória
   computacional — um orçamento maior (dezenas a centenas de amostras, ou
   otimização bayesiana tipo Optuna) tenderia a encontrar configurações
   melhores, especialmente para NHITS.
