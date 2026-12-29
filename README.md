# WebCafé ML Portfolio: Previsão de Evapotranspiração (ET0 D+1)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Pipeline%20%2B%20TimeSeriesSplit-F7931E?logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQL-SQLite%20Window%20Functions-003B57?logo=sqlite&logoColor=white)
![Streamlit](https://img.shields.io/badge/Deploy-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)

Modelo preditivo para estimar a evapotranspiração de referência do dia seguinte (`ET0 D+1`, em mm/dia) em oito municípios do Planalto da Conquista (BA/MG). O repositório reúne carga em SQLite, três consultas SQL analíticas, treinamento em `Scikit-learn` com validação temporal e painel em `Streamlit`.

## Contexto e objetivo

Na cafeicultura irrigada, estimar a demanda atmosférica (`ET0`) com um dia de antecedência auxilia o planejamento do turno de rega. A tarefa consiste em prever `ET0(t+1)` utilizando apenas variáveis meteorológicas disponíveis até o dia `t` e comparar os modelos contra um *baseline* de persistência (`ET0(t+1) = ET0(t)`).

## Arquitetura do pipeline

![Arquitetura do Pipeline de Dados, SQL e Modelagem](artifacts/fig_00_arquitetura_pipeline.png)
*Figura 00: Fluxo de dados entre ETL, consultas SQL, validação temporal e entrega (`n = 2.976` registros totais; `n = 2.928` dias históricos; `n = 240` observações no holdout de 30 dias).*

```text
webcafe-ml-portfolio/
├── .github/workflows/ci.yml                       # Execução automática de ETL e testes
├── artifacts/
│   ├── fig_00_arquitetura_pipeline.png            # Diagrama vetorial do pipeline (300 DPI)
│   ├── fig_01_holdout_previsto_vs_real.png        # Série, dispersão e resíduos no holdout (300 DPI)
│   ├── fig_02_importancia_variaveis.png           # Permutação e coeficientes padronizados (300 DPI)
│   ├── fig_03_comparacao_modelos_municipios.png   # CV temporal e RMSE por município (300 DPI)
│   ├── holdout_predictions.csv                    # Predições e resíduos diários no holdout
│   ├── metrics.json                               # Métricas de CV e holdout
│   └── model.joblib                               # Pipeline selecionado (Ridge alpha=10.0)
├── data/
│   ├── build_db.py                                # Carga CSV -> SQLite
│   ├── clima_planalto.csv                         # Série diária (8 municípios, 2025-11-16 a 2026-11-22)
│   └── webcafe.db
├── sql/
│   ├── 01_limpeza_outliers.sql                    # Auditoria de faltantes, regras físicas e IQR (1.5x)
│   ├── 02_agregacao_mensal.sql                    # Resumo mensal por município
│   └── 03_janela_movel_7d.sql                     # Médias e acumulados em janela móvel de 7 dias
├── tests/
│   └── test_pipeline.py                           # Testes de SQL, divisão temporal e predição
├── app.py                                         # Painel Streamlit para consulta e simulação
├── train.py                                       # Treinamento, ajuste de hiperparâmetros e figuras
└── requirements.txt
```

## Dados, SQL e critério de outliers

A série possui **2.976 registros diários** (372 dias por município, de `2025-11-16` a `2026-11-22`). Os 2.928 dias históricos (`is_futuro = 0`) alimentam a modelagem, resultando em `2.920` linhas úteis após o deslocamento do alvo para `D+1`.

- **Regras físicas e IQR (`01_limpeza_outliers.sql`):** verifica `tmax >= tmin`, `0 <= umidade_relativa <= 100` e valores não negativos para precipitação, vento, radiação e `et0` (0 violações físicas). O critério `IQR (1.5x)` marca extremos estatísticos de `et0`; durante o treinamento, o intervalo é calculado apenas sobre o conjunto de treino de cada *fold* (17 ocorrências sinalizadas na soma dos 5 *folds*).
- **Agregação mensal (`02_agregacao_mensal.sql`):** resume médias térmicas, amplitude diária, dias com chuva (`>= 1,0 mm`) e `ET0` acumulada por município e mês (`104` linhas).
- **Janela móvel causal (`03_janela_movel_7d.sql`):** aplica `OVER (PARTITION BY municipio ORDER BY data ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)` para calcular médias e acumulados de 7 dias sem usar dados futuros (`2.928` linhas).

## Divisão temporal e prevenção de vazamento

Os oito municípios compartilham as mesmas datas. Uma divisão linha a linha pelo `TimeSeriesSplit` poderia colocar o mesmo dia no treino e na validação em municípios distintos. Para evitar esse vazamento:

1. Os 30 dias finais (`2026-10-17` a `2026-11-15`, `n = 240` observações) formam o *holdout* temporal.
2. O restante da série passa por `TimeSeriesSplit(n_splits=5)` sobre datas únicas ordenadas, mantendo `max(data_treino) < min(data_validacao)` em todos os *folds* (verificado em `tests/test_pipeline.py`).
3. Imputação, padronização e seleção de hiperparâmetros ocorrem dentro de `sklearn.pipeline.Pipeline` apenas nos dados de treino de cada *fold*.

## Resultados

### Tabela 1: Validação cruzada temporal (`TimeSeriesSplit`, 5 *folds*)

| Modelo | Melhores Hiperparâmetros | RMSE médio (mm/dia) | Desvio RMSE (mm/dia) | MAE médio (mm/dia) | R² médio |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Ridge (`Pipeline` + `StandardScaler`)** | `alpha=10.0` | **0,7021** | 0,1071 | 0,5730 | **0,3347** |
| RandomForestRegressor | `max_depth=None, min_leaf=5` | 0,7186 | 0,0933 | 0,5715 | 0,2864 |
| HistGradientBoostingRegressor | `max_depth=4, lr=0.03` | 0,7416 | 0,1043 | 0,5841 | 0,2421 |
| Baseline (Persistência: `ET0_D+1 = ET0_hoje`) | N/A | 0,7526 | 0,1044 | **0,5681** | 0,2212 |

### Tabela 2: Desempenho no *holdout* temporal (`n = 240`, `2026-10-17` a `2026-11-15`)

| Modelo | RMSE (mm/dia) | MAE (mm/dia) | R² |
| :--- | ---: | ---: | ---: |
| **Ridge (`Pipeline`)** | **1,1714** | **0,8747** | **0,2470** |
| Baseline (Persistência) | 1,2782 | 1,0112 | 0,1036 |

### Tabela 3: Desempenho por município no *holdout* de 30 dias (`n = 30` dias/município)

| Município | Altitude (m) | RMSE Baseline (mm/dia) | RMSE Ridge (mm/dia) | MAE Ridge (mm/dia) | R² Ridge |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Poções | 760 | 1,1843 | **1,0052** | 0,7829 | 0,2452 |
| Planalto | 950 | 1,2248 | **1,0981** | 0,8265 | 0,2461 |
| Vitória da Conquista | 875 | 1,2419 | **1,1498** | 0,8411 | 0,2448 |
| Ribeirão do Largo | 329 | 1,2621 | **1,1734** | 0,8619 | 0,2303 |
| Barra do Choça | 872 | 1,3395 | **1,2069** | 0,9135 | 0,2950 |
| Encruzilhada | 633 | 1,3051 | **1,2148** | 0,8823 | 0,1983 |
| Mata Verde | 804 | 1,2512 | **1,2284** | 0,8615 | 0,1142 |
| Nova Canaã | 405 | 1,4030 | **1,2735** | 1,0279 | 0,2474 |

Na comparação entre famílias de modelos, a regressão `Ridge` (`alpha=10.0`) obteve menor RMSE médio na validação cruzada (`0,7021` contra `0,7186` da `RandomForest` e `0,7416` do `HistGradientBoosting`) e no *holdout* (`1,1714` contra `1,2782` da persistência). Como a `ET0` responde de forma aproximadamente linear à radiação solar, temperatura e umidade em séries curtas (~2.680 linhas de treino e 17 variáveis), a regularização L2 reduziu a variância melhor do que as partições em árvore, mantendo ganho em todos os oito municípios (Tabela 3).

## Análise visual e importância de variáveis

![Série Holdout, Dispersão Real vs Previsto e Resíduos](artifacts/fig_01_holdout_previsto_vs_real.png)
*Figura 01: (A) Série de 30 dias em Vitória da Conquista; (B) Dispersão Previsto vs. Real nos 8 municípios (`n = 240`, `RMSE = 1,171 mm/dia`, `R² = 0,247`); (C) Resíduos (`Real - Previsto`) com faixa de `±1 DP` (`±1,14 mm/dia`).*

![Importância por Permutação e Coeficientes Padronizados](artifacts/fig_02_importancia_variaveis.png)
*Figura 02: (A) Importância por permutação no holdout (15 repetições, variação média do RMSE `± 1 DP`); (B) Coeficientes padronizados do modelo Ridge (`alpha = 10,0`).*

![Comparação de Modelos na CV Temporal e Holdout por Município](artifacts/fig_03_comparacao_modelos_municipios.png)
*Figura 03: (A) RMSE médio `± 1 DP` na validação cruzada temporal (5 folds); (B) RMSE por município no holdout de 30 dias (`n = 30`/município).*

Os maiores pesos na permutação recaem sobre `et0_hoje`, `radiacao` e `precipitacao` (Figura 02), em linha com a dependência direta do balanço de energia na superfície.

## Execução local e testes

```bash
pip install -r requirements.txt
python data/build_db.py
python train.py
python -m unittest discover -s tests -v
streamlit run app.py
```

## Deploy

- **Streamlit Cloud:** `https://SEU-USUARIO-webcafe-ml-portfolio.streamlit.app` *(atualizar após conectar o repositório em `share.streamlit.io` apontando para `app.py`)*.
