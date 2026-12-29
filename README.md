# WebCafé ML Portfolio: Previsão de Evapotranspiração (ET0 D+1)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Pipeline%20%2B%20TimeSeriesSplit-F7931E?logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQL-SQLite%20Window%20Functions-003B57?logo=sqlite&logoColor=white)
![Streamlit](https://img.shields.io/badge/Deploy-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)

Projeto ponta a ponta de Ciência de Dados para prever a **Evapotranspiração de Referência do dia seguinte (`ET0 D+1`, em mm/dia)** em 8 municípios do polo cafeeiro do Planalto da Conquista (BA/MG), combinando **SQL analítico**, **engenharia de atributos causal**, **validação temporal sem *data leakage***, **visualização científica acessível** e **dashboard interativo**.

## Problema e Valor de Negócio

Na cafeicultura irrigada, estimar com antecedência a demanda atmosférica de água (`ET0`) permite antecipar o turno de rega e evitar tanto o déficit hídrico em fases reprodutivas quanto o desperdício de água e energia elétrica. O desafio técnico aqui é prever `ET0(t+1)` usando apenas informações disponíveis até o dia `t`, superando um *baseline* forte de persistência (`ET0(t+1) = ET0(t)`).

## Arquitetura do Pipeline

![Arquitetura do Pipeline de Dados, SQL e Modelagem](artifacts/fig_00_arquitetura_pipeline.png)
*Figura 00: Fluxo completo do pipeline reprodutível (`n = 2.976` registros totais; `n = 2.928` dias históricos; `n = 240` observações no holdout de 30 dias).*

### Estrutura de Pastas

```text
webcafe-ml-portfolio/
├── .github/workflows/ci.yml                       # Integração contínua (rebuild SQLite + testes)
├── artifacts/
│   ├── fig_00_arquitetura_pipeline.png            # Diagrama vetorial do pipeline (300 DPI)
│   ├── fig_01_holdout_previsto_vs_real.png        # Série, dispersão e diagnóstico de resíduos (300 DPI)
│   ├── fig_02_importancia_variaveis.png           # Permutação e coeficientes padronizados (300 DPI)
│   ├── fig_03_comparacao_modelos_municipios.png   # CV temporal e RMSE por município (300 DPI)
│   ├── holdout_predictions.csv                    # Predições e resíduos diários no holdout
│   ├── metrics.json                               # Métricas completas de CV e holdout
│   └── model.joblib                               # Melhor Pipeline treinado (Ridge alpha=10.0)
├── data/
│   ├── build_db.py                                # ETL reprodutível CSV -> SQLite
│   ├── clima_planalto.csv                         # Série diária (8 municípios, 2025-11-16 a 2026-11-22)
│   └── webcafe.db
├── sql/
│   ├── 01_limpeza_outliers.sql                    # Auditoria de faltantes, regras físicas e IQR (1.5x)
│   ├── 02_agregacao_mensal.sql                    # Resumo mensal por município
│   └── 03_janela_movel_7d.sql                     # Window functions de média e acumulado em 7 dias
├── tests/
│   └── test_pipeline.py                           # Testes de SQL, ausência de leakage e contrato do modelo
├── app.py                                         # Dashboard interativo para Streamlit Cloud
├── train.py                                       # Treinamento, tuning temporal e figuras (300 DPI)
└── requirements.txt
```

## Dados, SQL Analítico e Critério de Outliers

A base contém **2.976 registros diários** (372 dias por município, de `2025-11-16` a `2026-11-22`), dos quais **2.928 dias históricos** (`is_futuro = 0`) são usados na modelagem (`2.920` linhas úteis após o deslocamento `D+1`).

1. **Auditoria física e estatística (`01_limpeza_outliers.sql`):** verifica `tmax >= tmin`, `0 <= umidade_relativa <= 100` e não negatividade para precipitação, vento, radiação e `et0` (0 violações físicas). O critério `IQR (1.5x)` sinaliza extremos estatísticos de `et0`; no treinamento, o IQR é calculado **exclusivamente sobre cada *fold* de treino** (17 ocorrências sinalizadas na soma dos 5 *folds*).
2. **Agregação mensal (`02_agregacao_mensal.sql`):** consolida médias térmicas, amplitude diária, dias chuvosos (`>= 1,0 mm`) e `ET0` acumulada por município e mês (`104` linhas).
3. **Janela móvel causal (`03_janela_movel_7d.sql`):** usa `OVER (PARTITION BY municipio ORDER BY data ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)` para calcular médias e acumulados móveis de 7 dias sem olhar o futuro (`2.928` linhas).

## Validação Temporal Sem *Data Leakage*

Como os 8 municípios compartilham as mesmas datas diárias, um `TimeSeriesSplit` ingênuo por linha poderia colocar municípios diferentes do mesmo dia no treino e na validação. Para eliminar qualquer vazamento:
- Os 30 dias finais (`2026-10-17` a `2026-11-15`, `n = 240` observações) formam um ***holdout* temporal intocado**.
- O restante da série passa por `TimeSeriesSplit(n_splits=5)` aplicado sobre **datas únicas ordenadas**, garantindo `max(data_treino) < min(data_validacao)` em todos os *folds* (verificado automaticamente em `tests/test_pipeline.py`).
- Todos os modelos rodam dentro de `sklearn.pipeline.Pipeline` (`SimpleImputer` + `StandardScaler` quando aplicável), com busca de hiperparâmetros avaliada dentro dos mesmos *folds* temporais.

## Resultados e Comparação de Modelos

### Tabela 1: Validação Cruzada Temporal (`TimeSeriesSplit`, 5 *folds* com *tuning*)

| Modelo | Melhores Hiperparâmetros | RMSE médio (mm/dia) | Desvio RMSE (mm/dia) | MAE médio (mm/dia) | R² médio |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Ridge (`Pipeline` + `StandardScaler`)** | `alpha=10.0` | **0,7021** | 0,1071 | 0,5730 | **0,3347** |
| RandomForestRegressor | `max_depth=None, min_leaf=5` | 0,7186 | 0,0933 | 0,5715 | 0,2864 |
| HistGradientBoostingRegressor | `max_depth=4, lr=0.03` | 0,7416 | 0,1043 | 0,5841 | 0,2421 |
| Baseline (Persistência: `ET0_D+1 = ET0_hoje`) | N/A | 0,7526 | 0,1044 | **0,5681** | 0,2212 |

### Tabela 2: Desempenho Global no *Holdout* Temporal (`n = 240`, `2026-10-17` a `2026-11-15`)

| Modelo | RMSE (mm/dia) | MAE (mm/dia) | R² |
| :--- | ---: | ---: | ---: |
| **Ridge (`Pipeline`)** | **1,1714** | **0,8747** | **0,2470** |
| Baseline (Persistência) | 1,2782 | 1,0112 | 0,1036 |

### Tabela 3: Desempenho por Município no *Holdout* de 30 Dias (`n = 30` dias/município)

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

**Por que o modelo linear regularizado (`Ridge`) superou os *ensembles* de árvore?**
A evapotranspiração de referência (FAO-56 Penman-Monteith) tem relação física suave e quase linear com radiação solar, temperatura, umidade relativa e `ET0` recente. Com ~2.680 linhas de treino e 17 atributos contínuos, a regularização L2 do `Ridge` captura a reversão à média entre dias chuvosos e secos sem sofrer *overfitting* de particionamento, reduzindo o RMSE em **todos os 8 municípios avaliados**.

## Diagnóstico Visual e Explicabilidade

![Série Holdout, Dispersão Real vs Previsto e Resíduos](artifacts/fig_01_holdout_previsto_vs_real.png)
*Figura 01: (A) Série temporal de 30 dias em Vitória da Conquista comparando Real, Ridge e Persistência; (B) Dispersão Previsto vs. Real nos 8 municípios (`n = 240`, `RMSE = 1,171 mm/dia`, `R² = 0,247`); (C) Diagnóstico de resíduos (`Real - Previsto`) com banda de `±1 DP` (`±1,14 mm/dia`).*

![Importância por Permutação e Coeficientes Padronizados](artifacts/fig_02_importancia_variaveis.png)
*Figura 02: (A) Importância por permutação no holdout (15 repetições, aumento médio no RMSE `± 1 DP`); (B) Coeficientes padronizados do modelo Ridge (`alpha = 10,0`), destacando efeitos positivos (azul sólido) e negativos (vermelho hachurado).*

![Comparação de Modelos na CV Temporal e Holdout por Município](artifacts/fig_03_comparacao_modelos_municipios.png)
*Figura 03: (A) RMSE médio `± 1 DP` na validação cruzada temporal (5 folds); (B) RMSE por município no holdout de 30 dias (`n = 30`/município), comparando Baseline hachurado e Ridge sólido.*

## Como Rodar Localmente e Executar Testes

```bash
pip install -r requirements.txt
python data/build_db.py
python train.py
python -m unittest discover -s tests -v
streamlit run app.py
```

## Deploy (Streamlit Cloud)

- **Link do app:** `https://SEU-USUARIO-webcafe-ml-portfolio.streamlit.app` *(atualizar após conectar o repositório no Streamlit Community Cloud apontando para `app.py`)*.
