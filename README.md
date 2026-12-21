# Predictive Maintenance | XGBoost + SHAP

Machine-learning pipeline for binary equipment failure classification from tabular sensor-like readings. It includes reproducible training, batch inference, evaluation against a majority-class baseline and SHAP explanations.

O projeto demonstra como transformar medições de temperatura, torque, rotação e desgaste de uma ferramenta em uma estimativa de risco de falha. O objetivo é apoiar a análise de dados industriais, não substituir sistemas de segurança ou manutenção.

## Resultados

Experimento reproduzido com as 10.000 amostras do AI4I 2020, usando divisão estratificada 80/20 e seed 42. O conjunto de teste contém 68 falhas em 2.000 registros.

| Métrica | Baseline (classe majoritária) | XGBoost |
|---|---:|---:|
| Accuracy | 96,60% | 98,80% |
| Balanced accuracy | 50,00% | 85,90% |
| Precision | 0,00% | 90,74% |
| Recall | 0,00% | 72,06% |
| F1 | 0,00% | 80,33% |
| Average precision | 3,40% | 81,01% |
| ROC-AUC | 0,5000 | 0,9692 |

O modelo detectou 49 das 68 falhas e produziu 5 falsos positivos. Ainda deixou 19 falhas sem detecção; por isso, acurácia isolada não é suficiente para avaliar a aplicação.

![Matriz de confusão no conjunto de teste](reports/figures/confusion_matrix.png)

### Interpretabilidade

![Distribuição dos valores SHAP](reports/figures/shap_beeswarm.png)

O gráfico apresenta os efeitos das variáveis sobre a saída do modelo em uma amostra de até 1.000 registros de teste. Valores SHAP explicam o comportamento do modelo, não comprovam relações causais.

Métricas completas: [reports/metrics.json](reports/metrics.json).

## Dados

Fonte: [AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository)](https://doi.org/10.24432/C5HS5C), 2020. Dados licenciados sob [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Variável | Descrição |
|---|---|
| `Type` | Tipo de produto (L, M, H) |
| `Air temperature [K]` | Temperatura do ar |
| `Process temperature [K]` | Temperatura do processo |
| `Rotational speed [rpm]` | Velocidade rotacional |
| `Torque [Nm]` | Torque |
| `Tool wear [min]` | Desgaste acumulado |
| `Machine failure` | Alvo binário do treinamento |

Os identificadores e indicadores específicos de falha (TWF, HDF, PWF, OSF, RNF) são excluídos do conjunto de atributos para evitar vazamento de informação sobre o alvo.

## Arquitetura

```text
CSV → validação → divisão estratificada ──→ treino: encoder + XGBoost
                                └────────→ teste: métricas + SHAP
                                                 ↓
CSV de entrada → pipeline salvo (.joblib) → probabilidades e classes
```

O encoder é ajustado somente com o conjunto de treino e salvo com o classificador. A inferência aplica exatamente a mesma transformação aos dados de entrada. Categorias inéditas são tratadas pelo encoder; colunas obrigatórias ausentes e números inválidos são rejeitados.

## Executar

Testado com Python 3.12.
 Para reproduzir com as versões diretas utilizadas no experimento, instale `requirements-repro.txt`.

```bash
git clone https://github.com/LucioVagner/predictive-maintenance-xgboost-shap.git
cd predictive-maintenance-xgboost-shap
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.pipeline
```

Artefatos gerados:

- `models/xgboost_pipeline.joblib`: encoder e classificador ajustados.
- `data/processed/machine-failure.csv`: dados tratados.
- `reports/metrics.json`: métricas do modelo e baseline.
- `reports/figures/`: matriz de confusão e SHAP.

### Prever novas amostras

Prepare um CSV com as seis variáveis de entrada:

```csv
Type,Air temperature [K],Process temperature [K],Rotational speed [rpm],Torque [Nm],Tool wear [min]
M,298.1,308.6,1551,42.8,0
L,300.1,310.0,1420,55.2,180
```

```bash
python -m src.predict --input exemplo.csv --output reports/predictions.csv
```

O arquivo de saída preserva as colunas de entrada e adiciona `failure_probability` e `predicted_failure` (limiar padrão de decisão: 0,5). Carregue apenas artefatos joblib confiáveis.

### Testes e notebook

```bash
python -m unittest discover -s tests -v
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/exploration_data.ipynb
```

O notebook original é mantido como registro da exploração. Os resultados desta documentação são gerados pelo pipeline em `src/`.

## Estrutura

```text
data/           Dataset bruto e versão processada
notebooks/      Exploração dos dados
src/            Pré-processamento, treinamento, avaliação, SHAP e inferência
tests/          Validação de entradas e persistência do pipeline
models/         Artefatos locais
reports/        Métricas e figuras reproduzíveis
```

## Limitações e próximos passos

O AI4I é um dataset sintético. Este experimento de classificação, em uma única divisão aleatória, não mede tempo até a falha, não avalia degradação temporal e não estabelece confiabilidade em máquinas reais. Antes de uso operacional, seriam necessários dados reais, validação temporal, calibração do risco e seleção do limiar considerando os custos de falsos negativos e falsos positivos.

## Licença

Código sob [MIT](LICENSE). O dataset possui a licença indicada na seção Dados.
