# Detecção de Anomalias e Fraudes em Transações de Cartão de Crédito

Projeto prático de Machine Learning em Python para detecção de fraudes em transações reais de cartão de crédito, cobrindo exploração dos dados, pré-processamento, comparação de modelos, ajuste de limiar de decisão e explicabilidade com SHAP.

## Estrutura do Repositório

* `deteccao_fraudes.ipynb`: notebook completo com todo o código, tabelas de métricas, curvas ROC/Precisão-Recall e gráficos do SHAP salvos.

> **Nota sobre a base de dados:** o dataset (`creditcard.csv`) ultrapassa o limite de 100 MB do GitHub e, por isso, não é versionado neste repositório. O notebook carrega os dados diretamente pelo link oficial público (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`).

---

## 1. O Problema e o Impacto do Desbalanceamento

A base contém **284.807 transações** e **31 colunas** (`Time`, `Amount`, variáveis anonimizadas `V1` a `V28` via PCA e o alvo `Class`, onde `0` = normal e `1` = fraude):

* **Transações normais (`Class = 0`):** 284.315 (**99,83%**)
* **Fraudes (`Class = 1`):** 492 (**0,17%**)

Em um cenário tão desbalanceado, a **acurácia engana**: um modelo que classificasse todas as transações como normais teria 99,83% de acurácia sem detectar uma única fraude. Por isso, a avaliação foi focada na **classe `1` (fraude)** usando:

* **Recall (Revocação):** proporção de fraudes reais que o modelo conseguiu capturar (prioridade principal para evitar prejuízos diretos).
* **Precisão:** proporção de alertas marcados como fraude que eram realmente fraude (evita excesso de falsos bloqueios em clientes legítimos).
* **F1-Score:** equilíbrio harmônico entre Precisão e Recall.
* **Curva Precisão-Recall (PR-AUC):** métrica mais informativa do que a Curva ROC nesse problema, pois não é inflacionada pelo grande volume de transações normais.

---

## 2. Preparação dos Dados

1. **Transformação logarítmica (`np.log1p`):** criação da variável `Amount_log` para comprimir valores monetários extremos e evitar erro matemático em transações de valor zero, removendo a coluna `Amount` original para evitar redundância.
2. **Divisão estratificada (`stratify=y`):** separação em 80% treino (**227.845** registros, 0,1729% de fraudes) e 20% teste (**56.962** registros, 0,1720% de fraudes — 98 fraudes reais), preservando a mesma proporção de classes nos dois conjuntos.
3. **Padronização sem vazamento (`StandardScaler`):** escalonamento ajustado (`fit_transform`) exclusivamente nos dados de treino e aplicado (`transform`) no teste para evitar *data leakage*.

---

## 3. Comparação entre os Modelos

Métricas obtidas no conjunto de teste para a **classe `1` (fraude)** com limiar padrão (`0,5`):

| Modelo | Precisão | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística (Baseline)** | 0,8312 | 0,6531 | 0,7314 | 0,9595 | 0,7386 |
| **Random Forest (`class_weight='balanced'`)** | 0,8404 | 0,8061 | 0,8229 | 0,9732 | 0,8314 |
| **XGBoost (`scale_pos_weight`)** | **0,8710** | **0,8265** | **0,8482** | 0,9726 | **0,8791** |

* Mesmo com **99,92% de acurácia**, a Regressão Logística deixou passar quase 35% das fraudes.
* Enquanto a **Curva ROC** aproximou todos os modelos entre `0,96` e `0,97`, a **Curva Precisão-Recall** evidenciou a superioridade do **XGBoost (`PR-AUC = 0,8791`)**, vencedor em Precisão, Recall e F1-Score no limiar padrão.

---

## 4. Ajuste de Limiar de Decisão e Explicabilidade com SHAP

### Pipeline, `GridSearchCV` e Limiar de Decisão

Para evitar vazamento na validação cruzada, a padronização e o modelo foram encapsulados em um `Pipeline`, com hiperparâmetros testados via `GridSearchCV` otimizando pelo `recall`. Em seguida, o limiar de decisão foi reduzido de **`0,5` para `0,3`** para aumentar a sensibilidade na captura de fraudes:

| Modelo em Pipeline | Limiar | Precisão (Classe 1) | Recall (Classe 1) | F1-Score (Classe 1) |
| :--- | :---: | :---: | :---: | :---: |
| **Regressão Logística (`C=1`)** | `0,5` | 0,8312 | 0,6531 | 0,7314 |
| **Regressão Logística (`C=1`)** | `0,3` | 0,7556 | 0,6939 | 0,7234 |
| **Random Forest (`balanced`)** | `0,5` | 0,8404 | 0,8061 | 0,8229 |
| **Random Forest (`balanced`)** | `0,3` | 0,6911 | **0,8673** | 0,7692 |

Reduzir o limiar para **`0,3`** elevou o Recall em ambos os modelos, evidenciando o *trade-off* clássico de negócio: captura de mais fraudes reais em troca de um aumento controlado de falsos alarmes.

### O que o SHAP mostrou (Modelo XGBoost)

* **Importância global:** as variáveis **`V14`** (dominante, com ~0,60 de importância), **`V4`**, **`V12`**, **`V8`** e **`Amount_log`** foram as mais relevantes nas divisões das árvores.
* **Direção do impacto (Beeswarm):** valores **baixos** de `V14`, `V12` e `V10` empurram fortemente a previsão para fraude; já em `V4` e `V11`, são os valores **altos** que aumentam o risco.
* **Decisão individual (Waterfall — transação `77348`, fraude real):** partindo da base `E[f(X)] = -0,283`, o modelo atingiu `f(x) = 10,786` impulsionado principalmente por `V14 = -6,458 (+7,02)`, `V10 = -4,493 (+2,16)`, `V12 = -4,706 (+1,25)` e `V7 = -2,475 (+1,18)`, superando os sinais negativos menores de `V8`, `V23` e `V2`.

---

## 5. Evoluções em Relação à Aula da Expert

* **Balanceamento explícito no XGBoost:** cálculo automático da razão entre classes (`scale_pos_weight`) com base apenas no conjunto de treino, elevando o desempenho do XGBoost para `0,8482` de F1-Score e `0,8791` de PR-AUC.
* **Random Forest no `Pipeline` com ajuste de limiar:** implementação da sugestão de evolução levando o Random Forest balanceado para o `Pipeline` e comparando os cortes `0,5` e `0,3`, atingindo o maior **Recall do projeto (`86,73%` — 85 das 98 fraudes do teste)**.
* **Explicação individual além da visão global:** inclusão do gráfico `waterfall` do SHAP para auditar exatamente quais variáveis justificaram a classificação de uma fraude real específica.
