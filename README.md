
# Detecção de Anomalias e Fraudes em Transações de Cartão de Crédito 💳🔍

Este projeto apresenta um fluxo completo de **Machine Learning em Python** para identificar transações fraudulentas em um cenário real altamente desbalanceado — onde apenas **0,17% dos casos são fraudes**. O objetivo vai além de apenas treinar modelos: o foco é escolher as métricas corretas, ajustar o limiar de decisão e explicar o comportamento do modelo com **SHAP**.

---

## 🎯 O Problema e Por Que a Acurácia Engana

O dataset utilizado (`creditcard.csv`) contém transações reais anonimizadas via PCA (`V1` a `V28`), além das colunas `Time` (tempo) e `Amount` (valor).

Em um cenário com **99,83% de transações legítimas** e apenas **0,17% de fraudes**, um modelo "ingênuo" que classificasse *todas* as transações como normais teria **99,83% de acurácia**, mas deixaria passar **100% das fraudes**.

Por isso, este projeto prioriza:
- **Recall (Sensibilidade):** de todas as fraudes reais, quantas o modelo conseguiu capturar?
- **Precision (Precisão):** dos alertas de fraude emitidos, quantos eram realmente fraude?
- **F1-Score:** equilíbrio entre Recall e Precision.
- **PR-AUC (Average Precision):** métrica mais confiável que a ROC-AUC para classes muito desbalanceadas.

---

## 🛠️ Tecnologias e Bibliotecas Utilizadas

- **Python** (executado no Google Colab)
- **pandas & NumPy:** manipulação e preparação dos dados
- **scikit-learn:** divisão estratificada, padronização (`StandardScaler`), `LogisticRegression`, `RandomForestClassifier` e métricas
- **XGBoost:** modelo avançado baseado em árvores com `scale_pos_weight`
- **SHAP:** explicabilidade global das previsões do modelo
- **Matplotlib & Seaborn:** visualização da Matriz de Confusão e gráficos

---

## 📂 Estrutura do Projeto

- `deteccao_fraude_cartao.ipynb`: Notebook completo e executado com os 5 passos:
  1. **Configuração e Carregamento:** importação das bibliotecas e leitura direta do dataset público (`creditcard.csv`).
  2. **Preparação dos Dados:** verificação de nulos, divisão estratificada (80% treino / 20% teste com `stratify=y`) e padronização de `Time` e `Amount` ajustada apenas no treino para evitar *data leakage*.
  3. **Comparação de Modelos:** treinamento de **Regressão Logística**, **Random Forest** e **XGBoost** utilizando ponderação de classes (`class_weight='balanced'` e `scale_pos_weight`).
  4. **Ajuste de Limiar de Decisão (*Threshold*):** análise do impacto dos limiares `0.1`, `0.3`, `0.5`, `0.7` e `0.9` no XGBoost, com geração da **Matriz de Confusão** para o limiar escolhido (`0.3`).
  5. **Explicabilidade com SHAP:** uso do `TreeExplainer` para visualizar quais variáveis mais influenciaram as previsões de fraude.

---

## ⚖️ Decisão de Limiar (*Threshold*)

Em vez de usar o corte padrão (`0.5`), o projeto testa diferentes limiares de probabilidade no **XGBoost** para equilibrar o risco do negócio:
- **Limiares menores (ex: `0.3`):** aumentam o **Recall**, capturando mais fraudes reais às custas de um pequeno aumento em falsos positivos (transações legítimas enviadas para verificação).
- **Limiares maiores (ex: `0.7` ou `0.9`):** aumentam a **Precision**, reduzindo bloqueios indevidos, mas deixando mais fraudes passarem.

---

## 🚀 Como Executar o Projeto

1. Abra o arquivo `deteccao_fraude_cartao.ipynb` no **Google Colab** (ou Jupyter Notebook).
2. Execute as células em ordem (de 1 a 5).
3. O dataset é carregado automaticamente via link público:
   `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`
4. Ao final, serão exibidas a tabela comparativa dos modelos, o impacto de cada limiar, a Matriz de Confusão e o gráfico de importância do **SHAP**.

---

## 📌 Aprendizados Principais

- Nunca confiar apenas na **acurácia** em problemas desbalanceados.
- Sempre usar **`stratify=y`** na divisão treino/teste e aplicar **`StandardScaler`** apenas nos dados de treino.
- Ajustar o **limiar de decisão** permite adaptar o modelo ao objetivo real de negócio.
- Ferramentas de explicabilidade como o **SHAP** tornam modelos complexos (como XGBoost) transparentes e auditáveis.

---

*Projeto desenvolvido como desafio prático do bootcamp de Inteligência Artificial e Python na
