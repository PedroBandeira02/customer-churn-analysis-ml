📊 Customer Churn Analysis & Prediction

Projeto completo de Data Analytics + Machine Learning + Power BI para análise e previsão de churn de clientes.

O objetivo é transformar dados brutos em insights estratégicos e previsões de risco de cancelamento, permitindo identificar clientes críticos e estimar o impacto financeiro do churn.

🎯 Problema de Negócio

Empresas que trabalham com modelo de assinatura ou serviços recorrentes enfrentam um grande problema: cancelamento de clientes (churn).

Perder clientes gera impacto direto em:

Receita recorrente

Crescimento da empresa

Custo de aquisição de novos clientes

Este projeto busca responder perguntas como:

Qual é a taxa de churn atual?

Quais clientes têm maior risco de cancelar?

Quais fatores influenciam o churn?

Quanto da receita está em risco?

🧠 Solução Desenvolvida

O projeto foi estruturado como um pipeline completo de análise de dados:

Dados brutos
   ↓
Tratamento e engenharia de dados (Python)
   ↓
Modelagem estatística
   ↓
Machine Learning (modelo de classificação)
   ↓
Geração de probabilidades de churn
   ↓
Dashboard analítico no Power BI

O resultado é um sistema capaz de identificar clientes com alto risco de churn e estimar o impacto financeiro potencial.

🛠️ Tecnologias Utilizadas

Python

Pandas

Scikit-learn

SQLite

Power BI

DAX

Git / GitHub

📂 Estrutura do Projeto
customer-churn-analysis
│
├── data
│   └── dataset_tratado.csv
│
├── notebooks
│   └── churn_analysis.ipynb
│
├── src
│   ├── preprocessing.py
│   └── model_training.py
│
├── dashboard
│   ├── churn_dashboard.pbix
│   ├── dashboard_overview.png
│   └── dashboard_risk_analysis.png
│
└── README.md

🔬 Machine Learning

Foi desenvolvido um modelo de classificação supervisionado para prever a probabilidade de churn de cada cliente.

O modelo utiliza características do cliente, como:

tipo de contrato

serviços contratados

método de pagamento

tempo de relacionamento

receita mensal

Target
Churn (Sim / Não)
Modelo utilizado

O modelo escolhido foi:

Random Forest Classifier

A Random Forest foi selecionada por sua capacidade de:

capturar relações não lineares entre variáveis

reduzir overfitting em comparação com árvores individuais

lidar bem com múltiplas variáveis categóricas e numéricas

Avaliação do modelo

Para avaliar o desempenho do modelo foi utilizada a métrica F1-score, que equilibra:

Precision

Recall

Essa métrica é especialmente importante em problemas de churn, onde o dataset costuma ser desbalanceado.

Resultado obtido:

F1-score: > 0.80

Isso indica que o modelo possui boa capacidade de identificar clientes com risco de churn, mantendo um equilíbrio entre falsos positivos e falsos negativos.

Saída do modelo

O modelo gera para cada cliente:

Probabilidade de churn

Essa probabilidade é utilizada no dashboard para:

segmentar clientes por risco

estimar receita potencialmente perdida

identificar clientes críticos para retenção

Score de risco financeiro

Para priorização de ações de retenção foi criado um indicador:

Score de risco = Receita mensal × Probabilidade de churn

Esse score permite identificar clientes com maior impacto financeiro em caso de cancelamento.

📊 Dashboard Power BI

O dashboard foi desenvolvido para fornecer insights estratégicos sobre churn.

Principais indicadores

Total de clientes

Receita total

Ticket médio

Taxa de churn

Receita perdida por churn

Receita em risco

Análises incluídas
Drivers de churn

Churn por tipo de contrato

Churn por método de pagamento

Churn por número de serviços ativos

Distribuição de risco

Histograma da probabilidade de churn, mostrando a concentração de clientes em diferentes níveis de risco.

Clientes críticos

Tabela de clientes com maior score de risco financeiro, considerando:

Score de risco = Receita mensal × Probabilidade de churn

Essa análise permite identificar clientes que devem ser priorizados em ações de retenção.


💡 Principais Insights

Alguns padrões identificados na análise:

Clientes com contrato mensal apresentam maior churn

Clientes com menos serviços ativos tendem a cancelar mais

Determinados métodos de pagamento apresentam maior taxa de churn

Além disso, a análise de risco permite identificar clientes de alto valor com alta probabilidade de churn, representando maior impacto financeiro.

🚀 Possíveis Melhorias

Extensões futuras do projeto incluem:

Testar modelos mais avançados

Gradient Boosting

Implementar SHAP values para interpretabilidade do modelo

Criar pipeline automatizado de atualização de dados

Deploy do dashboard em ambiente online

👨‍💻 Autor

Pedro Arantes

Projeto desenvolvido como parte do estudo em:

Data Science

Machine Learning

Business Intelligence

Analytics aplicado a problemas de negócio