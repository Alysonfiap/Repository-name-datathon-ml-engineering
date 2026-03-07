📊 Predição de Defasagem Escolar — Machine Learning Pipeline

Este projeto implementa um pipeline completo de Machine Learning para prever risco de defasagem escolar de alunos, utilizando indicadores educacionais e dados históricos.

A solução inclui:

Pipeline completo de dados

Engenharia de features

Treinamento de modelo de Machine Learning

API de inferência com FastAPI

Testes automatizados

Containerização com Docker

🎯 Objetivo

O objetivo do projeto é identificar alunos com risco de defasagem escolar, permitindo que instituições educacionais atuem de forma preventiva.

O modelo utiliza indicadores educacionais como:

INDE

IPV

IAN

idade

fase escolar

médias e desvios de indicadores educacionais

🧠 Modelo de Machine Learning

Modelo utilizado:

HistGradientBoostingClassifier (Scikit-Learn)

Motivos da escolha:

Excelente desempenho em dados tabulares

Treinamento rápido

Boa capacidade de generalização

Robustez para datasets com valores faltantes

⚙️ Pipeline do Projeto

O pipeline executa as seguintes etapas:

1️⃣ ETL

leitura dos datasets

padronização de colunas

tratamento de dados faltantes

2️⃣ Feature Engineering

criação de métricas agregadas

cálculo de médias de indicadores

criação de variáveis derivadas

3️⃣ Treinamento do Modelo

seleção de features relevantes

ajuste de hiperparâmetros

treinamento com HistGradientBoosting

4️⃣ Avaliação do Modelo

Métricas utilizadas:

Precision

Recall

F1-Score

Matriz de Confusão

5️⃣ Salvamento de Artefatos

Arquivos gerados durante o pipeline:

model_hgb_defasagem.joblib
top_features.joblib
medianas_imputacao.joblib
threshold_final.txt

Esses arquivos são utilizados pela API para realizar predições.

🚀 API de Predição

O projeto disponibiliza uma API REST construída com FastAPI para realizar predições utilizando o modelo treinado.

Endpoint
POST /predict
Exemplo de requisição
{
  "data": {
    "idade": 12,
    "fase_num": 2,
    "inde": 6.5,
    "ipv": 5.8,
    "ian": 6.1,
    "defasagem_atraso_bin": 1,
    "media_indices": 6.0,
    "desvio_indices": 0.8,
    "ratio_ling_mat": 0.95
  }
}
Exemplo de resposta
{
  "threshold": 0.07,
  "probability": 0.86,
  "prediction": 1
}
Campos retornados
Campo	Descrição
threshold	limiar de decisão do modelo
probability	probabilidade prevista
prediction	classificação final (0 ou 1)
🧪 Testes Automatizados

O projeto inclui testes automatizados utilizando Pytest.

Cobertura atual:

91% de cobertura de código

Executar testes:

python -m pytest --cov=src
🐳 Execução com Docker
Build da imagem
docker build -t defasagem-api .
Rodar container
docker run -p 8000:8000 defasagem-api
Acessar documentação da API
http://127.0.0.1:8000/docs

A documentação interativa permite testar os endpoints diretamente pelo navegador.

▶️ Execução Local
Instalar dependências
pip install -r requirements.txt
Rodar pipeline de treinamento
python main.py
Rodar API
uvicorn app.main:app --reload
📂 Estrutura do Projeto
fiap-projeto-final

src
 ├ cleaning.py
 ├ features.py
 ├ modeling.py
 ├ reporting.py
 ├ io_utils.py

app
 └ main.py

tests
 ├ test_api.py
 ├ test_cleaning.py
 ├ test_features.py
 ├ test_modeling.py
 └ test_reporting.py

model
 ├ model_hgb_defasagem.joblib
 ├ top_features.joblib
 └ medianas_imputacao.joblib

Dockerfile
requirements.txt
main.py
README.md
📦 Principais Dependências

Python 3.11

pandas

numpy

scikit-learn

fastapi

uvicorn

joblib

pytest

pytest-cov

📈 Resultados

O modelo apresentou boa capacidade de identificar alunos em risco de defasagem escolar.

Principais métricas analisadas:

Precision

Recall

F1 Score

Matriz de Confusão

Relatórios de avaliação são gerados automaticamente durante a execução do pipeline.

👨‍💻 Autor

Alyson Alves

Áreas de atuação:

Análise de Dados

Business Intelligence

Machine Learning

Tecnologias utilizadas:

Python

SQL

Power BI

Machine Learning

Docker

FastAPI
