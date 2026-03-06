# 📊 Predição de Defasagem Escolar — Machine Learning Pipeline

Este projeto implementa um **pipeline completo de Machine Learning** para prever **defasagem escolar de alunos**, utilizando indicadores educacionais e dados históricos.

O sistema inclui:

- Pipeline de dados
- Engenharia de features
- Treinamento de modelo de Machine Learning
- API de predição com FastAPI
- Testes automatizados
- Containerização com Docker

---

# 🎯 Objetivo

Identificar alunos com **risco de defasagem escolar**, permitindo que instituições educacionais atuem preventivamente.

O modelo utiliza indicadores educacionais como:

- INDE
- IPV
- IAN
- idade
- fase
- médias e desvios de índices

---

# 🧠 Modelo de Machine Learning

Modelo utilizado:

**HistGradientBoostingClassifier (Scikit-Learn)**

Motivos da escolha:

- Excelente desempenho em dados tabulares
- Treinamento rápido
- Boa capacidade de generalização

---

# ⚙️ Pipeline do Projeto

O pipeline executa as seguintes etapas:

### 1️⃣ ETL
- leitura dos datasets
- padronização de colunas
- tratamento de dados faltantes

### 2️⃣ Feature Engineering
- criação de métricas agregadas
- cálculo de médias de indicadores
- criação de variáveis derivadas

### 3️⃣ Treinamento do Modelo
- seleção de features
- ajuste de hiperparâmetros
- treinamento com HistGradientBoosting

### 4️⃣ Avaliação
Métricas utilizadas:

- Precision
- Recall
- F1 Score
- Matriz de Confusão

### 5️⃣ Salvamento dos artefatos

Arquivos gerados:
# 📊 Predição de Defasagem Escolar — Machine Learning Pipeline

Este projeto implementa um **pipeline completo de Machine Learning** para prever **defasagem escolar de alunos**, utilizando indicadores educacionais e dados históricos.

O sistema inclui:

- Pipeline de dados
- Engenharia de features
- Treinamento de modelo de Machine Learning
- API de predição com FastAPI
- Testes automatizados
- Containerização com Docker

---

# 🎯 Objetivo

Identificar alunos com **risco de defasagem escolar**, permitindo que instituições educacionais atuem preventivamente.

O modelo utiliza indicadores educacionais como:

- INDE
- IPV
- IAN
- idade
- fase
- médias e desvios de índices

---

# 🧠 Modelo de Machine Learning

Modelo utilizado:

**HistGradientBoostingClassifier (Scikit-Learn)**

Motivos da escolha:

- Excelente desempenho em dados tabulares
- Treinamento rápido
- Boa capacidade de generalização

---

# ⚙️ Pipeline do Projeto

O pipeline executa as seguintes etapas:

### 1️⃣ ETL
- leitura dos datasets
- padronização de colunas
- tratamento de dados faltantes

### 2️⃣ Feature Engineering
- criação de métricas agregadas
- cálculo de médias de indicadores
- criação de variáveis derivadas

### 3️⃣ Treinamento do Modelo
- seleção de features
- ajuste de hiperparâmetros
- treinamento com HistGradientBoosting

### 4️⃣ Avaliação
Métricas utilizadas:

- Precision
- Recall
- F1 Score
- Matriz de Confusão

### 5️⃣ Salvamento dos artefatos

Arquivos gerados:
model_hgb_defasagem.joblib
top_features.joblib
medianas_imputacao.joblib
threshold_final.txt


---

# 🚀 API de Predição

O projeto disponibiliza uma **API REST com FastAPI**.

### Endpoint

---

# 🚀 API de Predição

O projeto disponibiliza uma **API REST com FastAPI**.

### Endpoint
POST /predict

### Exemplo de requisição

```json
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

{
  "prediction": 1,
  "probability": 0.73
}

🧪 Testes Automatizados

O projeto possui testes automatizados utilizando Pytest.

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

📂 Estrutura do Projeto

fiap-projeto-final

src
cleaning.py
features.py
modeling.py
reporting.py
io_utils.py

app
main.py

tests
test_api.py
test_cleaning.py
test_features.py
test_modeling.py
test_reporting.py

model
model_hgb_defasagem.joblib
top_features.joblib
medianas_imputacao.joblib

Dockerfile
requirements.txt
main.py
README.md



nstruções de Deploy no README

O PDF exige explicar como subir o ambiente. 

Datathon - Machine Learning Eng…

Seu README precisa ter comandos como:

Instalar dependências
pip install -r requirements.txt
Rodar pipeline
python main.py
Rodar API
uvicorn app.main:app --reload
Rodar testes
python -m pytest --cov=src
Rodar Docker
docker build -t defasagem-api .
docker run -p 8000:8000 defasagem-api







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

O modelo apresentou bom desempenho na identificação de alunos com risco de defasagem escolar.

As métricas utilizadas para avaliação incluem:

Precision

Recall

F1 Score

Matriz de Confusão

Relatórios de avaliação são gerados automaticamente durante o pipeline.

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

📌 Observação

Este projeto foi desenvolvido para fins educacionais, demonstrando a implementação de um pipeline completo de Machine Learning com deploy de modelo em API.









