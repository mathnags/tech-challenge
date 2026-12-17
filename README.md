# Tech Challenge – Fase 1: apoio ao diagnóstico de câncer de mama com Machine Learning

Projeto de classificação que usa medidas de exames de imagem (punção aspirativa por agulha fina) para estimar se um tumor de mama é **maligno** ou **benigno**. O objetivo é **apoiar** a triagem médica. A decisão final é sempre do profissional de saúde.

## Sobre os dados

- **Dataset:** Breast Cancer Wisconsin (Diagnostic)
- **Origem:** UCI Machine Learning Repository, disponibilizado no Kaggle pelo usuário **uciml**
  - Kaggle: https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data
  - UCI: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- **Tamanho:** 569 pacientes × 33 colunas
- **Alvo:** `diagnosis` — `M` (maligno, 212 pacientes, 37%) ou `B` (benigno, 357 pacientes, 63%)
- **Features:** 30 medidas numéricas dos núcleos celulares (raio, textura, perímetro, área, suavidade, compacidade, concavidade, pontos côncavos, simetria e dimensão fractal), cada uma em três versões: média (`_mean`), erro padrão (`_se`) e pior valor (`_worst`)
- **Colunas que não são features:**
  - `id`: identificador do paciente
  - `Unnamed: 32`: coluna vazia (100% nula), gerada pela formatação do arquivo

O arquivo original está em `data/raw/data.csv` e **é versionado neste repositório** (≈ 125 KB) para que o projeto rode (inclusive via Docker) sem nenhum passo manual de download. Ele nunca é editado à mão: toda limpeza é feita por código.

## Estrutura do projeto

```text
tech-challenge-fase1/
├── data/
│   ├── raw/              # dados originais, sem alteração
│   └── processed/        # dados tratados, gerados pelo código
├── notebooks/            # análise exploratória (EDA) e experimentos
├── src/                  # código reutilizável: preparação, treino e avaliação
├── models/               # modelo treinado salvo
├── reports/
│   └── figures/          # gráficos usados no relatório
├── requirements.txt      # dependências do projeto
├── Dockerfile            # ambiente reprodutível para executar o pipeline
└── README.md
```

## Como executar

O script `src/treinar.py` carrega a base, treina o modelo final (regressão logística com as features `_worst`, sem `perimeter_worst` e `area_worst`), aplica o limiar de decisão 0,3, imprime as métricas no conjunto de teste e salva o modelo em `models/regressao_logistica.joblib`.

### Pré-requisitos

- [Git](https://git-scm.com/)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) aberto, com o status **Engine running**
  - No Windows, o Docker Desktop precisa do WSL 2. Se o instalador reclamar do recurso "Virtual Machine Platform", rode `wsl --install` num PowerShell **como administrador**, reinicie o computador e instale de novo.

### 1. Clonar o repositório

```bash
git clone https://github.com/mathnags/tech-challenge.git
cd tech-challenge
```

Todos os comandos a seguir rodam nesta pasta (a raiz do projeto).

### 2. Construir a imagem

```bash
docker build -t tech-challenge-fase1 .
```

### 3. Treinar o modelo

```powershell
# PowerShell (Windows)
docker run --rm -v "${PWD}/models:/app/models" tech-challenge-fase1
```

```bash
# Bash (Linux/macOS)
docker run --rm -v "$(pwd)/models:/app/models" tech-challenge-fase1
```

O contêiner tem um sistema de arquivos próprio, e o `--rm` o apaga ao terminar. O volume (`-v`) liga a pasta `models/` local à pasta `models/` do contêiner, para que o modelo treinado fique salvo no seu computador. Sem ele, as métricas aparecem na tela, mas o arquivo se perde.

### Resultado esperado

```text
Recall:    0.976
Precisão:  0.976
F1:        0.976
Acurácia:  0.982
[[71  1]
 [ 1 41]]
Modelo salvo em models/regressao_logistica.joblib
```

A matriz de confusão segue o padrão do scikit-learn: linhas são a classe real e colunas são a prevista, nesta ordem: benigno (0), maligno (1). No teste houve 1 falso negativo e 1 falso positivo em 114 pacientes.

### Sem Docker (opcional)

Com Python 3.15 instalado, na raiz do projeto:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; no Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m src.treinar
```

### Notebooks

Os notebooks em `notebooks/` (EDA e modelagem) usam bibliotecas que o script não precisa e que por isso não estão no `requirements.txt`. Para abri-los, instale também:

```bash
pip install shap matplotlib seaborn jupyter
```

## Metodologia

_Em construção._

## Resultados

_Em construção._

## Limitações e uso responsável

_Em construção._ O modelo é uma ferramenta de **apoio**: não substitui o diagnóstico médico.

## Vídeo de apresentação

_Em construção._
