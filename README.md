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

O detalhamento de cada etapa, com tabelas e gráficos, está nos notebooks [`01_eda.ipynb`](notebooks/01_eda.ipynb) e [`02_modelagem.ipynb`](notebooks/02_modelagem.ipynb).

1. **Preparação:** remoção de `id` (identificador arbitrário, sem relação com o tumor) e de `Unnamed: 32` (100% nula), e conversão de `diagnosis` para número (M = 1, B = 0).
2. **Análise exploratória (EDA):**
   - Classes levemente desbalanceadas (37% malignos). Um modelo que sempre chutasse "benigno" teria 63% de acurácia sem aprender nada, por isso a métrica principal é o **recall dos malignos**, e não a acurácia.
   - Escalas muito diferentes entre as features (`area_mean` chega a 2501 e `concavity_mean` a 0,43), o que levou à padronização com `StandardScaler`.
   - Os grupos de **tamanho** (raio, perímetro, área) e **contorno** (concavidade, pontos côncavos) são os que mais separam as classes. Dentro do grupo de tamanho as features são redundantes (|r| ≈ 0,99).
   - Os outliers foram **mantidos**: os de tamanho são 100% malignos, e removê-los apagaria os casos mais graves.
3. **Divisão treino/teste:** 80/20 (455/114 pacientes), estratificada pelo diagnóstico, para manter a proporção de malignos nas duas partes, e com `random_state=42`, para reprodutibilidade. O teste foi usado uma única vez, na avaliação final.
4. **Modelo:** regressão logística dentro de um `Pipeline` com `StandardScaler`, para que o scaler aprenda média e desvio só no treino. Empatou com o SVM no baseline (recall 0,947 × 0,953, diferença menor que o desvio entre folds) e foi escolhida por ser interpretável pelos coeficientes e por fornecer `predict_proba`, necessário para ajustar o limiar.
5. **Seleção de features:** comparação, por validação cruzada (5 folds), das 30 features, das 10 `_mean` e das 10 `_worst`. As `_worst` (o pior núcleo da amostra) igualaram as 30 features, enquanto as `_mean` perderam cerca de 7 pontos de recall. Da lista `_worst` foram removidas `perimeter_worst` e `area_worst`, redundantes com `radius_worst`, chegando a **8 features** sem perda de recall.
6. **Regularização:** o recall estabiliza a partir de C = 1. Foi escolhido **C = 1**, o menor valor do platô (a maior regularização sem perder recall).
7. **Limiar de decisão:** o limiar padrão (0,5) foi trocado por **0,3**, que aumenta o recall mantendo a precisão acima de um piso de 0,9 (no máximo 1 alarme falso a cada 10 positivos). O limiar 0,2 foi descartado porque ganharia ~1 paciente e ficaria só 0,003 acima do piso.
8. **Avaliação:** o modelo final foi treinado com todo o treino e avaliado no teste com recall, precisão, F1, acurácia e matriz de confusão, com atenção especial aos falsos negativos.
9. **Interpretabilidade:** coeficientes do modelo (comparáveis entre si por causa da padronização) e SHAP (`LinearExplainer`), tanto no geral (beeswarm) quanto no falso negativo do teste (waterfall).

## Resultados

### Desempenho no teste

Modelo final: regressão logística, 8 features `_worst`, C = 1 e limiar 0,3, avaliado nos 114 pacientes do teste (42 malignos e 72 benignos).

| Métrica | Teste | Validação cruzada (treino, limiar 0,3) |
|---|---|---|
| **Recall** (malignos detectados) | **0,976** | 0,982 |
| Precisão | 0,976 | 0,928 |
| F1 | 0,976 | — |
| Acurácia | 0,982 | — |

|  | Previsto benigno | Previsto maligno |
|---|---|---|
| **Real benigno** | 71 | 1 (falso positivo) |
| **Real maligno** | 1 (falso negativo) | 41 |

- De 42 malignos, o modelo detectou 41. De 72 benignos, só 1 virou alarme falso.
- O recall no teste ficou próximo do estimado na validação cruzada, ou seja, o modelo **generaliza** para pacientes que não viu no treino.
- A precisão ficou bem acima do piso de 0,9 definido na escolha do limiar.

### Análise do erro

O único falso negativo é um tumor maligno **pequeno**: `radius_worst` de 16,57, mais perto da média dos benignos no treino (13,41) que da dos malignos (21,28). O modelo deu a ele probabilidade de 0,111 de ser maligno. Para pegá-lo, o limiar teria que descer para perto de 0,1, o que derrubaria a precisão abaixo do piso. **Malignos pequenos são o ponto cego do modelo.**

### Features mais importantes

Pelos coeficientes, comparáveis entre si porque as features são padronizadas, e confirmados pelo SHAP:

| Feature | Coeficiente | Leitura |
|---|---|---|
| `radius_worst` | 3,63 | Tamanho do maior núcleo: a feature que mais pesa |
| `concave points_worst` | 1,54 | Irregularidade do contorno |
| `texture_worst` | 1,30 | Variação de tons na imagem do núcleo |

O resultado é coerente com a EDA, em que tamanho e contorno eram os grupos que mais separavam as classes. Os coeficientes negativos de `fractal_dimension_worst` e `compactness_worst` são efeito da colinearidade com outras features e não devem ser lidos isoladamente.

## Limitações e uso responsável

### Limitações

1. **Teste pequeno:** são só 42 malignos no teste, e cada erro muda o recall em cerca de 2,4 pontos. As métricas são uma estimativa com incerteza alta, não um valor exato.
2. **Base única e antiga:** os 569 pacientes vêm de uma só instituição (Universidade de Wisconsin, início dos anos 1990). Não há garantia de desempenho em outros hospitais, equipamentos de imagem ou populações, nem informação demográfica para verificar viés entre grupos de pacientes.
3. **Malignos pequenos:** o modelo depende muito do tamanho do núcleo, e o único falso negativo do teste foi justamente um tumor maligno pequeno. É o perfil de paciente em que ele é menos confiável.
4. **Limiar em grade grossa:** o limiar foi escolhido entre 0,2, 0,3, 0,4 e 0,5. Uma curva precisão-recall permitiria um ajuste mais fino.
5. **Interpretação com ressalvas:** os sinais negativos de `fractal_dimension_worst` e `compactness_worst` vêm da colinearidade. No treino, `compactness_worst` tem r = 0,90 com `concavity_worst` e 0,81 com `concave points_worst` e com `fractal_dimension_worst`. O modelo divide o efeito desse grupo de forma entre as features, e os coeficientes individuais delas não devem ser lidos isoladamente.
6. **Comparação limitada:** o SVM foi comparado só com hiperparâmetros padrão. Outros modelos ou ajustes poderiam ter desempenho diferente.

### Uso responsável

- O modelo é uma ferramenta de **apoio à triagem**: não substitui o diagnóstico médico. A decisão final é sempre do profissional de saúde, com exames complementares como a biópsia.
- O limiar 0,3 foi escolhido para **errar para o lado da cautela**: prefere gerar um alarme falso, que é investigado e descartado, a deixar passar um maligno, que ficaria sem tratamento.
- Um resultado "benigno" do modelo **não** deve encerrar a investigação quando houver outros sinais clínicos, especialmente em tumores pequenos (limitação 3).
- Antes de qualquer uso real, o modelo precisaria ser validado com dados recentes e de outras instituições, e acompanhado ao longo do tempo.

## Vídeo de apresentação

_Em construção._
