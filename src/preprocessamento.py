import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def carregar_base(caminho_base):
    """ Carrega a base, remove as colunas 'id' e 'Unnamed: 32' e converte a coluna 'diagnosis' para valores binários (1 para maligno e 0 para benigno). """
    df = pd.read_csv(caminho_base)
    df = df.drop(columns=["id", "Unnamed: 32"])
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
    
    return df

def separar_base(df, features, alvo="diagnosis"):
    """ Recebe um DataFrame, uma lista de features e o nome da coluna alvo, e retorna os conjuntos de treino e teste (X_tr, X_te, y_tr, y_te). """
    X = df[features]
    y = df[alvo]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def montar_pipeline(modelo):
    """ Monta e retorna um pipeline de pré-processamento com o scaler (StandardScaler) seguido do modelo fornecido. """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("modelo", modelo),
    ])