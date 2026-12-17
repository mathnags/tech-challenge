from src.preprocessamento import carregar_base, separar_base, montar_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, precision_score, accuracy_score, f1_score, confusion_matrix
from pathlib import Path
import joblib

CAMINHO_BASE = "data/raw/data.csv"
CAMINHO_MODELO = "models/regressao_logistica.joblib"
C = 1.0
LIMIAR = 0.3
REMOVER = ["perimeter_worst", "area_worst"]

def main():
    df = carregar_base(CAMINHO_BASE)

    worst_enxuta = [col for col in df.columns
                    if col.endswith("_worst") and col not in REMOVER]

    X_treino, X_teste, y_treino, y_teste = separar_base(df, worst_enxuta)

    pipeline = montar_pipeline(LogisticRegression(C=C, max_iter=1000))
    pipeline.fit(X_treino, y_treino)

    proba = pipeline.predict_proba(X_teste)[:, 1]
    y_pred = (proba >= LIMIAR).astype(int)

    print(f"Recall:    {recall_score(y_teste, y_pred):.3f}")
    print(f"Precisão:  {precision_score(y_teste, y_pred):.3f}")
    print(f"F1:        {f1_score(y_teste, y_pred):.3f}")
    print(f"Acurácia:  {accuracy_score(y_teste, y_pred):.3f}")
    print(confusion_matrix(y_teste, y_pred))

    Path(CAMINHO_MODELO).parent.mkdir(parents=True, exist_ok=True)

    joblib.dump({"modelo": pipeline, "limiar": LIMIAR}, CAMINHO_MODELO)
    print(f"Modelo salvo em {CAMINHO_MODELO}")


if __name__ == "__main__":
    main()

