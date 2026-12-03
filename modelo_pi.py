import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET = "time"
MODEL_PATH = os.getenv("MODEL_PATH", "modelo_salvo.joblib")
VALIDATION_FRACTION = 0.20
EXPECTED_FEATURES = ["time-5", "time-4", "time-3", "time-2", "time-1"]

def carregar_csv(caminho):
    df = pd.read_csv(caminho, sep=None, engine="python")
    df.columns = df.columns.astype(str).str.strip()
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def _metricas(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else None,
    }

def treinar(caminho_csv):
    df = carregar_csv(caminho_csv)
    if TARGET not in df.columns:
        raise ValueError("O CSV de treino precisa conter a coluna 'time'.")

    features = [c for c in df.columns if c != TARGET]
    if not features:
        raise ValueError("Nenhuma variável de entrada foi encontrada.")
    if set(features) != set(EXPECTED_FEATURES):
        raise ValueError(
            f"Entradas esperadas: {EXPECTED_FEATURES}. Encontradas: {features}"
        )
    features = EXPECTED_FEATURES

    # No treino, linhas incompletas não podem ser usadas.
    df = df.dropna(subset=features + [TARGET]).reset_index(drop=True)
    if len(df) < 10:
        raise ValueError("Poucas linhas válidas para treinar e validar o modelo.")

    X = df[features].astype(float)
    y = df[TARGET].astype(float)

    # Validação holdout: preserva a ordem do CSV. Isso só é validação temporal
    # se o arquivo estiver ordenado cronologicamente.
    corte = int(len(df) * (1 - VALIDATION_FRACTION))
    if corte < 2 or len(df) - corte < 2:
        raise ValueError("Quantidade insuficiente de linhas para validação 80/20.")

    X_tr, X_val = X.iloc[:corte], X.iloc[corte:]
    y_tr, y_val = y.iloc[:corte], y.iloc[corte:]

    minimo = X_tr.min()
    amplitude = X_tr.max() - minimo
    amplitude = amplitude.mask(amplitude == 0, 1.0)
    X_tr_norm = (X_tr - minimo) / amplitude
    X_val_norm = (X_val - minimo) / amplitude

    modelo_validacao = LinearRegression()
    modelo_validacao.fit(X_tr_norm, y_tr)
    pred_val = modelo_validacao.predict(X_val_norm)
    metricas_esperadas = _metricas(y_val, pred_val)

    # Modelo de produção treinado em todas as linhas disponíveis.
    minimo_final = X.min()
    amplitude_final = (X.max() - minimo_final).mask((X.max() - minimo_final) == 0, 1.0)
    modelo_final = LinearRegression()
    modelo_final.fit((X - minimo_final) / amplitude_final, y)

    pacote = {
        "modelo": modelo_final,
        "features": features,
        "minimo": minimo_final,
        "amplitude": amplitude_final,
        "medianas": X.median(),
        "metricas_esperadas": metricas_esperadas,
        "linhas_treino": int(len(df)),
        "linhas_validacao": int(len(X_val)),
        "observacao_validacao": (
            "A divisão preserva a ordem das linhas. Interprete como validação temporal "
            "somente se o CSV estiver em ordem cronológica."
        ),
    }
    joblib.dump(pacote, MODEL_PATH)
    return {
        "status": "treinado",
        "linhas_treino": int(len(df)),
        "linhas_validacao": int(len(X_val)),
        "metricas_esperadas": metricas_esperadas,
        "observacao_validacao": pacote["observacao_validacao"],
    }

def prever(caminho_csv, caminho_saida="previsoes.csv"):
    if not os.path.exists(MODEL_PATH):
        raise ValueError("Modelo não encontrado. Execute /train primeiro.")
    pacote = joblib.load(MODEL_PATH)
    df = carregar_csv(caminho_csv)

    faltantes = [c for c in pacote["features"] if c not in df.columns]
    if faltantes:
        raise ValueError(f"Colunas de entrada ausentes: {faltantes}")

    X = df[pacote["features"]].copy()
    # NaN em entrada de aplicação é imputado pela mediana do treino.
    X = X.fillna(pacote["medianas"])
    X_norm = (X - pacote["minimo"]) / pacote["amplitude"]
    pred = pacote["modelo"].predict(X_norm)

    resultado = df.copy()
    resultado["time_previsto"] = pred
    resumo = {
        "status": "previsao_concluida",
        "tem_rotulos": False,
        "metricas_esperadas": pacote["metricas_esperadas"],
        "metricas_reais": None,
    }

    if TARGET in df.columns and df[TARGET].notna().any():
        mask = df[TARGET].notna()
        metricas_reais = _metricas(df.loc[mask, TARGET].astype(float), pred[mask.to_numpy()])
        resultado["erro"] = resultado["time_previsto"] - resultado[TARGET]
        resumo["tem_rotulos"] = True
        resumo["metricas_reais"] = metricas_reais
        esperado = pacote["metricas_esperadas"]["rmse"]
        resumo["variacao_rmse_percentual"] = (
            float((metricas_reais["rmse"] / esperado - 1) * 100) if esperado != 0 else None
        )

    resultado.to_csv(caminho_saida, index=False)
    resumo["arquivo_saida"] = caminho_saida
    resumo["quantidade_previsoes"] = int(len(resultado))
    return resumo

def resetar():
    if os.path.exists(MODEL_PATH):
        os.remove(MODEL_PATH)
    return {"status": "resetado", "mensagem": "Modelo removido."}
