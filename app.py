import os, io, zipfile, tempfile, hmac
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from fastapi.responses import Response
from cryptography.fernet import Fernet, InvalidToken
from modelo_pi import treinar, prever, resetar

app = FastAPI(title="API PI - Regressão Linear")
MODEL_PATH = os.getenv("MODEL_PATH", "modelo_salvo.joblib")
FERNET_KEY = os.getenv("FERNET_KEY")
API_TOKEN = os.getenv("API_TOKEN")
if not API_TOKEN:
    raise RuntimeError("Configure a variável de ambiente API_TOKEN para proteger a API.")
if not FERNET_KEY:
    raise RuntimeError("Configure a variável de ambiente FERNET_KEY com uma chave Fernet.")
fernet = Fernet(FERNET_KEY.encode())

def verificar_token(x_api_token: str = Header(default="")):
    if not hmac.compare_digest(x_api_token, API_TOKEN):
        raise HTTPException(status_code=401, detail="Token de API inválido ou ausente.")

def decodificar_upload(conteudo: bytes) -> bytes:
    try:
        descriptografado = fernet.decrypt(conteudo)
        with zipfile.ZipFile(io.BytesIO(descriptografado)) as z:
            nomes = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if len(nomes) != 1:
                raise ValueError("O pacote deve conter exatamente um arquivo CSV.")
            return z.read(nomes[0])
    except (InvalidToken, zipfile.BadZipFile, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"Arquivo inválido ou chave incorreta: {e}")

def resposta_criptografada_csv(caminho: str):
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(caminho, arcname="previsoes.csv")
    token = fernet.encrypt(mem.getvalue())
    return Response(
        content=token,
        media_type="application/octet-stream",
        headers={"Content-Disposition": 'attachment; filename="resultado.csv.zip.enc"'}
    )

@app.get("/health")
def health():
    return {"status": "online"}

@app.post("/train")
async def train(file: UploadFile = File(...), x_api_token: str = Header(default="")):
    verificar_token(x_api_token)
    raw = await file.read()
    csv_bytes = decodificar_upload(raw)
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(csv_bytes); path = tmp.name
    try:
        return treinar(path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        Path(path).unlink(missing_ok=True)

@app.post("/predict")
async def predict(file: UploadFile = File(...), x_api_token: str = Header(default="")):
    verificar_token(x_api_token)
    raw = await file.read()
    csv_bytes = decodificar_upload(raw)
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(csv_bytes); path = tmp.name
    output = path + "_previsoes.csv"
    try:
        resumo = prever(path, output)
        # Resumo fica no header para o cliente recuperar junto ao arquivo.
        import json, base64
        headers = {"X-Resumo-Base64": base64.b64encode(json.dumps(resumo).encode()).decode()}
        response = resposta_criptografada_csv(output)
        response.headers.update(headers)
        return response
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        Path(path).unlink(missing_ok=True)
        Path(output).unlink(missing_ok=True)

@app.delete("/reset")
def reset(x_api_token: str = Header(default="")):
    verificar_token(x_api_token)
    return resetar()
