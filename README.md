# PI - Regressão Linear

## Conteúdo
- `modelo_pi.py`: treino, validação, previsão, métricas e reset.
- `app.py`: API FastAPI para receber arquivos protegidos, treinar e prever.
- `requirements.txt`: dependências.
- `Dockerfile`: imagem para implantação em serviço de nuvem com suporte a Docker.

## Segurança do arquivo
O cliente deve compactar o CSV em ZIP e criptografar o ZIP com Fernet antes do upload.
A API descriptografa e descompacta para processar. O resultado percorre o caminho inverso.
Gere uma chave com `Fernet.generate_key()` e configure-a como variável de ambiente `FERNET_KEY`
no servidor e no cliente. **Não coloque a chave no código nem a envie junto com o arquivo.**
Use HTTPS na implantação. ZIP sozinho comprime, mas não criptografa.

## Executar localmente
```bash
pip install -r requirements.txt
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
# Configure FERNET_KEY com a chave impressa
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Endpoints
- `GET /health`: verifica disponibilidade.
- `POST /train`: recebe CSV compactado e criptografado.
- `POST /predict`: recebe CSV protegido e devolve CSV protegido; o resumo das métricas fica no header `X-Resumo-Base64`.
- `DELETE /reset`: remove o modelo salvo.

## Importante sobre a validação
O código mantém a ordem das linhas e separa os últimos 20% para validação. Isso só representa
uma validação temporal se o CSV estiver cronologicamente ordenado. O arquivo de treino fornecido
tem 265 linhas e as colunas `time-5`, `time-4`, `time-3`, `time-2`, `time-1`, `time`, sem valores
ausentes. A ordem cronológica não pode ser comprovada apenas pela estrutura das colunas.
