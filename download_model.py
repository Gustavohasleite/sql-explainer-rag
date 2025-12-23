import os
from huggingface_hub import snapshot_download

# modelo llama 3 8b instruct
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
CACHE_DIR = "./model_cache"

def download_model():
    print(f"Iniciando download do modelo {MODEL_ID}...")
    print(f"Salvando em: {os.path.abspath(CACHE_DIR)}")
    
    token = os.getenv("HF_TOKEN")
    if not token:
        print("AVISO: Variável de ambiente 'HF_TOKEN' não encontrada.")

    try:
        path = snapshot_download(
            repo_id=MODEL_ID,
            cache_dir=CACHE_DIR,
        )
        print(f"Modelo baixado com sucesso em: {path}")
    except Exception as e:
        print(f"Erro ao baixar modelo: {e}")

if __name__ == "__main__":
    download_model()