import os
from huggingface_hub import snapshot_download

# Defina o modelo que deseja baixar. 
# Llama-3-8B-Instruct é uma boa escolha balanceada.
# Nota: Você precisará aceitar os termos de uso no site da Meta/HuggingFace e ter um token.
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

# Diretório onde o modelo será salvo. 
# No cluster, use um caminho compartilhado ou local rápido.
# Ajuste este caminho conforme necessário para o seu ambiente no cluster.
CACHE_DIR = "./model_cache"

def download_model():
    print(f"Iniciando download do modelo {MODEL_ID}...")
    print(f"Salvando em: {os.path.abspath(CACHE_DIR)}")
    
    # É necessário definir a variável de ambiente HF_TOKEN antes de rodar, 
    # ou fazer login via CLI 'huggingface-cli login'
    token = os.getenv("HF_TOKEN")
    if not token:
        print("AVISO: Variável de ambiente 'HF_TOKEN' não encontrada.")
        print("Certifique-se de estar autenticado ou defina a variável para baixar modelos restritos como o Llama 3.")

    try:
        path = snapshot_download(
            repo_id=MODEL_ID,
            cache_dir=CACHE_DIR,
            # local_files_only=False
        )
        print(f"Modelo baixado com sucesso em: {path}")
    except Exception as e:
        print(f"Erro ao baixar modelo: {e}")

if __name__ == "__main__":
    download_model()
