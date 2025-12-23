#!/bin/bash
#SBATCH --job-name=llama3_sql_explainer
#SBATCH --output=logs/job_%j.log
#SBATCH --error=logs/job_%j.err
#SBATCH --partition=gpu-8-v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00

# 1. carregar módulos
module load softwares/python/3.13.7-gnu8
module load libraries/cuda/12.6

# 2. variáveis de ambiente
export XLA_FLAGS=--xla_gpu_cuda_data_dir=/opt/npad/shared/libraries/cuda/12.6
export HF_TOKEN="SEU_TOKEN_HUGGINGFACE_AQUI"

# 3. configurar ambiente virtual
source ~/venv_sql_rag/bin/activate

# 4. instalar dependências
~/venv_sql_rag/bin/python -m pip install --upgrade pip
~/venv_sql_rag/bin/python -m pip install -r requirements.txt

# 5. execução
echo "--- Iniciando Ingestão de Metadados ---"
~/venv_sql_rag/bin/python ingest_metadata.py

echo "--- Iniciando Explicação da SQL ---"
~/venv_sql_rag/bin/python main_rag.py