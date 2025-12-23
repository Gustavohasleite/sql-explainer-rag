# SQL-to-Business RAG com Llama 3 (Slurm Cluster)

Este projeto implementa um assistente de IA Generativa que traduz consultas técnicas (SQL) para linguagem de negócio (PT-BR), utilizando **RAG (Retrieval-Augmented Generation)** e o modelo **Llama 3 8B**.

O sistema foi projetado para rodar em ambientes de HPC (High Performance Computing) com gerenciador **Slurm**.

## 🏗️ Arquitetura

1.  **Ingestão de Metadados:** Transforma um dicionário de dados (descrições de tabelas e regras de negócio) em vetores (Embeddings) usando `sentence-transformers`.
2.  **Vector Database:** Armazena os vetores no **ChromaDB** para busca semântica eficiente.
3.  **Retrieval:** Ao receber uma query SQL, o sistema busca as definições das tabelas envolvidas.
4.  **Geração:** O **Llama 3** (via Hugging Face Transformers) recebe a query + o contexto de negócio recuperado e gera uma explicação natural.

## 📂 Estrutura de Arquivos

*   `main_rag.py`: Script principal. Carrega o LLM, busca contexto no ChromaDB e gera a explicação.
*   `ingest_metadata.py`: Cria/Atualiza o banco vetorial a partir do `data_dictionary.json`.
*   `data_dictionary.json`: Mock de documentação das tabelas e regras de negócio.
*   `run_job.slurm`: Script de submissão para o cluster (configurado para GPU V100/A100/H100).
*   `requirements.txt`: Dependências Python.

## 🚀 Como Rodar (No Cluster)

### 1. Pré-requisitos
*   Acesso a um cluster com Slurm e suporte a GPU (CUDA 12+).
*   Conta no Hugging Face com acesso aprovado ao modelo [meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct).
*   Token de acesso Hugging Face (`HF_TOKEN`).

### 2. Configuração Inicial

```bash
# 1. Clone o repositório
git clone https://github.com/seu-usuario/sql-explainer-rag.git
cd sql-explainer-rag

# 2. Crie um ambiente virtual
module load softwares/python/3.13.7-gnu8  # Ajuste conforme seu cluster
python3 -m venv venv_sql_rag
source venv_sql_rag/bin/activate

# 3. Instale as dependências
pip install -r requirements.txt
```

### 3. Execução

Edite o arquivo `run_job.slurm` para adicionar seu Token Hugging Face ou exporte-o antes:

```bash
export HF_TOKEN="seu_token_hf_aqui"
```

Submeta o trabalho:

```bash
sbatch run_job.slurm
```

O resultado (explicação da SQL) será salvo no arquivo de log dentro da pasta `logs/`.

## 🛠️ Notas Técnicas
*   **Patch SQLite:** O código inclui um patch automático para usar `pysqlite3-binary`, contornando versões antigas do SQLite comuns em clusters CentOS/RHEL.
*   **Modelo:** O Llama 3 é baixado automaticamente para o cache local na primeira execução (~15GB).
