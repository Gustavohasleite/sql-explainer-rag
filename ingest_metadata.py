import json
import os

# Patch para SQLite antigo em clusters
try:
    __import__('pysqlite3')
    import sys
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# Configurações
DATA_PATH = "data_dictionary.json"
DB_DIR = "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_data():
    if not os.path.exists(DATA_PATH):
        print(f"Erro: Arquivo {DATA_PATH} não encontrado.")
        return []
    
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def create_documents(data):
    docs = []
    for entry in data:
        # Criamos um texto rico combinando descrição da tabela, colunas e regras
        # Isso ajuda o modelo de embedding a encontrar este contexto quando a query SQL citar a tabela ou colunas
        content = f"Tabela: {entry['table_name']}\nDescrição: {entry['description']}\n"
        
        content += "Colunas:\n"
        for col in entry['columns']:
            content += f"- {col['name']}: {col['description']}\n"
            
        if 'business_rules' in entry and entry['business_rules']:
            content += "Regras de Negócio Associadas:\n"
            for rule in entry['business_rules']:
                content += f"- {rule}\n"
        
        # Metadata ajuda na filtragem se necessário
        metadata = {"table_name": entry['table_name']}
        
        docs.append(Document(page_content=content, metadata=metadata))
    return docs

def main():
    print("--- Iniciando Ingestão de Metadados ---")
    data = load_data()
    if not data:
        return

    documents = create_documents(data)
    print(f"Criados {len(documents)} documentos de contexto.")

    print(f"Carregando modelo de embedding: {EMBEDDING_MODEL}")
    # Usamos um modelo leve que roda bem até em CPU
    embedding_func = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print(f"Criando/Atualizando Vector Database em '{DB_DIR}'...")
    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=embedding_func,
        persist_directory=DB_DIR
    )
    
    # ChromaDB persiste automaticamente nas versões mais novas, 
    # mas chamar persist() explicitamente garante em versões antigas
    # vectordb.persist() 
    
    print("--- Ingestão Concluída com Sucesso! ---")

if __name__ == "__main__":
    main()
