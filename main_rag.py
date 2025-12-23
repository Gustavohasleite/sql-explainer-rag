import os
import torch

# patch para sqlite antigo em clusters
try:
    __import__('pysqlite3')
    import sys
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# configurações
DB_DIR = "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_PATH = "./model_cache"

def get_context(query_sql):
    print("Buscando contexto relevante no Vector DB...")
    embedding_func = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embedding_func)
    
    docs = vectordb.similarity_search(query_sql, k=2)
    
    context = ""
    for doc in docs:
        context += doc.page_content + "\n\n"
    return context

def generate_explanation(query_sql, context):
    print("Carregando Llama 3 e gerando explicação...")
    
    model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
    
    # carrega do cache local ou baixa se necessário
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        cache_dir=MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
    )

    prompt = f"""
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Você é um analista de dados brasileiro, especialista em explicar consultas SQL para gestores de negócio.
Sua tarefa é traduzir o código técnico para uma linguagem comercial clara e direta, em Português do Brasil (PT-BR).
NUNCA responda em inglês. Use o contexto fornecido para detalhar as regras de negócio.
<|eot_id|><|start_header_id|>user<|end_header_id|>

CONTEXTO DAS TABELAS:
{context}

Analise a seguinte consulta SQL e explique seu objetivo e filtros de negócio:
{query_sql}

Responda em Português do Brasil:
<|eot_id|><|start_header_id|>assistant<|end_header_id|> """

    outputs = pipe(
        prompt,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.1,
        top_p=0.9,
    )
    
    return outputs[0]["generated_text"].replace(prompt, "")

if __name__ == "__main__":
    with open("query_teste.txt", "r", encoding="utf-8") as f:
        test_sql = f.read()

    context = get_context(test_sql)
    explanation = generate_explanation(test_sql, context)
    
    print("\n" + "="*50)
    print("EXPLICAÇÃO DA QUERY SQL:")
    print("="*50)
    print(explanation)
    print("="*50)