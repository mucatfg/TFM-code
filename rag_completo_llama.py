import os
import json
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

# === CONFIGURACIÓN DE RUTAS ===
ruta_entrenamiento = r"C:\Users\carla\OneDrive\Escritorio\TFM\logs_entrenamiento.json"
ruta_prueba = r"C:\Users\carla\OneDrive\Escritorio\TFM\logs_pru.json"
ruta_resultado = r"C:\Users\carla\OneDrive\Escritorio\TFM\resultados_rag_mixtral(1).json"
ruta_faiss = r"C:\Users\carla\OneDrive\Escritorio\TFM\vectorstore_faiss"

# === FUNCIONES ===

def load_llm():
    return Ollama(model="llama3.1:8b")

def build_rag_chain(vector_store, llm):
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 10})
    return RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

def load_log_knowledge_base(path):
    with open(path, "r", encoding="utf-8") as f:
        logs = json.load(f)

    documentos = []
    for log in logs:
        texto = (
            f"IP: {log['ip']}\n"
            f"Fecha: {log['datetime']}\n"
            f"Petición: {log['request']}\n"
            f"Estado: {log['status']}\n"
            f"Referer: {log['referer']}\n"
            f"Navegador: {log['browser']}\n"
            f"País: {log['country']}\n"
            f"Clasificación: {log['classification']}"
        )
        documentos.append(Document(page_content=texto))
    return documentos

def create_and_store_vectorstore(documentos, ruta):
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(documentos, embedding_model)
    vector_store.save_local(ruta)
    print("✅ Vectorstore FAISS creado y guardado.")
    return vector_store

def load_vectorstore(ruta):
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.load_local(ruta, embedding_model, allow_dangerous_deserialization=True)
    print("✅ Vectorstore FAISS cargado desde disco.")
    return vector_store

def generate_prompt(evento):
    return (
        "Eres un sistema experto en ciberseguridad. Tu tarea es clasificar eventos de logs web. Basandose en la información pasada o porporcionada en el contexto para domar una decisión  "
        "según su nivel de amenaza. Las posibles categorías son:\n"
        "- SAFE: tráfico normal, sin signos de amenaza.\n"
        "- DANGEROUS: actividad claramente maliciosa o intento de ataque.\n"
        "- SUSPICIOUS: comportamiento extraño o potencialmente malicioso que requiere revisión.\n\n"
        "Analiza el siguiente evento y devuelve solo la clasificación (SAFE, DANGER o SUSPICIOUS):\n\n"
        "En este caso todos los eventos son DANGER pero quiero que me digas textualmente que lo clasificas como DANGER y después ya me das las razones\n\n"
        f"IP: {evento['ip']}\n"
        f"Fecha: {evento['datetime']}\n"
        f"Petición: {evento['request']}\n"
        f"Estado: {evento['status']}\n"
        f"Referer: {evento['referer']}\n"
        f"Navegador: {evento['browser']}\n"
        f"País: {evento['country']}"
    )

# === MAIN ===

if __name__ == "__main__":
    print("🚀 Iniciando análisis completo con RAG...")

    # 1. Preparar base vectorial (cargar o crear)
    if os.path.exists(ruta_faiss):
        vector_store = load_vectorstore(ruta_faiss)
    else:
        print("📚 Cargando base de conocimiento...")
        documentos = load_log_knowledge_base(ruta_entrenamiento)
        vector_store = create_and_store_vectorstore(documentos, ruta_faiss)

    # 2. Preparar modelo LLM y cadena RAG
    print("🧠 Cargando modelo desde Ollama...")
    llm = load_llm()
    rag_chain = build_rag_chain(vector_store, llm)

    # 3. Cargar logs de prueba
    print("📥 Cargando logs de prueba...")
    with open(ruta_prueba, "r", encoding="utf-8") as f:
        eventos = json.load(f)

    resultados = []

    for idx, evento in enumerate(eventos, start=1):
        print(f"🔍 Analizando evento {idx}/{len(eventos)}...")
        prompt = generate_prompt(evento)
        respuesta = rag_chain.run(prompt)
        resultados.append({
            "evento": evento,
            "respuesta_llm": respuesta
        })

    # 4. Guardar resultados
    with open(ruta_resultado, "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Análisis completado. Resultados guardados en: {ruta_resultado}")
