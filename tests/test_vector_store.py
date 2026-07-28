import os
import shutil
import pytest
from typing import List
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from src.vector_store import build_vector_store, load_vector_store, query_vector_store

# Mock de embeddings para testear FAISS de forma aislada y sin llamadas de red
class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # Retorna vectores constantes con longitud fija (por ejemplo, 128 dimensiones)
        return [[0.2] * 128 for _ in texts]
        
    def embed_query(self, text: str) -> List[float]:
        return [0.2] * 128

def test_vector_store_flow():
    """Prueba el ciclo de vida completo del Vector Store (Construir, Guardar, Cargar y Consultar)."""
    test_db_dir = "tests/test_faiss_index"
    
    # Asegurar limpieza previa
    if os.path.exists(test_db_dir):
        shutil.rmtree(test_db_dir)
        
    chunks = [
        Document(page_content="Oracle Cloud Infrastructure es excelente.", metadata={"source": "doc1.pdf", "page": 0}),
        Document(page_content="Despliega aplicaciones Streamlit fácilmente.", metadata={"source": "doc1.pdf", "page": 1}),
        Document(page_content="El almacenamiento vectorial usa FAISS.", metadata={"source": "doc2.pdf", "page": 0})
    ]
    
    embeddings = FakeEmbeddings()
    
    try:
        # 1. Construir y Guardar
        vector_store = build_vector_store(chunks, embeddings, test_db_dir)
        assert vector_store is not None
        assert os.path.exists(test_db_dir)
        assert os.path.isfile(os.path.join(test_db_dir, "index.faiss"))
        assert os.path.isfile(os.path.join(test_db_dir, "index.pkl"))
        
        # 2. Cargar
        loaded_store = load_vector_store(test_db_dir, embeddings)
        assert loaded_store is not None
        
        # 3. Consultar
        query = "Streamlit"
        results = query_vector_store(loaded_store, query, k=3)
        assert len(results) == 3
        contents = [doc.page_content for doc in results]
        assert any("Streamlit" in text for text in contents)
        
    finally:
        # Limpieza de archivos de prueba
        if os.path.exists(test_db_dir):
            shutil.rmtree(test_db_dir)
