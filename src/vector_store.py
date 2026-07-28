import os
import logging
from typing import List
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS

# Configurar logging
logger = logging.getLogger(__name__)

def build_vector_store(
    chunks: List[Document], 
    embeddings: Embeddings, 
    save_path: str = "faiss_index"
) -> FAISS:
    """
    Crea una base de datos vectorial FAISS a partir de fragmentos de texto y la guarda localmente.
    
    Args:
        chunks (List[Document]): Lista de fragmentos de documentos de LangChain.
        embeddings (Embeddings): Modelo de embeddings a utilizar.
        save_path (str): Carpeta donde se guardará el índice de FAISS.
        
    Returns:
        FAISS: Instancia de la base de datos vectorial FAISS creada.
    """
    logger.info(f"Construyendo base vectorial FAISS con {len(chunks)} fragmentos...")
    try:
        vector_store = FAISS.from_documents(chunks, embeddings)
        
        # Crear directorios si no existen
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        
        vector_store.save_local(save_path)
        logger.info(f"Base vectorial FAISS guardada correctamente en: {save_path}")
        return vector_store
    except Exception as e:
        logger.error(f"Error al construir la base vectorial FAISS: {str(e)}")
        raise e

def load_vector_store(save_path: str, embeddings: Embeddings) -> FAISS:
    """
    Carga una base de datos vectorial FAISS desde el almacenamiento local.
    
    Args:
        save_path (str): Carpeta donde está guardado el índice FAISS.
        embeddings (Embeddings): Modelo de embeddings correspondiente.
        
    Returns:
        FAISS: Instancia de FAISS cargada.
        
    Raises:
        FileNotFoundError: Si el índice no existe en la ruta dada.
    """
    if not os.path.exists(save_path):
        logger.error(f"Índice FAISS no encontrado en la ruta: {save_path}")
        raise FileNotFoundError(f"Índice FAISS no encontrado: {save_path}")
        
    logger.info(f"Cargando base vectorial FAISS desde: {save_path}")
    try:
        # Se requiere allow_dangerous_deserialization=True para cargar archivos FAISS locales de forma segura
        vector_store = FAISS.load_local(
            save_path, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
        logger.info("Base vectorial FAISS cargada con éxito.")
        return vector_store
    except Exception as e:
        logger.error(f"Error al cargar la base vectorial FAISS: {str(e)}")
        raise e

def query_vector_store(
    vector_store: FAISS, 
    query: str, 
    k: int = 4
) -> List[Document]:
    """
    Realiza una búsqueda de similitud sobre la base vectorial y retorna los K fragmentos más relevantes.
    
    Args:
        vector_store (FAISS): Instancia de la base de datos vectorial FAISS.
        query (str): Pregunta/consulta en lenguaje natural.
        k (int): Cantidad de fragmentos a recuperar.
        
    Returns:
        List[Document]: Lista de fragmentos relevantes.
    """
    logger.info(f"Consultando base vectorial por: '{query}' (k={k})")
    try:
        results = vector_store.similarity_search(query, k=k)
        logger.info(f"Búsqueda finalizada. Encontrados {len(results)} fragmentos.")
        return results
    except Exception as e:
        logger.error(f"Error al buscar en la base vectorial: {str(e)}")
        raise e
