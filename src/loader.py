import os
import logging
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configurar logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def load_document(file_path: str) -> List[Document]:
    """
    Carga un documento PDF o CSV y retorna una lista de objetos Document de LangChain.
    
    Args:
        file_path (str): Ruta al archivo a cargar.
        
    Returns:
        List[Document]: Lista de documentos cargados.
        
    Raises:
        ValueError: Si el formato de archivo no está soportado.
        FileNotFoundError: Si el archivo no existe.
    """
    if not os.path.exists(file_path):
        logger.error(f"El archivo no existe en la ruta: {file_path}")
        raise FileNotFoundError(f"Archivo no encontrado: {file_path}")

    _, ext = os.path.splitext(file_path.lower())
    logger.info(f"Cargando archivo: {file_path} con extensión: {ext}")

    try:
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            logger.info(f"PDF cargado con éxito. Total páginas: {len(docs)}")
            return docs
        elif ext == ".csv":
            # Usar CSVLoader con codificación UTF-8
            loader = CSVLoader(file_path, encoding="utf-8")
            docs = loader.load()
            logger.info(f"CSV cargado con éxito. Total filas/documentos: {len(docs)}")
            return docs
        else:
            logger.error(f"Extensión de archivo '{ext}' no soportada.")
            raise ValueError(f"Formato no soportado. Debe ser PDF o CSV, recibido: {ext}")
            
    except Exception as e:
        logger.error(f"Error al cargar el documento: {str(e)}")
        raise e

def split_documents(documents: List[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    """
    Divide los documentos en fragmentos (chunks) más pequeños.
    
    Args:
        documents (List[Document]): Lista de documentos de LangChain.
        chunk_size (int): Tamaño máximo de cada fragmento.
        chunk_overlap (int): Solapamiento entre fragmentos.
        
    Returns:
        List[Document]: Lista de fragmentos de documentos.
    """
    logger.info(f"Dividiendo {len(documents)} documentos con chunk_size={chunk_size} y chunk_overlap={chunk_overlap}")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = splitter.split_documents(documents)
    logger.info(f"Documentos divididos con éxito. Total fragmentos generados: {len(chunks)}")
    return chunks
