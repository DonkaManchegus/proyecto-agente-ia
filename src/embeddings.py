import os
import logging
from langchain_core.embeddings import Embeddings
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv(override=True)

# Configurar logging
logger = logging.getLogger(__name__)

def get_embeddings() -> Embeddings:
    """
    Inicializa y retorna la clase de Embeddings correspondiente basada en las claves del entorno.
    Prioriza Google GenAI si la clave está disponible, de lo contrario busca OpenAI.
    
    Returns:
        Embeddings: Objeto de embeddings de LangChain.
        
    Raises:
        ValueError: Si no se configuran las claves necesarias en las variables de entorno.
    """
    gemini_key = os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    # Si vienen con marcadores vacíos o literales del .env, limpiarlos
    if gemini_key:
        gemini_key = gemini_key.strip().strip('"').strip("'")
    if openai_key:
        openai_key = openai_key.strip().strip('"').strip("'")

    # Verificar disponibilidad
    if gemini_key and gemini_key != "tu_api_key_de_google_aqui" and gemini_key != "":
        logger.info("Inicializando GoogleGenerativeAIEmbeddings (models/gemini-embedding-001)...")
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            return GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                google_api_key=gemini_key
            )
        except ImportError:
            logger.error("No se pudo importar GoogleGenerativeAIEmbeddings. Asegúrate de instalar langchain-google-genai.")
            raise

    elif openai_key and openai_key != "tu_api_key_de_openai_aqui" and openai_key != "":
        logger.info("Inicializando OpenAIEmbeddings (text-embedding-3-small)...")
        try:
            from langchain_openai import OpenAIEmbeddings
            return OpenAIEmbeddings(
                model="text-embedding-3-small",
                openai_api_key=openai_key
            )
        except ImportError:
            logger.error("No se pudo importar OpenAIEmbeddings. Asegúrate de instalar langchain-openai.")
            raise

    else:
        msg = (
            "No se configuró ninguna clave de API válida en el entorno. "
            "Por favor, configure GEMINI_API_KEY u OPENAI_API_KEY en su archivo .env."
        )
        logger.error(msg)
        raise ValueError(msg)
