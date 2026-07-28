import os
import logging
from typing import Dict, Any, List
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv(override=True)

# Configurar logging
logger = logging.getLogger(__name__)

# Plantilla de Prompt RAG estricta
RAG_PROMPT_TEMPLATE = """Eres un asistente de Inteligencia Artificial experto y servicial. Tu tarea es responder preguntas del usuario basándote ÚNICAMENTE en la información proporcionada en el siguiente contexto.

Reglas estrictas:
1. Utiliza exclusivamente la información del contexto para responder. No inventes datos, hechos ni suposiciones.
2. Si la respuesta a la pregunta no se encuentra explícitamente en el contexto provisto, responde exactamente con la siguiente frase, sin añadir más texto: "No encontré esa información en la base de conocimiento."
3. No utilices tu conocimiento externo previo para responder preguntas si el contexto no lo menciona.
4. Mantén la respuesta precisa y directa.

Contexto recuperado:
{context}

Pregunta del usuario: {question}

Respuesta:"""

def get_llm() -> BaseChatModel:
    """
    Inicializa y retorna la clase de ChatModel (LLM) correspondiente basada en las claves del entorno.
    Prioriza Google GenAI si la clave está disponible, de lo contrario busca OpenAI.
    
    Returns:
        BaseChatModel: Instancia de LLM de LangChain.
        
    Raises:
        ValueError: Si no se configuran las claves necesarias en las variables de entorno.
    """
    gemini_key = os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    # Limpiar posibles strings vacíos/placeholders
    if gemini_key:
        gemini_key = gemini_key.strip().strip('"').strip("'")
    if openai_key:
        openai_key = openai_key.strip().strip('"').strip("'")

    if gemini_key and gemini_key != "tu_api_key_de_google_aqui" and gemini_key != "":
        logger.info("Inicializando ChatGoogleGenerativeAI (gemini-flash-latest)...")
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            # Temperatura 0 para evitar inventar respuestas y asegurar consistencia
            return ChatGoogleGenerativeAI(
                model="gemini-flash-latest",
                temperature=0.0,
                google_api_key=gemini_key
            )
        except ImportError:
            logger.error("No se pudo importar ChatGoogleGenerativeAI. Asegúrate de instalar langchain-google-genai.")
            raise
            
    elif openai_key and openai_key != "tu_api_key_de_openai_aqui" and openai_key != "":
        logger.info("Inicializando ChatOpenAI (gpt-4o-mini)...")
        try:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0.0,
                openai_api_key=openai_key
            )
        except ImportError:
            logger.error("No se pudo importar ChatOpenAI. Asegúrate de instalar langchain-openai.")
            raise
            
    else:
        msg = (
            "No se configuró ninguna clave de API válida en el entorno. "
            "Por favor, configure GEMINI_API_KEY u OPENAI_API_KEY en su archivo .env."
        )
        logger.error(msg)
        raise ValueError(msg)

def format_docs(docs: List[Any]) -> str:
    """Formatéa una lista de documentos para el contexto del prompt."""
    return "\n\n".join(doc.page_content for doc in docs)

def answer_question(
    query: str, 
    vector_store: FAISS, 
    llm: BaseChatModel, 
    k: int = 4
) -> Dict[str, Any]:
    """
    Ejecuta el flujo RAG: busca fragmentos similares en FAISS, arma el prompt y consulta al LLM.
    
    Args:
        query (str): Pregunta del usuario.
        vector_store (FAISS): Base de datos vectorial FAISS.
        llm (BaseChatModel): Modelo de lenguaje.
        k (int): Cantidad de fragmentos a recuperar del vector store.
        
    Returns:
        Dict[str, Any]: Diccionario con la respuesta ("answer") y los documentos de origen ("source_documents").
    """
    logger.info(f"Procesando pregunta RAG: '{query}'")
    
    # 1. Recuperar contexto de FAISS
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    source_docs = retriever.invoke(query)
    
    context = format_docs(source_docs)
    
    # 2. Configurar la cadena LangChain
    prompt = PromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    
    # 3. Invocar al LLM
    try:
        response = chain.invoke({"context": context, "question": query})
        answer = response.strip()
        
        logger.info(f"Respuesta generada con éxito. Longitud: {len(answer)}")
        return {
            "answer": answer,
            "source_documents": source_docs
        }
    except Exception as e:
        logger.error(f"Error al generar respuesta desde el LLM: {str(e)}")
        raise e
