import os
import logging
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv(override=True)

# Configurar logging por defecto
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def setup_logging():
    """Configura el sistema de logging para el proyecto."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler()
        ]
    )

def validate_environment() -> dict:
    """
    Valida si las variables de entorno obligatorias están configuradas y si las carpetas existen.
    
    Returns:
        dict: Resumen del estado del entorno.
    """
    gemini_key = os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    # Limpiar posibles strings vacíos/placeholders
    if gemini_key:
        gemini_key = gemini_key.strip().strip('"').strip("'")
    if openai_key:
        openai_key = openai_key.strip().strip('"').strip("'")

    gemini_valid = gemini_key is not None and gemini_key != "tu_api_key_de_google_aqui" and gemini_key != ""
    openai_valid = openai_key is not None and openai_key != "tu_api_key_de_openai_aqui" and openai_key != ""

    status = {
        "gemini_api_key_configured": gemini_valid,
        "openai_api_key_configured": openai_valid,
        "at_least_one_key_configured": gemini_valid or openai_valid,
        "recommended_provider": "Google Gemini" if gemini_valid else ("OpenAI" if openai_valid else "Ninguno")
    }

    if not status["at_least_one_key_configured"]:
        logger.warning("ALERTA: No se configuró ninguna clave de API en el archivo .env. El chatbot fallará al responder.")
    else:
        logger.info(f"Entorno validado. Proveedor recomendado: {status['recommended_provider']}")

    return status

def ensure_project_directories():
    """Garantiza la existencia de las carpetas mínimas requeridas por el proyecto."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    directories = ["data", "screenshots", "tests", "src"]
    
    for folder in directories:
        path = os.path.join(base_dir, folder)
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
            logger.info(f"Creada carpeta del proyecto: {folder} en {path}")
