import os
import shutil
import streamlit as st
from dotenv import load_dotenv

# Cargar configuración y asegurar directorios
from src.utils import validate_environment, ensure_project_directories
ensure_project_directories()
load_dotenv(override=True)

# Validar estado de variables de entorno
env_status = validate_environment()

from src.loader import load_document, split_documents
from src.embeddings import get_embeddings
from src.vector_store import build_vector_store, load_vector_store, query_vector_store
from src.chatbot import get_llm, answer_question

# Configuración de página de Streamlit
st.set_page_config(
    page_title="Agente IA - RAG Chatbot (Alura)",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inyectar estilos CSS de alta calidad
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&display=swap');
    
    /* Configurar tipografía global */
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Fondo con gradiente oscuro futurista */
    .stApp {
        background: radial-gradient(circle at 50% 50%, #171b30 0%, #0c0e18 100%);
        color: #f1f5f9;
    }
    
    /* Panel lateral (Sidebar) glassmorphism */
    section[data-testid="stSidebar"] {
        background-color: rgba(12, 14, 24, 0.85) !important;
        backdrop-filter: blur(15px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Título principal con gradiente de color */
    .gradient-title {
        background: linear-gradient(135deg, #FF6600 0%, #FFA500 50%, #00C8FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 5px;
        text-shadow: 0px 4px 15px rgba(255, 102, 0, 0.15);
    }
    
    /* Tarjeta o contenedor premium */
    .premium-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 20px;
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    .premium-card:hover {
        border-color: rgba(255, 102, 0, 0.3);
        box-shadow: 0 8px 32px 0 rgba(255, 102, 0, 0.08);
    }
    
    /* Estilos de chat personalizados */
    .chat-row {
        display: flex;
        margin-bottom: 18px;
        width: 100%;
        animation: fadeIn 0.4s ease;
    }
    .user-row {
        justify-content: flex-end;
    }
    .agent-row {
        justify-content: flex-start;
    }
    
    .chat-bubble {
        max-width: 75%;
        padding: 14px 18px;
        border-radius: 18px;
        font-size: 1rem;
        line-height: 1.5;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.15);
    }
    .user-bubble {
        background: linear-gradient(135deg, #FF6600 0%, #FF8800 100%);
        color: white;
        border-bottom-right-radius: 4px;
    }
    .agent-bubble {
        background: rgba(255, 255, 255, 0.07);
        color: #e2e8f0;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-bottom-left-radius: 4px;
    }
    
    .source-container {
        margin-top: 8px;
        padding-top: 6px;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    .source-tag {
        font-size: 0.75rem;
        color: #a0aec0;
        display: inline-block;
        background: rgba(0, 0, 0, 0.25);
        padding: 3px 8px;
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-right: 6px;
        margin-top: 4px;
    }
    
    /* Botones de sugerencia */
    .stButton > button {
        background: rgba(255, 255, 255, 0.05) !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 20px !important;
        padding: 6px 16px !important;
        font-size: 0.85rem !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #FF6600 0%, #FF8800 100%) !important;
        border-color: transparent !important;
        color: white !important;
        transform: translateY(-2px);
    }
    
    /* Indicadores de estado */
    .status-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .status-active {
        background-color: rgba(46, 213, 115, 0.15);
        color: #2ed573;
        border: 1px solid rgba(46, 213, 115, 0.3);
    }
    .status-inactive {
        background-color: rgba(255, 71, 87, 0.15);
        color: #ff4757;
        border: 1px solid rgba(255, 71, 87, 0.3);
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

# Inicializar estados de la sesión
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_doc" not in st.session_state:
    st.session_state.current_doc = "data/documento.pdf"
if "suggested_question" not in st.session_state:
    st.session_state.suggested_question = None

# Sidebar - Configuración y Control
st.sidebar.markdown("<h2 style='text-align: center; color: #f1f5f9; font-weight: 700; margin-bottom: 20px;'>⚙️ Configuración</h2>", unsafe_allow_html=True)

# 1. Selección de LLM Provider
provider = st.sidebar.selectbox(
    "Proveedor de Inteligencia Artificial:",
    options=["Google Gemini", "OpenAI"],
    index=0 if env_status["gemini_api_key_configured"] else (1 if env_status["openai_api_key_configured"] else 0)
)

# Guardar en variables de entorno temporales según el proveedor activo
selected_key_valid = False
if provider == "Google Gemini":
    key_status_html = '<span class="status-badge status-active">Clave Activa</span>' if env_status["gemini_api_key_configured"] else '<span class="status-badge status-inactive">Clave Faltante</span>'
    selected_key_valid = env_status["gemini_api_key_configured"]
else:
    key_status_html = '<span class="status-badge status-active">Clave Activa</span>' if env_status["openai_api_key_configured"] else '<span class="status-badge status-inactive">Clave Faltante</span>'
    selected_key_valid = env_status["openai_api_key_configured"]

st.sidebar.markdown(f"<div style='margin-bottom: 20px;'>Estado del proveedor: {key_status_html}</div>", unsafe_allow_html=True)

# Configurar el nombre de la carpeta FAISS según el proveedor para evitar colisión de dimensiones
provider_suffix = "gemini" if provider == "Google Gemini" else "openai"
vector_db_dir = f"faiss_index_{provider_suffix}"

# 2. Carga de nuevo documento
st.sidebar.markdown("<hr style='border-color: rgba(255,255,255,0.05);'/>", unsafe_allow_html=True)
st.sidebar.markdown("<h3 style='font-size: 1.1rem; font-weight: 600; margin-bottom: 10px;'>📂 Subir nuevo documento</h3>", unsafe_allow_html=True)
uploaded_file = st.sidebar.file_uploader("Elige un archivo PDF o CSV", type=["pdf", "csv"])

# Procesar carga de archivo
if uploaded_file is not None and selected_key_valid:
    # Ruta destino
    os.makedirs("data", exist_ok=True)
    temp_path = os.path.join("data", uploaded_file.name)
    
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    if st.session_state.current_doc != temp_path:
        st.session_state.current_doc = temp_path
        
        # Resetear índice para forzar reconstrucción
        if os.path.exists(vector_db_dir):
            shutil.rmtree(vector_db_dir)
            
        st.sidebar.success(f"Archivo cargado: {uploaded_file.name}")
        st.session_state.messages = [] # Limpiar chat anterior
        st.rerun()

# 3. OCI Info en Sidebar
st.sidebar.markdown("<hr style='border-color: rgba(255,255,255,0.05);'/>", unsafe_allow_html=True)
st.sidebar.markdown("""
<div class="premium-card" style="padding: 12px; font-size: 0.85rem; border-color: rgba(255, 102, 0, 0.2);">
    <h4 style="color: #FF6600; margin: 0 0 8px 0; font-weight: 600;">☁️ Oracle Cloud (OCI)</h4>
    <p style="margin: 0; color: #a0aec0; line-height: 1.4;">
        Desplegado en instancia VM.Standard. Puerto de servicio configurado en la Security List: <b>8501</b>.
    </p>
</div>
""", unsafe_allow_html=True)


# Main Content Area
st.markdown('<h1 class="gradient-title">🤖 Agente RAG - Base de Conocimiento</h1>', unsafe_allow_html=True)
st.markdown("<p style='color: #a0aec0; font-size: 1.1rem; margin-top:0; margin-bottom: 25px;'>Pregunta sobre la base de conocimiento estructurada de Oracle Cloud Infrastructure (OCI).</p>", unsafe_allow_html=True)

# Comprobar claves antes de continuar
if not selected_key_valid:
    st.error(f"⚠️ ATENCIÓN: No se ha detectado una clave de API válida para **{provider}** en el archivo `.env`. Por favor complete la clave antes de continuar.")
    st.info("💡 **Cómo solucionarlo**: Abra el archivo `.env` en la raíz del proyecto y configure `GEMINI_API_KEY` u `OPENAI_API_KEY` con su clave de proveedor.")
    st.stop()

# Helper para cargar base de datos vectorial
@st.cache_resource(show_spinner=False)
def load_rag_components(doc_path: str, provider_name: str, db_dir: str):
    try:
        embeddings = get_embeddings()
        
        # Si no existe la base vectorial, la construimos
        if not os.path.exists(db_dir):
            if not os.path.exists(doc_path):
                # Si no existe, intentar generar el default si es data/documento.pdf
                if doc_path == "data/documento.pdf":
                    from src.generate_sample_pdf import generate_pdf
                    generate_pdf(doc_path)
                else:
                    return None, f"El documento no existe en: {doc_path}"
                    
            docs = load_document(doc_path)
            chunks = split_documents(docs)
            vector_store = build_vector_store(chunks, embeddings, db_dir)
            return vector_store, f"Base vectorial creada y guardada con éxito ({len(chunks)} fragmentos)."
        else:
            vector_store = load_vector_store(db_dir, embeddings)
            return vector_store, "Cargada base vectorial FAISS existente de la memoria local."
            
    except Exception as e:
        return None, f"Error al inicializar componentes RAG: {str(e)}"

# Inicializar componentes RAG
with st.spinner("Inicializando base de datos vectorial..."):
    vector_store, status_msg = load_rag_components(
        st.session_state.current_doc, 
        provider, 
        vector_db_dir
    )

if vector_store is None:
    st.error(f"Error al cargar el agente: {status_msg}")
    st.stop()

# Mostrar información del documento cargado
filename = os.path.basename(st.session_state.current_doc)
st.markdown(f"""
<div class="premium-card" style="padding: 10px 20px; display: flex; justify-content: space-between; align-items: center;">
    <div>
        <span style="color: #a0aec0; font-size: 0.9rem;">Documento Activo:</span>
        <strong style="color: #FF6600; font-size: 1.05rem; margin-left: 5px;">{filename}</strong>
    </div>
    <div style="font-size: 0.9rem;">
        <span style="color: #a0aec0;">Modelo Activo:</span> 
        <strong style="color: #00C8FF; margin-left: 5px;">{provider} ({'gemini-flash-latest' if provider == 'Google Gemini' else 'gpt-4o-mini'})</strong>
    </div>
</div>
""", unsafe_allow_html=True)

# Sugerencias de Preguntas Rápidas (Alura Challenge)
st.markdown("<h4 style='font-size: 1rem; font-weight: 600; margin-bottom: 10px;'>💡 Preguntas sugeridas:</h4>", unsafe_allow_html=True)
col1, col2, col3, col4 = st.columns(4)

sug_questions = [
    "¿Qué es Oracle Cloud?",
    "¿Cuáles son las ventajas del servicio?",
    "¿Qué contiene el documento?",
    "Resume el capítulo 3."
]

if col1.button(sug_questions[0], key="q1", use_container_width=True):
    st.session_state.suggested_question = sug_questions[0]
if col2.button(sug_questions[1], key="q2", use_container_width=True):
    st.session_state.suggested_question = sug_questions[1]
if col3.button(sug_questions[2], key="q3", use_container_width=True):
    st.session_state.suggested_question = sug_questions[2]
if col4.button(sug_questions[3], key="q4", use_container_width=True):
    st.session_state.suggested_question = sug_questions[3]

# Renderizar Historial de Mensajes
chat_container = st.container()
with chat_container:
    for message in st.session_state.messages:
        role = message["role"]
        content = message["content"]
        
        if role == "user":
            st.markdown(f"""
            <div class="chat-row user-row">
                <div class="chat-bubble user-bubble">
                    {content}
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Mostrar la respuesta del agente junto con fuentes si existen
            sources_html = ""
            if "sources" in message and message["sources"]:
                tags = "".join(f'<span class="source-tag">📄 Pag. {doc.metadata.get("page", 0) + 1}</span>' for doc in message["sources"] if "page" in doc.metadata)
                if not tags:
                    tags = '<span class="source-tag">📄 Documento CSV/Texto</span>'
                sources_html = f'<div class="source-container">{tags}</div>'
                
            st.markdown(f"""
            <div class="chat-row agent-row">
                <div class="chat-bubble agent-bubble">
                    {content}
                    {sources_html}
                </div>
            </div>
            """, unsafe_allow_html=True)

# Cuadro de entrada de preguntas
user_query = st.chat_input("Escribe tu pregunta sobre el documento aquí...")

# Si se clickeó una sugerencia rápida, la cargamos como el query
if st.session_state.suggested_question:
    user_query = st.session_state.suggested_question
    st.session_state.suggested_question = None

# Procesar la entrada del usuario
if user_query:
    # 1. Agregar pregunta del usuario
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    # Renderizar pregunta del usuario inmediatamente
    st.markdown(f"""
    <div class="chat-row user-row">
        <div class="chat-bubble user-bubble">
            {user_query}
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # 2. Generar respuesta usando RAG
    with st.spinner("Buscando en base de conocimiento y generando respuesta..."):
        try:
            llm = get_llm()
            rag_response = answer_question(user_query, vector_store, llm)
            
            answer = rag_response["answer"]
            source_docs = rag_response["source_documents"]
            
            # Si el bot no encontró información, no mostramos las fuentes para no confundir al usuario
            if "No encontré esa información" in answer:
                source_docs = []
                
            # Guardar respuesta del bot en la sesión
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": source_docs
            })
            
            st.rerun()
            
        except Exception as e:
            st.error(f"Ocurrió un error al procesar tu pregunta: {str(e)}")
