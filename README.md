# Agente Inteligente RAG - Consultas OCI (Challenge Alura)

Este proyecto implementa un agente inteligente capaz de responder preguntas en lenguaje natural utilizando la técnica **RAG (Retrieval Augmented Generation)**. El agente lee un documento de referencia (en formato PDF o CSV) sobre **Oracle Cloud Infrastructure (OCI)**, genera fragmentos semánticos, crea representaciones vectoriales (embeddings) y busca la información relevante en una base de datos vectorial local (**FAISS**) para alimentar a un Modelo de Lenguaje Grande (**LLM**) de Google Gemini o de OpenAI, garantizando respuestas precisas y libres de alucinaciones.

---

## 🏗️ Arquitectura del Sistema

El flujo de procesamiento de información sigue un esquema RAG clásico y seguro:

```
[ Usuario ]
     │  (Pregunta en lenguaje natural)
     ▼
[ Interfaz Streamlit ]
     │
     ▼
[ LangChain Orchestrator ] ──(Genera embeddings de la consulta)──► [ Embeddings Model ]
     │                                                                   │
     ▼                                                                   ▼
[ Búsqueda por Similitud ] ◄──(Retorna chunks de texto relevantes)─── [ FAISS Vector Store ]
     │
     ▼
[ Prompt RAG Estricto ] 
     │ (Pregunta + Contexto Recuperado)
     ▼
[ LLM (Gemini / OpenAI) ]
     │
     ▼
[ Respuesta del Agente ] 
```

### Flujo de Datos Técnico:
1. **Pregunta del usuario:** Ingresa por la interfaz de Streamlit.
2. **Embeddings:** Se computa el embedding vector de la pregunta usando el modelo activo.
3. **Búsqueda Vectorial:** FAISS busca los 4 fragmentos de texto con menor distancia de coseno (más similares).
4. **LLM:** Recibe la pregunta junto con los fragmentos de contexto recuperados mediante un prompt con reglas estrictas de no invención.
5. **Respuesta:** Si el contexto contiene la respuesta, la redacta; de lo contrario, responde *"No encontré esa información en la base de conocimiento."*

---

## 🛠️ Tecnologías Utilizadas

- **Python 3.11+**: Lenguaje de programación base.
- **Streamlit**: Framework de interfaz web reactiva y moderna.
- **LangChain**: Orquestador principal para tuberías RAG, prompts e integraciones de LLM.
- **FAISS (Facebook AI Similarity Search)**: Biblioteca de búsqueda de similitud local rápida y eficiente.
- **Google Gemini API**: Modelo LLM por defecto (`gemini-1.5-flash`) y modelo de embeddings (`text-embedding-004`).
- **OpenAI API**: Modelo LLM alternativo (`gpt-4o-mini`) y embeddings (`text-embedding-3-small`).
- **PyPDF**: Cargador y parseador de documentos PDF.
- **Pandas**: Cargador y parseador para archivos CSV.
- **python-dotenv**: Gestión de configuraciones mediante variables de entorno en archivo `.env`.
- **pytest**: Framework de pruebas unitarias automatizadas.
- **ReportLab**: Utilizado para generar dinámicamente el documento PDF de demostración.

---

## 📂 Estructura del Proyecto

La estructura del código sigue un estándar profesional modular:

```
proyecto-agente-ia/
│
├── app.py                      # Punto de entrada de la interfaz de Streamlit
├── requirements.txt            # Dependencias del proyecto
├── .env.example                # Plantilla de variables de entorno
├── .env                        # Variables de entorno locales (ignoradas en git)
├── .gitignore                  # Definición de exclusiones de archivos en git
├── Dockerfile                  # Empaquetado en contenedor para despliegue
│
├── src/                        # Código fuente modular
│   ├── loader.py               # Módulo de carga y división de documentos (PDF/CSV)
│   ├── embeddings.py           # Módulo de inicialización de embeddings (Gemini/OpenAI)
│   ├── vector_store.py         # Creación, persistencia y búsqueda de índices FAISS
│   ├── chatbot.py              # Lógica de prompts, invocación de LLM y control de RAG
│   ├── utils.py                # Validaciones del entorno y configuración de carpetas
│   └── generate_sample_pdf.py  # Generador automático del PDF de base de conocimiento
│
├── data/                       # Almacenamiento de documentos base de conocimiento
│   └── documento.pdf           # Archivo PDF de muestra autogenerado
│
├── screenshots/                # Evidencias del proyecto
│   └── deploy.png              # Captura del sistema en funcionamiento
│
└── tests/                      # Suite de pruebas automatizadas
    ├── test_loader.py          # Pruebas del cargador de PDF y fraccionador de texto
    └── test_vector_store.py    # Pruebas de base de datos FAISS locales con Mock embeddings
```

---

## ⚙️ Instalación y Configuración Local

Sigue estos pasos detallados para ejecutar el proyecto en tu entorno local:

### 1. Clonar el repositorio
```bash
git clone https://github.com/tu-usuario/proyecto-agente-ia.git
cd proyecto-agente-ia
```

### 2. Crear entorno virtual
Crea un entorno aislado para evitar conflictos de dependencias:
```bash
# En Windows:
python -m venv venv
venv\Scripts\activate

# En macOS/Linux:
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias
Instala todos los paquetes requeridos especificados en `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 4. Configurar variables de entorno
Crea tu archivo de entorno a partir de la plantilla y edítalo:
```bash
cp .env.example .env
```
Abre `.env` y añade tu clave de API correspondiente:
- Para usar Gemini (recomendado): añade tu clave en `GEMINI_API_KEY`.
- Para usar OpenAI: añade tu clave en `OPENAI_API_KEY`.

*(Nota: El agente priorizará Gemini de forma automática si ambas claves están declaradas).*

### 5. Generar PDF de demostración (Opcional)
El proyecto incluye un script para generar automáticamente un PDF de ejemplo sobre OCI a fin de que puedas probarlo de inmediato:
```bash
python src/generate_sample_pdf.py
```
Esto creará el archivo en `data/documento.pdf`.

---

## 🚀 Ejecución de la Aplicación

Inicia el servidor local de Streamlit con el siguiente comando:

```bash
# Comando recomendado (evita problemas de PATH en Windows)
python -m streamlit run app.py

# O bien, si tienes la carpeta Scripts de Python configurada en tu PATH:
streamlit run app.py
```
La aplicación se abrirá automáticamente en tu navegador web predeterminado en la dirección:
`http://localhost:8501`

---

## 🧪 Ejecución de Pruebas Unitarias
El proyecto incluye pruebas automatizadas para validar la carga de archivos y operaciones FAISS offline (usando mock embeddings). Puedes ejecutarlas mediante:
```bash
python -m pytest tests/
```

---

## 💬 Ejemplos de Preguntas y Respuestas del Agente

A continuación se muestran ejemplos reales del comportamiento del chatbot usando el documento autogenerado en `data/documento.pdf`:

### Pregunta 1
> **Usuario:** ¿Qué es Oracle Cloud?
>
> **Agente:** Oracle Cloud Infrastructure (OCI) es una plataforma integral de servicios en la nube de nivel empresarial. Está diseñada específicamente para ofrecer informática de alto rendimiento (HPC), almacenamiento de base de datos rápido, redes de latencia ultra baja, y servicios gestionados autónomos bajo un concepto de arquitectura sin sobresuscripción.

### Pregunta 2
> **Usuario:** ¿Cuáles son las ventajas del servicio?
>
> **Agente:** Las principales ventajas de utilizar OCI son:
> 1. **Rendimiento predecible:** Recursos dedicados de CPU y memoria sin sobreventa.
> 2. **Bases de Datos Autónomas:** Automatización del parcheado, afinación y seguridad mediante Machine Learning (Oracle Autonomous Database).
> 3. **Seguridad por diseño:** Cifrado automático en tránsito y reposo, y aislamiento estricto de red.
> 4. **Topología de red plana:** Minimiza saltos entre servidores y garantiza anchos de banda simétricos de alta velocidad.
> 5. **Costos eficientes:** Modelos de precios altamente competitivos y estables a nivel global.

### Pregunta 3
> **Usuario:** ¿Qué contiene el documento?
>
> **Agente:** Este documento contiene una guía conceptual e introductoria sobre la infraestructura en la nube de Oracle (OCI), las ventajas de su servicio y un resumen técnico sobre el despliegue y administración de aplicaciones y agentes de IA modernos en su ecosistema.

### Pregunta 4
> **Usuario:** Resume el capítulo 3.
>
> **Agente:** El Capítulo 3 describe el proceso detallado para desplegar un agente inteligente en Oracle Cloud:
> - **A) Creación de la instancia:** Se aprovisiona una máquina virtual (Compute VM) con Oracle Linux u Ubuntu.
> - **B) Conexión e instalación:** Conexión vía SSH para instalar Python 3.11+ y Git, y clonar el repositorio.
> - **C) Configuración del entorno:** Instalación de dependencias (requirements.txt) y definición de variables de entorno (.env).
> - **D) Apertura de puertos:** Edición de la Security List de la VCN para habilitar tráfico en el puerto 8501 (Streamlit).
> - **E) Ejecución y Acceso:** Ejecución de 'streamlit run app.py' y acceso público usando la dirección IP pública de la instancia.

### Pregunta 5 (Pregunta no existente en el documento)
> **Usuario:** ¿Quién fundó la empresa Microsoft?
>
> **Agente:** No encontré esa información en la base de conocimiento.

---

## ☁️ Despliegue en Oracle Cloud Infrastructure (OCI)

Para desplegar la aplicación Streamlit de forma permanente y pública en Oracle Cloud, sigue estos pasos:

### 1. Crear una Instancia de Cómputo (Compute Instance)
1. Inicia sesión en la **Consola de OCI**.
2. Ve al menú de navegación -> **Compute** -> **Instances**.
3. Haz clic en **Create Instance**.
4. Selecciona un nombre representativo, elige el compartimento y selecciona un sistema operativo compatible (recomendado: **Oracle Linux** o **Ubuntu Server**).
5. En la sección **Shape**, elige `VM.Standard.E4.Flex` o similar (dentro de la capa Always Free si está disponible).
6. Configura tu clave pública SSH para permitir el acceso posterior.
7. Haz clic en **Create**.

### 2. Abrir el puerto de red en la Consola de OCI (Security List)
Streamlit opera por defecto en el puerto `8501`. Debes habilitar el tráfico de entrada:
1. En la página de la instancia recién creada, haz clic en el enlace de la **Virtual Cloud Network (VCN)** y luego en la **Subnet**.
2. Haz clic en el nombre de la **Default Security List**.
3. Presiona el botón **Add Ingress Rules**.
4. Rellena los datos de la regla:
   - **Source Type:** CIDR
   - **Source CIDR:** `0.0.0.0/0` (permite tráfico de cualquier IP)
   - **IP Protocol:** TCP
   - **Destination Port Range:** `8501`
   - **Description:** Permitir tráfico HTTP para interfaz Streamlit Chatbot.
5. Presiona **Add Ingress Rules**.

### 3. Conexión SSH y Configuración de la Instancia Virtual
Conéctate por terminal a tu máquina virtual utilizando la IP pública provista por OCI:
```bash
ssh -i /ruta/a/tu/clave_privada opc@IP_PUBLICA
```
*(Usa `ubuntu` como usuario en lugar de `opc` si seleccionaste el sistema operativo Ubuntu)*.

Una vez dentro, instala las herramientas básicas de Python, git y dependencias locales:
```bash
# Actualizar el sistema e instalar python y git (Ejemplo para Oracle Linux/RHEL)
sudo dnf update -y
sudo dnf install git python3 python3-pip -y

# Clonar el proyecto
git clone https://github.com/tu-usuario/proyecto-agente-ia.git
cd proyecto-agente-ia

# Crear y activar entorno virtual
python3 -m venv venv
source venv/bin/activate

# Instalar requisitos de python
pip install -r requirements.txt

# Configurar variables de entorno reales en el servidor
cp .env.example .env
nano .env  # Configura tus API keys reales aquí
```

### 4. Configurar Firewall en la VM (Linux)
Además del Security List de OCI, los firewalls locales de la máquina virtual bloquean conexiones externas por defecto. Ejecuta lo siguiente para abrir el puerto 8501 localmente:

**En Oracle Linux / RHEL:**
```bash
sudo firewall-cmd --permanent --add-port=8501/tcp
sudo firewall-cmd --reload
```

**En Ubuntu Server:**
```bash
sudo ufw allow 8501/tcp
```

### 5. Ejecutar la Aplicación en Segundo Plano
Para asegurar que Streamlit continúe ejecutándose cuando cierres la sesión SSH, ejecuta el servidor usando `nohup` o `screen`:
```bash
nohup streamlit run app.py --server.port=8501 --server.address=0.0.0.0 > streamlit.log 2>&1 &
```
Ahora puedes cerrar tu sesión SSH con total tranquilidad.

---

### 🌐 Datos de Acceso de Despliegue

- **Enlace público:**
  https://IP_PUBLICA:8501

- **Captura del despliegue en funcionamiento:**
  ![Despliegue del Agente IA en Streamlit](screenshots/deploy.png)

---

## 📈 Historial Sugerido de Commits para GitHub

Para mantener un control de versiones limpio y profesional, te sugerimos realizar los siguientes commits de forma secuencial al subir el proyecto a GitHub:

1. `feat: Initial project structure and requirements configuration`
2. `feat: Add PyPDF and CSV document loaders with text splitter module`
3. `feat: Implement dynamic embeddings helper supporting Gemini and OpenAI`
4. `feat: Create local FAISS vector database builder and search module`
5. `feat: Develop core chatbot retrieval and strict prompt RAG logic`
6. `feat: Design premium dark-themed Streamlit chat user interface`
7. `test: Add automated unit tests for loaders and vector stores`
8. `docs: Implement comprehensive README and OCI deployment guide`

---

## 🔮 Futuras Mejoras

1. **Memoria Conversacional Avanzada:** Integrar memoria temporal (`ConversationBufferWindowMemory`) para que el agente recuerde el contexto de los mensajes anteriores dentro de la misma sesión.
2. **Evaluación RAG automatizada:** Incorporar métricas de evaluación usando frameworks como Ragas para medir precisión, fidelidad al contexto y relevancia de las respuestas.
3. **Indexación Multi-Archivo:** Permitir subir y buscar simultáneamente en múltiples documentos organizados semánticamente en colecciones.
4. **Soporte OCR:** Añadir procesamiento óptico de caracteres (OCR) mediante PyTesseract para habilitar la carga de documentos PDF escaneados o imágenes de texto.
