import os
import logging
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

logger = logging.getLogger(__name__)

def generate_pdf(output_path: str = "data/documento.pdf"):
    """
    Genera un archivo PDF estructurado con información detallada sobre Oracle Cloud Infrastructure
    y despliegues de IA, sirviendo como base de conocimiento inicial.
    """
    logger.info(f"Generando PDF de muestra en: {output_path}")
    
    # Crear carpeta contenedora si no existe
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    
    # Configurar documento
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=54,
        leftMargin=54,
        topMargin=54,
        bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    # Definir estilos personalizados
    title_style = ParagraphStyle(
        name="CustomTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=28,
        textColor=colors.HexColor("#FF6600"),  # Color representativo de Oracle
        alignment=0, # Izquierda
        spaceAfter=20
    )
    
    h1_style = ParagraphStyle(
        name="CustomH1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#333333"),
        spaceBefore=15,
        spaceAfter=10,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        name="CustomBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor("#555555"),
        spaceAfter=12
    )

    bullet_style = ParagraphStyle(
        name="CustomBullet",
        parent=styles["Bullet"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#555555"),
        leftIndent=20,
        firstLineIndent=-10,
        spaceAfter=6
    )

    story = []
    
    # Título Principal
    story.append(Paragraph("Oracle Cloud Infrastructure y Agentes Inteligentes", title_style))
    story.append(Spacer(1, 10))
    
    # Sección 1: Introducción
    story.append(Paragraph("1. ¿Qué es Oracle Cloud Infrastructure (OCI)?", h1_style))
    intro_text = (
        "Oracle Cloud Infrastructure (OCI) es una plataforma integral de servicios en la nube "
        "de nivel empresarial. OCI está diseñada específicamente para ofrecer informática de alto "
        "rendimiento (HPC), almacenamiento de base de datos rápido, redes de latencia ultra baja, "
        "y servicios gestionados autónomos. A diferencia de las nubes tradicionales de primera generación, "
        "OCI fue construida desde cero bajo un concepto de arquitectura sin sobresuscripción, permitiendo "
        "a las organizaciones ejecutar sus cargas de trabajo críticas con la máxima estabilidad, "
        "seguridad integrada por defecto y una excelente relación costo-beneficio."
    )
    story.append(Paragraph(intro_text, body_style))
    
    # Sección 2: Ventajas del Servicio
    story.append(Paragraph("2. Ventajas del Servicio de Oracle Cloud (OCI)", h1_style))
    ventajas_intro = "Las principales ventajas competitivas que diferencian a OCI en el mercado incluyen:"
    story.append(Paragraph(ventajas_intro, body_style))
    
    story.append(Paragraph("• <b>Rendimiento predecible:</b> OCI garantiza recursos dedicados de CPU y memoria sin sobreventa, asegurando un rendimiento estable.", bullet_style))
    story.append(Paragraph("• <b>Bases de Datos Autónomas:</b> Exclusividad de Oracle Autonomous Database, que automatiza el parcheado, afinación y seguridad mediante Machine Learning sin detener el servicio.", bullet_style))
    story.append(Paragraph("• <b>Seguridad por diseño (Security-First):</b> Cifrado de datos automático tanto en tránsito como en reposo, y aislamiento estricto a nivel de red.", bullet_style))
    story.append(Paragraph("• <b>Topología de red plana:</b> Minimiza saltos entre servidores y garantiza anchos de banda simétricos de alta velocidad para cargas pesadas.", bullet_style))
    story.append(Paragraph("• <b>Costos eficientes y transparentes:</b> Modelos de precios competitivos y predecibles en todas las regiones globales de Oracle.", bullet_style))
    story.append(Spacer(1, 8))

    # Sección 3: Qué contiene el documento
    story.append(Paragraph("3. Contenido del Documento de Referencia", h1_style))
    contenido_text = (
        "Este documento contiene una guía conceptual e introductoria sobre la infraestructura "
        "en la nube de Oracle (OCI), las ventajas de su servicio y un resumen técnico sobre "
        "el despliegue y administración de aplicaciones y agentes de IA modernos en su ecosistema. "
        "Su objetivo es servir de base de conocimiento para validar las capacidades del RAG Agent."
    )
    story.append(Paragraph(contenido_text, body_style))
    
    # Sección 4: Capítulo 3
    story.append(Paragraph("4. Resumen del Capítulo 3: Despliegue de Agentes en OCI", h1_style))
    cap3_text = (
        "El Capítulo 3 describe detalladamente el proceso para desplegar e implementar un agente "
        "inteligente de Streamlit en una instancia de cómputo en Oracle Cloud. "
        "El flujo de despliegue comprende los siguientes pasos fundamentales:<br/>"
        "<b>A) Creación de la instancia:</b> Se aprovisiona una máquina virtual (Compute Instance) "
        "usando una forma VM.Standard con sistema operativo Oracle Linux u Ubuntu.<br/>"
        "<b>B) Conexión e instalación:</b> El desarrollador se conecta vía SSH para instalar Python 3.11+ "
        "y Git. Luego clona el repositorio del proyecto desde GitHub.<br/>"
        "<b>C) Configuración del entorno:</b> Se instalan las dependencias indicadas en requirements.txt y "
        "se definen las variables de entorno en el archivo .env.<br/>"
        "<b>D) Apertura de puertos:</b> En la consola de OCI, se edita la Security List de la VCN para "
        "agregar una Ingress Rule (Regla de Entrada) para el puerto 8501 (Streamlit) desde cualquier IP (0.0.0.0/0).<br/>"
        "<b>E) Ejecución y Acceso:</b> Se levanta el servidor usando 'streamlit run app.py' y se accede al chatbot "
        "públicamente mediante la dirección IP pública de la instancia en la URL: http://IP_PUBLICA:8501."
    )
    story.append(Paragraph(cap3_text, body_style))
    
    # Construir PDF
    doc.build(story)
    logger.info(f"PDF generado correctamente en {output_path}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate_pdf()
