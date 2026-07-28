import os
import pytest
from langchain_core.documents import Document
from src.loader import split_documents, load_document

def test_split_documents():
    """Prueba la división de documentos en fragmentos."""
    docs = [
        Document(page_content="Esta es una línea larga. Esta es otra línea para dividir.", metadata={"source": "test.txt"})
    ]
    # Usar un tamaño de chunk muy pequeño para forzar la división
    chunks = split_documents(docs, chunk_size=20, chunk_overlap=5)
    
    assert len(chunks) > 1
    assert all(isinstance(c, Document) for c in chunks)
    assert chunks[0].metadata["source"] == "test.txt"

def test_load_document_unsupported_format():
    """Prueba que el cargador lance un error para extensiones no soportadas."""
    # Crear un archivo de prueba temporal con formato no soportado
    test_file = "test_temp_file.xyz"
    with open(test_file, "w") as f:
        f.write("test content")
        
    try:
        with pytest.raises(ValueError):
            load_document(test_file)
    finally:
        if os.path.exists(test_file):
            os.remove(test_file)

def test_load_document_file_not_found():
    """Prueba que el cargador lance FileNotFoundError si el archivo no existe."""
    with pytest.raises(FileNotFoundError):
        load_document("data/archivo_no_existente.pdf")
