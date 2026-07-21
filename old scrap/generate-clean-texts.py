import fitz  # PyMuPDF
import os
import re

# Diretórios
input_dir = "korean-buddism-data"           # Coloque aqui seus PDFs (01.pdf até 14.pdf)
output_dir = "pdfs_limpos"   # Onde os arquivos limpos serão salvos

os.makedirs(output_dir, exist_ok=True)

# Função para limpar texto
def clean_text(text: str) -> str:
    # Remove múltiplas quebras de linha
    text = re.sub(r"\n{2,}", "\n\n", text)

    # Remove cabeçalhos visuais com letras espaçadas
    text = re.sub(r"([A-Z]\s*){4,}", "", text)

    # Remove linhas técnicas/editoriais
    editorial_keywords = [
        "Published by", "Printed by", "Compiled by", "Translated by", "Distributed by",
        "Ministry of Culture", "ISBN", "Jogye Order", "Korean Buddhism", "Copyright",
        "University Press", "This project has been supported", "Committee", "F.", "T.", "www."
    ]
    lines = text.splitlines()
    filtered_lines = [
        line for line in lines
        if len(line.strip()) > 30 and not any(keyword in line for keyword in editorial_keywords)
    ]

    # Rejunta em texto final
    return "\n".join(filtered_lines).strip()


# Loop pelos arquivos
for i in range(1, 15):
    pdf_name = f"{i:02d}.pdf"
    input_path = os.path.join(input_dir, pdf_name)
    
    if not os.path.exists(input_path):
        print(f"Arquivo não encontrado: {input_path}")
        continue

    print(f"Processando: {pdf_name}")
    doc = fitz.open(input_path)
    raw_text = ""
    for page in doc:
        raw_text += page.get_text()

    cleaned = clean_text(raw_text)
    
    # Salvar como .txt
    output_path = os.path.join(output_dir, f"{i:02d}.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(cleaned)

    print(f"Salvo em: {output_path} ({len(cleaned.splitlines())} linhas)\n")

