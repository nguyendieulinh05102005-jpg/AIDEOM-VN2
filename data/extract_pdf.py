from pypdf import PdfReader
reader = PdfReader(r"e:\jobs\hngoc\data\ĐỀ BÀI CUỐI KÌ MÔN CÁC MÔ HÌNH RA QUYẾT ĐỊNH.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"
with open(r"e:\jobs\hngoc\data\pdf_content.txt", "w", encoding="utf-8") as f:
    f.write(text)
