"""Step 1: extract the text of the PDF into full_book_raw.txt."""
import fitz  # PyMuPDF

PDF = "Health-Case-Studies-1654543959.pdf"
OUT = "full_book_raw.txt"

if __name__ == "__main__":
    with fitz.open(PDF) as doc:
        text = "".join(page.get_text() + "\n--- End of Page ---\n" for page in doc)
        print(f"{len(doc)} pages extracted to {OUT}")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
