import pymupdf  # PyMuPDF
import os
import glob

def extract_text_from_paper(pdf_path):
    """
    Extracts the text of a PDF with PyMuPDF.

    PyMuPDF reads text block by block, so two-column papers (CVPR/IEEE style)
    come out in reading order instead of interleaving lines from both columns.
    """
    print(f"Extracting text from: {pdf_path}")
    try:
        with pymupdf.open(pdf_path) as doc:
            pages = [page.get_text("text") for page in doc]
        # Join with a newline so the last word of a page is not glued to the first word of the next.
        return "\n".join(p for p in pages if p)
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return ""

def main():
    from config import DATA_DIR

    # Find all PDF files
    pdf_files = glob.glob(os.path.join(DATA_DIR, '*.pdf'))

    if not pdf_files:
        print(f"No PDF files found in {DATA_DIR}")
        return

    print(f"Found {len(pdf_files)} PDF files.")

    for pdf_file in pdf_files:
        text = extract_text_from_paper(pdf_file)
        if text:
            print(f"\n--- Preview of {os.path.basename(pdf_file)} ---")
            print(text[:1000])  # Preview the first 1000 characters
            print("\n" + "="*50 + "\n")
        else:
            print(f"No text extracted from {os.path.basename(pdf_file)}")

if __name__ == "__main__":
    main()
