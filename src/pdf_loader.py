from pypdf import PdfReader


def load_pdf(pdf_path, start_page=6, end_page=113):
    reader = PdfReader(pdf_path)

    pages = []

    for page_number, page in enumerate(
        reader.pages[start_page - 1:end_page],
        start=start_page
    ):
        text = page.extract_text()

        if text:
            pages.append({
                "page": page_number,
                "text": text,
            })

    return pages