import re

from .sections import SECTION_RANGES


def split_into_paragraphs(text):
    return [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]


def get_section(page_number):
    for section, (start, end) in SECTION_RANGES.items():
        if start <= page_number <= end:
            return section

    return "Other"


def create_chunks(pages, chunk_size=1000, overlap=200):
    chunks = []
    current_text = ""
    current_start_page = None
    current_end_page = None
    current_section = None

    for page in pages:
        page_number = page["page"]
        page_text = page["text"]
        section = get_section(page_number)

        paragraphs = split_into_paragraphs(page_text)

        for paragraph in paragraphs:
            if not current_text:
                current_start_page = page_number
                current_section = section

            candidate = (
                current_text + "\n\n" + paragraph
                if current_text
                else paragraph
            )

            if len(candidate) <= chunk_size:
                current_text = candidate
                current_end_page = page_number

            else:
                chunks.append({
                    "text": current_text,
                    "page_start": current_start_page,
                    "page_end": current_end_page,
                    "section": current_section,
                })

                overlap_text = current_text[-overlap:]

                current_text = overlap_text + "\n\n" + paragraph
                current_start_page = page_number
                current_end_page = page_number
                current_section = section

    if current_text.strip():
        chunks.append({
            "text": current_text,
            "page_start": current_start_page,
            "page_end": current_end_page,
            "section": current_section,
        })

    return chunks