from pypdf import PdfReader


def extract_resume_text(file):
    """Extract text content from a PDF resume file.
    
    Args:
        file: A file path string or file-like object (e.g., from Flask upload).
    
    Returns:
        str: Extracted text from the PDF, truncated to 3000 chars for token safety.
    """
    try:
        reader = PdfReader(file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        
        # Clean up whitespace
        text = " ".join(text.split())
        
        # Limit for token safety (approx 3000 chars ≈ 750 tokens)
        return text[:3000]
    except Exception as e:
        raise ValueError(f"Failed to parse resume PDF: {str(e)}")
