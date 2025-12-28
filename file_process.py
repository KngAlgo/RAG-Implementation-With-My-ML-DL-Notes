"""Extract and chunk text from PDFs."""
import PyPDF2
from config import CHUNK_SIZE, CHUNK_OVERLAP


class PDFProcessor:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path
        
    def extract_text(self):
        """Extract text from PDF, page by page."""
        text_by_page = []
        
        with open(self.pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            
            for page_num, page in enumerate(pdf_reader.pages, start=1):
                text = page.extract_text()
                if text.strip():  # Only add non-empty pages
                    text_by_page.append({
                        'page': page_num,
                        'text': text
                    })
        
        return text_by_page
    
    def chunk_text(self, text_by_page):
        """Split text into overlapping chunks."""
        chunks = []
        chunk_id = 0
        
        for page_data in text_by_page:
            page_num = page_data['page']
            text = page_data['text']
            
            # Simple character-based chunking
            start = 0
            while start < len(text):
                end = start + CHUNK_SIZE
                chunk_text = text[start:end]
                
                if chunk_text.strip():
                    chunks.append({
                        'chunk_id': chunk_id,
                        'text': chunk_text,
                        'page': page_num
                    })
                    chunk_id += 1
                
                start += CHUNK_SIZE - CHUNK_OVERLAP
        
        return chunks
    
    def process(self):
        """Full pipeline: extract and chunk."""
        text_by_page = self.extract_text()
        chunks = self.chunk_text(text_by_page)
        return chunks