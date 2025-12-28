import os

from file_process import PDFProcessor
from embedding import Embedding, VectorDB

from config import INDEX_DIR

class RAGModel:
    def __init__(self):
        self.processor = None # fille in None, incase already have index
        self.embedding = Embedding() # create embedding instance
        self.vector_db = VectorDB() # create vector_db instance

    def ingest_pdf(self, pdf_path, index_path, metadata_path):
        self.processor = PDFProcessor(pdf_path) # instance of processor
        chunks = self.processor.process() # process chunks from pdf
        embedded_chunks = self.embedding.encode_chunks(chunks) # embedd these chunks
        self.vector_db.add_vectors(embedded_chunks, chunks) # add embeddings + chunks to vector db
        self.vector_db.save(index_path, metadata_path) # save the index

        return len(chunks) # return the num of chunks
    
    def query(self, question, top_k=5):
        question_vector = self.embedding.encode_query(question) # embedd question
        results = self.vector_db.search(question_vector, top_k) # search for top results
        return results

    def load_index(self):
        index_path = os.path.join(INDEX_DIR, "faiss.index") # create index path from config 
        metadata_path = os.path.join(INDEX_DIR, "metadata.json") # create metadata path from config and json
        self.vector_db.load(index_path, metadata_path) # load index

    def get_context(self, question, top_k):
        top_chunks = self.query(question, top_k)

        context = []
        for result in top_chunks:
            context.append(f"[Page {result['page']}]\n{result['text']}\n")
        
        return "\n--\n".join(context)