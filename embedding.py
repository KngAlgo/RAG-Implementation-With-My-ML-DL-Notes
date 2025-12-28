import numpy as np
import faiss
import json
from sentence_transformers import SentenceTransformer

class Embedding:
    def __init__(self):
        self.transformer = SentenceTransformer("all-MiniLM-L6-v2", device='cpu')
        # create embedding model, force CPU usage

    def encode_chunks(self, chunks):
        text_chunks = [chunk['text'] for chunk in chunks]
        # take the ['text'] column in each chunk
        new_chunks = self.transformer.encode(text_chunks)
        # encode the ['text'] column
        return new_chunks
    
    def encode_query(self, question):
        new_question = self.transformer.encode(question)
        # encode the question
        return new_question

class VectorDB:
    def __init__(self, dim=384):
        self.index = faiss.IndexFlatL2(dim) # create FAISS index
        self.dim = dim # dimensions of model (384 in our case)
        self.metadata = [] # store chunk metadata
    
    def add_vectors(self, array, chunks):
        self.index.add(array) # add embed vector to index
        self.metadata.extend(chunks) # add chunk metadata

    def search(self, embedd_vector, top_k):
        if len(embedd_vector.shape) == 1:
            embedd_vector = embedd_vector.reshape(1, -1)
        # ensure embedd vector is 2D

        distances, indices = self.index.search(embedd_vector, top_k)
        # find distances and indices of index
        # uses euclidean distance to measure similarity
        # returns top_k closest matches

        # searches for most similar chunks to question

        results = [] # store results
        for i, idx in enumerate(indices[0]):
            results.append({
                'text': self.metadata[idx]['text'],
                'page': self.metadata[idx]['page'],
                'distance': float(distances[0][i])
            })
            # create metadata in results for correct formatting

        return results
    
    def save(self, index_path, metadata_path):
        faiss.write_index(self.index, index_path)
        # save faiss index

        with open(metadata_path, 'w') as file:
            json.dump(self.metadata, file)
        # save metadata as json

    def load(self, index_path, metadata_path):
        self.index = faiss.read_index(index_path)
        # load index

        with open(metadata_path, 'r') as file:
            self.metadata = json.load(file)
        # read metadata json file