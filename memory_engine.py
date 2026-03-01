from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

class MemoryEngine:

    def __init__(self):
        self.index = faiss.IndexFlatL2(384)
        self.memory = []

    def store(self, text):
        embedding = model.encode([text])
        self.index.add(np.array(embedding))
        self.memory.append(text)

    def retrieve(self, query):
        if len(self.memory) == 0:
            return []

        embedding = model.encode([query])
        D, I = self.index.search(np.array(embedding), k=3)
        return [self.memory[i] for i in I[0]]