from extractText import extractFile
from ollama import embed

import numpy as np
import os

import faiss
import dotenv
import io


dotenv.load_dotenv()

class ReadFiles:
    def __init__(self):
        self.folder = os.getenv("FOLDER")
        self.embed_model = os.getenv("EMBED_MODEL")
        self.llm_model = os.getenv("LLM_MODEL")
        self.chunk_size = int(os.getenv("CHUNK_SIZE"))

        self.files = os.listdir(self.folder)
        self.embeddings = []
        self.documents = []
        
        self.loadFiles()

    def embedText(self, text):
        res = embed(model=self.embed_model, input=text)
        emb = np.array(res["embeddings"], dtype=np.float32)

        return emb
    
    def storeEmbed(self):
        emb_matrix = np.vstack(self.embeddings)

        dim = emb_matrix.shape[1]
        self.index = faiss.IndexFlatL2(dim)

        self.index.add(emb_matrix)
        
    
    def loadFiles(self):
        for file in self.files:
            text = extractFile(os.path.join(self.folder, file))
            chunks = self.chunkText(text)

            for chunk in chunks:
                self.documents.append(chunk)
                self.embeddings.append(self.embedText(chunk))

        self.storeEmbed()
        
    def chunkText(self, text):
        chunks = []
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            while end < len(text) and text[end] not in [".", "!", "?"]:
                end += 1

            if end < len(text):
                end += 1

            chunks.append(text[start:end])
            start = end

        return chunks
            
    def search(self, query, k=5):
        query_emb = self.embedText(query) 
        D, I = self.index.search(query_emb, k=k)
        res = [self.documents[i] for i in I[0]]
        return res

if __name__ == "__main__":
    res = ReadFiles().search("What is the capital of France?")


