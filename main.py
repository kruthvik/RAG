from embedText import ReadFiles
from ollama import chat
from dotenv import load_dotenv

import os

load_dotenv()


llm_model = os.getenv("LLM_MODEL")

readFiles = ReadFiles()

def getContext(query, k=5):
    context = "\n".join(readFiles.search(query, k))
    print("Top results: ", context)
    return context

def rewriteQuery(query, k=5):
    context = getContext(query, k)
    prompt = f"Rewrite the following query using context from the documents:\n\nContext:\n{context}\n\nQuery: {query}\nRewritten Query:"
    resp = chat(model=llm_model, stream=False, messages=[{"role": "user", "content": prompt}])

    return resp['message']['content'], context

def generateAnswer(query):
    query, context = rewriteQuery(query)
    
    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    resp = chat(model=llm_model, stream=False, messages=[{"role": "user", "content": "Answer the following questions using the context from the documents below. Don't write in bullet points. Write in forms of short-concise sentences or phrases."}, {"role": "user", "content": prompt}])
    
    return resp['message']['content']
    

if __name__ == "__main__":
    while True:
        inp = input("Enter your query: ")
        if inp.lower() == "exit" or inp.lower() == "q":
            break
        print("\n\nAnswer: ", generateAnswer(inp))
