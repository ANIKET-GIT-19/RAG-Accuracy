from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from langchain_classic.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

def retrieve_answer(query):
    embeddings=OllamaEmbeddings(model="mxbai-embed-large:latest")
    vector_store=FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    retrieved_docs=vector_store.similarity_search(
        query,k=2
    )
    context="\n\n".join(
        doc.page_content for doc in retrieved_docs
    )
    llm=ChatGroq(model="qwen/qwen3.8-27b")
    prompt=ChatPromptTemplate.from_template("""
            Answer the question using only the provided context.
            If the answer is not available in the context,
            say that you don't know.
            Context:
            {context}
            Question:
            {question}                          
    """)
    chain=prompt|llm
    response = chain.invoke({
        "context": context,
        "question": query
    })
    return {
        "answer": response.content,
        "retrieved_contexts": [
            doc.page_content for doc in retrieved_docs
        ]
    }