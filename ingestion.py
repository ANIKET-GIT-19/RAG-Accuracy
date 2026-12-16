from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.vectorstores import FAISS



embeddings=OllamaEmbeddings(model="mxbai-embed-large:latest")
loader=PyPDFLoader("file_path.pdf")
documents=loader.load()
text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=300)
chunks=text_splitter.split_documents(documents)
vector_store=FAISS.from_documents(chunks,embeddings)
vector=vector_store.save_local("faiss_index")
