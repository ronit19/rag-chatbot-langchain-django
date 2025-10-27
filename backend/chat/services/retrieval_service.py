from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import config
import os
class RetrievalService:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
        index_path = config.FAISS_INDEX_PATH
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index directory not found at {index_path}. Run ingestion script first.")
        self.vectorstore = FAISS.load_local(
            folder_path=index_path,
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True
        )
    def get_relevant_documents(self, query: str, top_k: int = 4):
        docs = self.vectorstore.similarity_search(query, k=top_k)
        return docs
