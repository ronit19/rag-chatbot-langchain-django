import glob
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter as CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from backend import config
import pypdf
from pathlib import Path

def load_txt_files(folder):
    docs = []
    for filepath in glob.glob(str(folder) + "/**/*.*", recursive=True):
        if filepath.lower().endswith((".txt", ".md")):
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
            docs.append(Document(page_content=text, metadata={"source": filepath}))
        elif filepath.lower().endswith(".pdf"):
            try:
                reader = pypdf.PdfReader(filepath)
                full = []
                for page in reader.pages:
                    full.append(page.extract_text() or "")
                text = "\n".join(full)
                docs.append(Document(page_content=text, metadata={"source": filepath}))
            except Exception as e:
                print(f"PDF read error {filepath}: {e}")
    return docs


def main(docs_folder: str, index_output: str):
    docs = load_txt_files(docs_folder)
    if not docs:
        print("No documents found.")
        return

    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    split_docs = []
    for d in docs:
        chunks = splitter.split_text(d.page_content)
        for i, c in enumerate(chunks):
            split_docs.append(
                Document(page_content=c, metadata={"source": d.metadata.get("source"), "chunk": i})
            )

    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)
    faiss_store = FAISS.from_documents(split_docs, embeddings)
    Path(index_output).mkdir(parents=True, exist_ok=True)
    faiss_store.save_local(index_output)
    print(f"✅ Saved FAISS index to {index_output}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs_folder", required=True)
    parser.add_argument("--output", required=False, default=config.FAISS_INDEX_PATH)
    args = parser.parse_args()
    main(args.docs_folder, args.output)
