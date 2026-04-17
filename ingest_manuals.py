import os
import glob
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

def ingest_manuals(manuals_dir="manuals", persist_directory="chroma_db"):
    print("Starting ingestion process...")
    pdf_files = glob.glob(os.path.join(manuals_dir, "*.pdf"))
    
    if not pdf_files:
        print(f"No PDFs found in {manuals_dir}. Please check the folder.")
        return

    docs = []
    print(f"Found {len(pdf_files)} PDF manuals. Loading...")
    
    for idx, pdf_path in enumerate(pdf_files):
        print(f"Loading [{idx+1}/{len(pdf_files)}]: {os.path.basename(pdf_path)}")
        loader = PyMuPDFLoader(pdf_path)
        try:
            documents = loader.load()
            
            # Optionally attach appliance name metadata based on filename
            appliance_name = os.path.basename(pdf_path).replace('.pdf', '')
            for doc in documents:
                doc.metadata['appliance_source'] = appliance_name
                
            docs.extend(documents)
        except Exception as e:
            print(f"Failed to load {pdf_path}: {e}")

    print(f"Total pages loaded: {len(docs)}")
    
    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        length_function=len
    )
    
    chunks = text_splitter.split_documents(docs)
    print(f"Total chunks generated: {len(chunks)}")
    
    from langchain_community.embeddings import HuggingFaceEmbeddings
    print("Initializing lightweight local embeddings (No internet / API required)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("Creating and persisting Chroma vector database (this might take a minute)...")
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    vector_db.persist()
    print(f"Ingestion complete. Database stored in '{persist_directory}'.")

if __name__ == "__main__":
    ingest_manuals()
