from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

# Set Hugging Face token and model repo ID
HF_TOKEN = os.environ.get("HF_TOKEN")
#model for vector embedding
HUGGINGFACE_REPO_ID = "sentence-transformers/all-MiniLM-L6-v2"

# Path to the directory containing the data
DATA_PATH = 'data/'

def load_data_files(data_path):
    """
    Load PDF documents from the specified directory.
    """
    loader = DirectoryLoader(
        data_path,
        glob='*.pdf',
        loader_cls=PyPDFLoader
    )
    documents = loader.load()
    return documents

def create_chunks(extracted_data):
    """
    Split extracted text into smaller chunks using RecursiveCharacterTextSplitter.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    text_chunks = text_splitter.split_documents(extracted_data)
    return text_chunks

def get_embedding_model():
    """
    Initialize the Hugging Face embedding model.
    """
    embedding_model = HuggingFaceEmbeddings(
        model_name=HUGGINGFACE_REPO_ID,  # Hugging Face model name
         # Hugging Face API token
    )
    return embedding_model

# Load documents from the data directory
documents = load_data_files(DATA_PATH)
print(f"Number of documents loaded: {len(documents)}")
# from huggingface_hub import login, whoami

# login(token=HF_TOKEN)
# print(whoami())
# Create text chunks from the loaded documents
chunks = create_chunks(documents)
print(f"Number of text chunks created: {len(chunks)}")

# Initialize the embedding model
embedding_model = get_embedding_model()

# Path to save the FAISS vector store
DB_FAISS_PATH = "vectorstore/db_faiss"

# Create FAISS vector store from chunks using the embedding model
db = FAISS.from_documents(chunks, embedding_model)

# Save the FAISS vector store locally
db.save_local(DB_FAISS_PATH)
print(f"FAISS vector store saved to: {DB_FAISS_PATH}")


