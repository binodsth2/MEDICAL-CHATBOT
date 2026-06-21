from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

# Step 1: Load raw pdf file
DATA_PATH = "data/"
def load_pdf_files(data):
    loader = DirectoryLoader(data, 
                            glob="**/*.pdf",
                            loader_cls=PyPDFLoader)
    
    documents = loader.load()
    return documents

documents = load_pdf_files(DATA_PATH)
print(f"Loaded {len(documents)} documents.")


# Step 2: Create Chunks
def create_chunks(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, 
                                                    chunk_overlap=50)
    chunks = text_splitter.split_documents(extracted_data)
    return chunks

text_chunks=create_chunks(documents)
print(f"Chunked {len(text_chunks)} chunks.")


# Step 3: Create Vector Embeddings
def get_embeddings_model():
    embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    return embeddings_model

embeddings_model = get_embeddings_model()


# Step 4: Store in Vector Database (FAISS)
DB_FAISS_PATH = "vector_db/faiss_db"
db = FAISS.from_documents(text_chunks, embeddings_model)
db.save_local(DB_FAISS_PATH)
print(f"Vector database created and saved at {DB_FAISS_PATH}.")