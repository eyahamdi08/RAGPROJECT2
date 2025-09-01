import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.docstore.document import Document
from tenacity import retry, stop_after_attempt, wait_exponential


def load_csv_as_documents(file_path):
    """
    Load a CSV file with columns: 'question', 'answer'
    Each row becomes a Document with:
    - page_content = "Q: <question>\nA: <answer>"
    - metadata = { "question": <question>, "answer": <answer> }
    """
    df = pd.read_csv(file_path)

    if not {"question", "answer"}.issubset(df.columns):
        raise ValueError("❌ CSV must contain 'question' and 'answer' columns")

    docs = []
    for _, row in df.iterrows():
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        combined = f"Q: {q}\nA: {a}"
        docs.append(Document(page_content=combined, metadata={"question": q, "answer": a}))

    print(f"✅ Loaded {len(docs)} Q&A documents from {file_path}")
    return docs


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=2, max=30))
def create_embeddings():
    """
    Initialize Google Generative AI embeddings with retry & backoff.
    """
    return GoogleGenerativeAIEmbeddings(model="models/embedding-001")


def create_vectorstore(documents):
    """
    Store Q&A documents in a FAISS vectorstore using semantic embeddings.
    """
    try:
        embeddings = create_embeddings()
        vectorstore = FAISS.from_documents(documents, embeddings)
    except Exception as e:
        print("🔥 Embedding creation failed:", e)
        raise e

    print(f"✅ Created vectorstore with {len(documents)} Q&A pairs")
    return vectorstore
