import os
import asyncio
import streamlit as st
from langchain_community.cache import InMemoryCache
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from utils import load_csv_as_documents, create_vectorstore
import langchain

# -------------------------
# Enable in-memory caching
# -------------------------
langchain.llm_cache = InMemoryCache()

# -------------------------
# Ensure asyncio event loop exists
# -------------------------
try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

# -------------------------
# Page Config & Title
# -------------------------
st.set_page_config(page_title="OncoGuide: Cancer Data Chatbot", layout="wide")

st.markdown(
    """
    <h1 style="text-align:center;">💬 OncoGuide: Cancer Data Chatbot</h1>
    <p style="text-align:center; color:gray; font-size:18px;">
    Ask me anything based on the cancer research dataset.
    </p>
    """,
    unsafe_allow_html=True
)

# Sidebar for API Key
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("🔑 Gemini API Key", type="password")
    #debug_mode = st.checkbox("Enable debug mode", value=False)
    st.markdown("---")
    st.caption("💡 OncoGuide answers questions based on a cancer dataset.")

# -------------------------
# Main chatbot logic
# -------------------------
if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

    with st.spinner("Loading data and building retriever..."):
        docs = load_csv_as_documents("cancer_QA_dataset.csv")
        vectorstore = create_vectorstore(docs)
        retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}  # fetch top 5 close matches
)

    custom_prompt = PromptTemplate.from_template(
        "You are a helpful assistant for cancer research questions. "
        "Answer the question using the information in the provided documents. "
        "If the documents don’t fully answer the question, say so, but try to provide the best possible summary.\n\n"
        "Question: {question}\n\n"
        "Documents:\n{context}\n\n"
        "Answer:"
    )

    llm = ChatGoogleGenerativeAI(model="models/gemini-1.5-flash", temperature=0.2)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        chain_type="stuff",
        chain_type_kwargs={"prompt": custom_prompt}
    )

    # -------------------------
    # Input at the bottom (styled)
    # -------------------------
    query = st.text_input("💬 Ask your question:", key="input", placeholder="Type your question here...")

    if query:
        with st.spinner("Thinking..."):
            result = qa_chain.invoke({"query": query})
            answer = result["result"]

        # Green answer box
        st.markdown(
            f"""
            <div style='background-color:#d8f5d0; padding:15px; border-radius:10px;'>
                <b>{answer}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Sources collapsible
        if "don’t know" not in answer.lower() and result.get("source_documents"):
            with st.expander("📚 Sources"):
                for doc in result["source_documents"]:
                    st.text(doc.page_content)

        # Debug mode
        #if debug_mode:
            #st.subheader("Retrieved documents (debug):")
            #if result.get("source_documents"):
                #for i, doc in enumerate(result["source_documents"]):
                    #st.text(f"{i+1}. {doc.page_content}")
            #else:
         #       st.warning("⚠️ No documents retrieved.")
