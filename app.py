import streamlit as st
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import DirectoryLoader, UnstructuredPDFLoader
import os
from dotenv import load_dotenv
import time
from pdfminer.utils import open_fi

# Load environment variables
load_dotenv()

# Get Groq API key
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    st.error("❌ Missing GROQ_API_KEY in your .env file.")
    st.stop()

# Initialize the LLM with Groq API key
llm = ChatGroq(
    model="llama-3.1-8b-instant"
)

# Define prompt template
prompt = ChatPromptTemplate.from_template("""
Answer the questions based on the provided context only.
<context>
{context}
</context>
Question: {input}
""")

# --- Function to create embeddings safely ---
def create_vector_embeddings():
    try:
        if "vectors" not in st.session_state:
            with st.spinner("🔄 Loading PDFs and creating vector embeddings..."):
                # Load PDFs (with OCR for scanned ones)
                st.session_state.loader = DirectoryLoader(
                    "research-papers",
                    glob="**/*.pdf",
                    loader_cls=UnstructuredPDFLoader
                )
                st.session_state.docs = st.session_state.loader.load()

                if not st.session_state.docs:
                    st.error("❌ No valid PDF documents found in 'research-papers' folder.")
                    return

                # Split into chunks
                st.session_state.text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000, chunk_overlap=200
                )
                st.session_state.final_documents = st.session_state.text_splitter.split_documents(
                    st.session_state.docs[:50]
                )

                if not st.session_state.final_documents:
                    st.error("❌ Could not extract text from PDFs (possibly scanned or empty).")
                    return

                # Create embeddings + FAISS vector store
                st.session_state.embeddings = HuggingFaceEmbeddings()
                st.session_state.vectors = FAISS.from_documents(
                    st.session_state.final_documents,
                    st.session_state.embeddings
                )

            st.success("✅ Vector database created successfully!")
            st.write(f"📄 Loaded {len(st.session_state.docs)} documents.")
            st.write(f"🧩 Created {len(st.session_state.final_documents)} text chunks.")

    except Exception as e:
        st.error(f"⚠️ Error while creating vector embeddings: {str(e)}")

# --- Streamlit UI setup ---
st.title("📚 Research Paper Q&A Assistant")
st.markdown("Ask questions about your PDF research papers using **Groq + LangChain + FAISS**.")

user_prompt = st.text_input("💬 Enter your question:")

if st.button("🔍 Create Document Embeddings"):
    create_vector_embeddings()

# --- Handle user queries ---
if user_prompt:
    if "vectors" not in st.session_state:
        st.warning("⚠️ Please create embeddings first by clicking 'Create Document Embeddings'.")
    else:
        document_chain = create_stuff_documents_chain(llm, prompt)
        retriever = st.session_state.vectors.as_retriever()
        retrieval_chain = create_retrieval_chain(retriever, document_chain)

        start = time.process_time()
        response = retrieval_chain.invoke({"input": user_prompt})
        elapsed = time.process_time() - start

        st.subheader("🧠 Answer:")
        st.write(response.get("answer") or response.get("output_text", "No answer found."))
        st.caption(f"⏱️ Response time: {elapsed:.2f} seconds")

        # Show source documents
        with st.expander("📄 Document Similarity Search"):
            for doc in response.get("context", []):
                st.write(doc.page_content)
                st.write("---")
