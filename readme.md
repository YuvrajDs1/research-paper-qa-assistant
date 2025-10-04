# 📄 Research Paper Q&A Assistant

An intelligent document question-answering app powered by **LangChain**, **Groq**, and **FAISS**, built with **Streamlit**.

This project allows you to upload or load research papers (PDFs), automatically create semantic vector embeddings, and ask natural language questions about their content — all processed locally with high efficiency.

---

## 🚀 Features

- 🧠 **LLM Integration:** Uses Groq's **Llama 3.1 8B Instant** for fast, high-quality answers.
- 📚 **Document Understanding:** Reads and splits PDF research papers into manageable text chunks.
- 🔍 **Semantic Search:** Finds the most relevant parts of your papers using **FAISS vector retrieval**.
- 🗣️ **Natural Q&A Interface:** Ask direct questions and get precise, context-based answers.
- 🧾 **OCR Support:** Handles scanned or image-based PDFs automatically (via `UnstructuredPDFLoader`).
- ⚡ **Streamlit Interface:** Simple, responsive web UI for interactive querying.

---

## 🧩 Tech Stack

| Component                      | Description                                         |
| ------------------------------ | --------------------------------------------------- |
| **Python**                     | Core programming language                           |
| **Streamlit**                  | Web-based user interface                            |
| **LangChain**                  | Orchestrates document retrieval and LLM reasoning   |
| **Groq**                       | LLM API provider (Llama 3.1 8B Instant)             |
| **HuggingFaceEmbeddings**      | Generates embeddings for document similarity search |
| **FAISS**                      | Vector similarity search engine                     |
| **Unstructured / PyPDFLoader** | Loads and parses PDF documents                      |

---

## 📦 Installation

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/research-paper-qa.git
cd research-paper-qa
```
