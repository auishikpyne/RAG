# 🧠 Chat with PDF: Source-Aware RAG

**Upload a PDF, ask a question in plain English, and get an answer along with the exact passages it came from.** The language model runs on your own machine, with no paid API.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white) ![FAISS](https://img.shields.io/badge/FAISS-0467DF?style=flat-square&logo=meta&logoColor=white) ![Mistral](https://img.shields.io/badge/Mistral_7B-FA520F?style=flat-square&logo=mistralai&logoColor=white) ![Gradio](https://img.shields.io/badge/Gradio-F97316?style=flat-square&logo=gradio&logoColor=white)

[How it works](#-how-it-works) · [Design choices](#-design-choices) · [Run it](#-run-it-locally) · [Next steps](#-limitations-and-next-steps)

![Chat with PDF interface](assets/chat_pdf.png)

## 💡 Why this project

Language models can sound confident when they are wrong. **Retrieval-augmented generation (RAG)** reduces that risk: the app first finds relevant passages in your document, then asks the model to answer using only those passages. Showing the sources lets the reader check the answer.

## 🔧 How it works

```mermaid
flowchart LR
    subgraph Prepare["1. Prepare the PDF"]
        A[PDF] --> B[Extract text<br/>PyPDF2]
        B --> C[Split into<br/>overlapping chunks]
        C --> D[Embed<br/>MiniLM-L6-v2]
        D --> E[(FAISS index)]
    end
    subgraph Answer["2. Answer a question"]
        Q[Question] --> R[Find the 3<br/>closest chunks]
        E --> R
        R --> P[Build prompt]
        P --> M[Mistral 7B]
        M --> O[Answer + sources]
    end
```

## 🎯 Design choices

| Choice | Why |
|---|---|
| **Sentence-based chunks with overlap** | Keeps sentences whole and carries context from one chunk to the next |
| **MiniLM embeddings** | Small and fast enough for a CPU |
| **FAISS** | Quick similarity search with no database server |
| **Quantized Mistral 7B (GGUF)** | Runs a 7B model without a GPU |
| **Chunk IDs shown with answers** | Makes each answer easy to verify |

## 🚀 Run it locally

You need Python 3.11 and about 5 GB of free disk space. The model downloads on first run.

```bash
git clone https://github.com/auishikpyne/RAG.git
cd "RAG/RAG_PDF_QA using_Mistral _Langchain_Faiss"
pip install gradio==5.29.0 PyPDF2==3.0.1 langchain==0.3.24 langchain-community==0.3.23 faiss-cpu==1.11.0 nltk==3.9.1 ctransformers==0.2.27 sentence-transformers==3.4.1
python chat_pdf_rag.py
```

Open the local link Gradio prints, then **upload a PDF → Process PDF → ask a question**.

<details>
<summary>Why not use requirements.txt?</summary>

That file is a full export of a Google Colab environment, so it includes many packages this app does not need. The command above installs only what the script imports, at the same versions.
</details>

## 🔭 Limitations and next steps

- Scanned PDFs need OCR, which is not included.
- It handles one PDF at a time and keeps the index in memory.
- Next: measure retrieval and answer quality on a test set, add re-ranking, and support several documents.

## 👤 Author

**Auishik Pyne** · AI/ML Engineer

[Portfolio](https://auishikpyne.github.io) · [LinkedIn](https://www.linkedin.com/in/auishikpyne/) · [More projects](https://github.com/auishikpyne?tab=repositories)
