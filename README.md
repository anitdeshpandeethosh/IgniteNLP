# Enterprise RAG Auditor

An advanced AI-powered regulatory auditing tool designed for medical device companies. This high-fidelity Retrieval-Augmented Generation (RAG) prototype automates the review of Clinical Study Protocols against complex EU MDR Regulatory Guidelines.

## Overview

The Enterprise RAG Auditor solves the critical challenge of manual compliance checks by utilizing state-of-the-art Vector databases and Google's Gemini Large Language Models. It operates in a two-step process:

1. **Build Knowledge Base**: Regulatory experts upload guideline documents (e.g., EU MDR text). The system processes the document into chunks, embeds them using the fast and cost-effective `models/gemini-embedding-2` model, and ingests them into a high-performance local **Qdrant** Vector DB.
2. **Audit Protocol**: Medical writers upload their drafted clinical study protocol. The system's Chief Auditor agent extracts the protocol text, retrieves the most relevant regulatory clauses from Qdrant via semantic search, and instructs the Gemini LLM to identify compliance violations.

The result is a beautifully designed, intuitive dashboard that highlights protocol violations, provides the AI's rigorous reasoning, and displays actionable **Suggested Corrections**.

## Features

- **Local Qdrant Vector DB**: Built-in, persistent vector database (`qdrant_db`) for fast similarity searches without relying on external cloud vector stores.
- **Gemini Embedding**: Utilizes `models/gemini-embedding-2` to embed large documents rapidly, avoiding the need for heavy local dependencies like PyTorch.
- **Two-Step Architecture**: Separation of knowledge ingestion and protocol auditing ensures a scalable and structured workflow.
- **Strict JSON Guardrails**: Uses `response_mime_type="application/json"` to ensure the Gemini model strictly adheres to the requested schema, preventing LLM hallucinations in the UI.
- **Beautiful Glassmorphism UI**: Built with HTML, Tailwind CSS, and vanilla JavaScript for a seamless and responsive user experience.

## Tech Stack

- **Frontend**: HTML5, Vanilla JavaScript, Tailwind CSS (CDN)
- **Backend**: Python 3.11, FastAPI, Uvicorn
- **AI & ML**: Google Generative AI (`gemini-2.5-flash`), `gemini-embedding-2`
- **Database**: Qdrant (Local Python Client)
- **Data Processing**: PyMuPDF (`fitz`) for PDF text extraction

## Setup Instructions

### Prerequisites
- Python 3.11+
- A Google Gemini API Key

### 1. Backend Setup

Navigate to the backend directory:
```bash
cd backend
```

Install the required dependencies:
```bash
pip install -r requirements.txt
```

Set your Gemini API Key in the `.env` file:
```bash
GEMINI_API_KEY=your_api_key_here
```

Start the FastAPI server:
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend Setup

The frontend does not require any build tools. Simply open `frontend/index.html` in your web browser (or serve it using a simple HTTP server like Live Server).

## Usage Guide

1. Open the UI in your browser.
2. **Step 1**: Click "Select Guidelines PDF", choose your regulatory guideline document (e.g., EU MDR excerpts), and click **Ingest into Qdrant**. Wait for the success message.
3. **Step 2**: Click "Select Protocol PDF", choose your drafted clinical protocol, and click **Run RAG Audit**.
4. Review the compliance score, severity-coded violation cards, agent analysis, and suggested corrections directly on the dashboard.

## Acknowledgements

Built for the AI Hackathon, addressing Problem Statement 3: "The Auditor".
