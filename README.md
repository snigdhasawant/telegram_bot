# 🤖 RAG-Based Telegram PDF Question Answer Bot

An intelligent **RAG (Retrieval Augmented Generation) Telegram chatbot** that answers user questions using **PDF documents**.

This bot uses **Vector Search + Embeddings + Gemini LLM** to provide accurate answers with **source references**.

---

# 🚀 Features

✨ Ask questions from PDF documents
✨ Fast semantic search using ChromaDB
✨ Accurate answers using Gemini AI
✨ Source references with PDF links
✨ Lightweight & Beginner Friendly
✨ Telegram Based Chat Interface

---

# 🧠 Models Used

### 🔹 Embedding Model

* `sentence-transformers/all-MiniLM-L6-v2`
* Used for generating embeddings
* 384 dimension vectors

### 🔹 LLM Model

* `gemini-2.0-flash`
* Used for generating final answers

---

# 🏗️ Architecture

User → Telegram → Bot → Vector Search → Gemini → Answer

```
User Question
     ↓
Telegram Bot
     ↓
ChromaDB Vector Search
     ↓
Relevant PDF Chunks
     ↓
Gemini LLM
     ↓
Final Answer with Sources
```

---

# 📁 Project Structure

```
rag-telegram-bot/
│
├── bot.py              # Telegram Bot
├── ingest.py           # PDF Ingestion Script
├── requirements.txt    # Dependencies
├── README.md           # Documentation
├── .env.example        # Environment variables
│
├── pdfs/               # PDF Files
└── chroma_db/          # Vector Database (Auto Generated)
```

---

# ⚙️ Installation

### Step 1: Clone Repository

```bash
git clone https://github.com/your-username/rag-telegram-bot.git
cd rag-telegram-bot
```

---

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Step 3: Create .env File

Create `.env` file:

```
TELEGRAM_BOT_TOKEN=your_telegram_bot_token
GOOGLE_API_KEY=your_google_api_key
```

---

# ▶️ How To Run

### Step 1: Add PDFs

Put your PDF files inside:

```
pdfs/
```

---

### Step 2: Ingest PDFs

```bash
python ingest.py pdfs
```

This will:

* Extract text
* Create chunks
* Generate embeddings
* Store in ChromaDB

---

### Step 3: Start Bot

```bash
python bot.py
```

---

# 🔧 Tech Stack

* Python
* ChromaDB
* Sentence Transformers
* Google Gemini
* Telegram Bot API
* RAG Architecture

---

# ⭐ Key Features Explained

### 🔍 Vector Search

Uses ChromaDB to find relevant document chunks

### 🧠 Embeddings

Uses MiniLM model for semantic similarity

### 🤖 LLM

Gemini generates final answer

### 📚 References

Bot provides PDF source links

---

# 🚀 Future Improvements

* Multi Document Support
* Chat Memory
* Web Interface
* Better Chunking
* Voice Support

---

# 💡 Example Questions

* What is Python?
* Explain OOP concepts
* What is Machine Learning?
* Explain list comprehension

---









