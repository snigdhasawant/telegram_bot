import os
import re
import asyncio
import logging
from typing import List
from dotenv import load_dotenv

from telegram import Update, constants
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

# DIRECT CHROMA
import chromadb
from chromadb.config import Settings

# MiniLM (384-dim)
from sentence_transformers import SentenceTransformer

# Gemini LLM
from langchain_google_genai import ChatGoogleGenerativeAI


# ----------------- CONFIG -----------------
load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

MODEL_NAME = "gemini-2.0-flash"

CHROMA_DIR = "chroma_db"
PDF_DIR_NAME = "pdfs"
PDF_SERVE_HOST = "http://localhost:8000"

TOP_K_CHUNKS = 10 

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", 
    level=logging.INFO
)
logger = logging.getLogger(__name__)


# ----------------- MiniLM Embedding (384 dim) -----------------
class MiniLMEmbedding:
    def __init__(self):
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def embed(self, text_or_list):
        return self.model.encode(text_or_list).tolist()


# ----------------- HELPERS -----------------
def _clean_text(t: str) -> str:
    return re.sub(r'\s+', ' ', (t or "")).strip()

def _split_sentences(text: str) -> List[str]:
    t = _clean_text(text)
    if not t: return []
    return [s.strip() for s in re.split(r'(?<=[\.\?\!])\s+', t) if s.strip()]

def build_pdf_link(source: str, page) -> str:
    filename = os.path.basename(source or "unknown.pdf")
    if page is not None and str(page).isdigit():
        return f"{PDF_SERVE_HOST}/{PDF_DIR_NAME}/{filename}#page={int(page)+1}"
    return f"{PDF_SERVE_HOST}/{PDF_DIR_NAME}/{filename}"

def clean_html_for_telegram(text: str) -> str:
    text = re.sub(r'```html', '', text, flags=re.IGNORECASE)
    text = re.sub(r'```', '', text)
    text = text.replace('<p>', '').replace('</p>', '\n\n')
    text = text.replace('<div>', '').replace('</div>', '')
    text = text.replace('<br>', '\n')
    text = text.replace('<ul>', '').replace('</ul>', '')
    text = text.replace('<ol>', '').replace('</ol>', '')
    text = text.replace('<li>', '• ').replace('</li>', '\n')
    return text.strip()


# ----------------- CHROMA SEARCH (with embedding) -----------------
def chroma_search(query: str, collection, embedder, k: int = TOP_K_CHUNKS):
    query_vec = embedder.embed(query)

    res = collection.query(
        query_embeddings=[query_vec],
        n_results=k,
        include=["documents", "metadatas"]
    )

    docs = []
    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        class Doc:
            def __init__(self, content, meta):
                self.page_content = content
                self.metadata = meta
        docs.append(Doc(doc, meta))
    return docs


# ----------------- AI ENGINE -----------------
async def rag_query(question: str, vector_search, collection, embedder) -> str:

    docs = vector_search(question, collection, embedder)
    if not docs:
        return "I couldn't find any information about that in your PDFs."

    context_entries = []
    used_sources = {}
    q_words = set(w.lower() for w in re.findall(r'\w+', question) if len(w) > 3)

    for i, d in enumerate(docs):
        meta = d.metadata
        src = meta.get("source", "unknown")
        page = meta.get("page", 0)
        content = d.page_content
        
        sentences = _split_sentences(content)
        scored = [(sum(1 for w in q_words if w in s.lower()), s) for s in sentences]
        scored.sort(key=lambda x: x[0], reverse=True)
        
        top_sents = [s for _, s in scored[:3]]
        ref_id = f"Doc{i+1}"

        context_entries.append(
            f"[{ref_id}] (File: {os.path.basename(src)}, Page: {page})\n"
            f"Content: {' ... '.join(top_sents)}"
        )

        used_sources[ref_id] = (src, page)

    context_str = "\n\n".join(context_entries)

    system_prompt = f"""
    You are an expert Python Tutor for a Telegram Bot.
    Use ONLY <b>, <i>, <pre><code> for code. No markdown.
    Cite sources as [DocX].

    Context:
    {context_str}
    """

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.3
    )

    response = await llm.ainvoke([
        ("system", system_prompt),
        ("human", question)
    ])

    raw_answer = response.content
    cleaned_answer = clean_html_for_telegram(raw_answer)

    # Source links
    source_text = "\n\n<b>📚 References:</b>\n"
    unique_links = set()

    for doc_id, (src, page) in used_sources.items():
        link = build_pdf_link(src, page)
        fname = os.path.basename(src)
        entry = f"• <a href='{link}'>{fname} (Page {page})</a>"
        if entry not in unique_links:
            source_text += entry + "\n"
            unique_links.add(entry)

    return cleaned_answer + source_text


# ----------------- BOT -----------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "👋 <b>Hello!</b> I am your Python Tutor.\nAsk me anything!",
        parse_mode=constants.ParseMode.HTML
    )

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_msg = update.message.text
    if not user_msg: return

    await update.message.chat.send_action(action=constants.ChatAction.TYPING)

    vector_search = context.application.bot_data["vector_search"]
    collection     = context.application.bot_data["collection"]
    embedder       = context.application.bot_data["embedder"]

    response = await rag_query(user_msg, vector_search, collection, embedder)

    await update.message.reply_text(response, parse_mode=constants.ParseMode.HTML)


# ----------------- MAIN -----------------
def main():
    print("Loading DB...")

    client = chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings())
    collection = client.get_collection("rag_collection")

    print("DB OK. Count:", collection.count())

    embedder = MiniLMEmbedding()

    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.bot_data["vector_search"] = chroma_search
    app.bot_data["collection"] = collection
    app.bot_data["embedder"] = embedder

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("🤖 Bot running...")
    app.run_polling()


if __name__ == "__main__":
    main()
