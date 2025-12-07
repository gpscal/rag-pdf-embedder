#!/usr/bin/env python3
"""
RAG PDF Embedder - A Generic RAG System for PDF Documents

Embeds any PDF document (converted to text) using Ollama embedding models,
then provides relevant context chunks for queries answered by your chosen LLM.

Usage:
    # First time: Build the embedding index
    python rag_embedder.py --build
    
    # Query mode: Find relevant content
    python rag_embedder.py --query "What is the main topic?"
    
    # Ask a question with RAG context
    python rag_embedder.py --ask "Explain the key concepts"
    
    # Use a different LLM model for answering
    python rag_embedder.py --llm "mistral:latest" --ask "Summarize chapter 1"
    
    # Interactive mode
    python rag_embedder.py --interactive

Configuration:
    Copy .env.example to .env and customize for your document and preferences.
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# CONFIGURATION (loaded from .env with sensible defaults)
# =============================================================================

SCRIPT_DIR = Path(__file__).parent

def get_env_path(key: str, default: str) -> Path:
    """Get a path from environment, resolving relative to script directory."""
    value = os.getenv(key, default)
    path = Path(value)
    if not path.is_absolute():
        path = SCRIPT_DIR / path
    return path

# Document settings
DOCUMENT_PATH = get_env_path("DOCUMENT_PATH", "./documents/document.txt")
DOCUMENT_NAME = os.getenv("DOCUMENT_NAME", "Document")
DOCUMENT_DESCRIPTION = os.getenv("DOCUMENT_DESCRIPTION", "")

# Ollama settings
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text:latest")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:latest")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "120"))

# RAG settings
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "300"))
MIN_CHUNK_SIZE = int(os.getenv("MIN_CHUNK_SIZE", "200"))
DEFAULT_TOP_K = int(os.getenv("TOP_K", "5"))

# Chapter detection patterns
CHAPTER_PATTERN = re.compile(r'^(?:CHAPTER|Chapter)\s+(\d+)[:\s]+(.+?)$', re.MULTILINE)
PART_PATTERN = re.compile(r'^(?:PART|Part)\s+([IVX\d]+)[:\s]+(.+?)$', re.MULTILINE)

# Database settings
DB_PATH = get_env_path("DB_PATH", "./embeddings.db")

# Custom system prompt (optional)
CUSTOM_SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", "")

# Runtime config (can be overridden by command line args)
_config = {
    "embed_model": DEFAULT_EMBED_MODEL,
    "llm_model": DEFAULT_LLM_MODEL,
    "top_k": DEFAULT_TOP_K,
    "document_path": DOCUMENT_PATH,
    "db_path": DB_PATH,
}


# =============================================================================
# EMBEDDING FUNCTIONS
# =============================================================================

def get_embedding(text: str) -> list[float]:
    """Get embedding vector from Ollama."""
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": _config["embed_model"], "prompt": text},
        timeout=60
    )
    response.raise_for_status()
    return response.json()["embedding"]


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    mag1 = sum(a * a for a in vec1) ** 0.5
    mag2 = sum(b * b for b in vec2) ** 0.5
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return dot_product / (mag1 * mag2)


# =============================================================================
# TEXT PROCESSING
# =============================================================================

def detect_chapter(text: str) -> tuple[Optional[int], Optional[str]]:
    """Detect if text starts with a chapter heading. Returns (chapter_num, chapter_title) or (None, None)."""
    # Match "Chapter X: Title" or "CHAPTER X Title" at the start
    match = re.match(r'^(?:CHAPTER|Chapter)\s+(\d+)[:\s]+(.+?)(?:\n|$)', text.strip())
    if match:
        return int(match.group(1)), match.group(2).strip()
    return None, None


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP, 
               min_size: int = MIN_CHUNK_SIZE) -> list[dict]:
    """Split text into overlapping chunks with chapter tracking, avoiding tiny orphan chunks."""
    chunks = []
    
    # Clean up the text
    text = re.sub(r'\n{3,}', '\n\n', text)  # Normalize multiple newlines
    
    # Track current chapter context
    current_chapter_num = None
    current_chapter_title = None
    
    # Split into paragraphs first for more control
    paragraphs = text.split('\n\n')
    
    current_chunk = ""
    chunk_start = 0
    current_pos = 0
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            current_pos += 2  # Account for \n\n
            continue
        
        # Check if this paragraph is a chapter heading
        chapter_num, chapter_title = detect_chapter(para)
        if chapter_num is not None:
            # Save current chunk before starting new chapter (if it's substantial)
            if current_chunk.strip() and len(current_chunk.strip()) >= min_size:
                chunks.append({
                    "text": current_chunk.strip(),
                    "start_pos": chunk_start,
                    "end_pos": current_pos,
                    "chapter_num": current_chapter_num,
                    "chapter_title": current_chapter_title
                })
                current_chunk = ""
            elif current_chunk.strip():
                # Tiny chunk - will be merged with the chapter content
                pass  # Keep current_chunk to merge with chapter
            
            # Update chapter context
            current_chapter_num = chapter_num
            current_chapter_title = chapter_title
            chunk_start = current_pos
        
        # Check if we need to start a new chunk (size limit reached)
        if len(current_chunk) + len(para) + 2 > chunk_size and len(current_chunk) >= min_size:
            # Save current chunk
            chunks.append({
                "text": current_chunk.strip(),
                "start_pos": chunk_start,
                "end_pos": current_pos,
                "chapter_num": current_chapter_num,
                "chapter_title": current_chapter_title
            })
            
            # Start new chunk with overlap (grab last portion of previous chunk for context)
            overlap_text = ""
            if overlap > 0 and len(current_chunk) > overlap:
                # Try to break at a sentence or paragraph boundary within overlap zone
                overlap_zone = current_chunk[-overlap*2:-overlap//2] if len(current_chunk) > overlap*2 else current_chunk[-overlap:]
                # Find a good break point (period, newline)
                for sep in ['\n', '. ', '? ', '! ']:
                    if sep in overlap_zone:
                        idx = overlap_zone.rfind(sep)
                        overlap_text = overlap_zone[idx+len(sep):] + current_chunk[-overlap//2:]
                        break
                else:
                    overlap_text = current_chunk[-overlap:]
            
            current_chunk = overlap_text + "\n\n" + para if overlap_text else para
            chunk_start = current_pos - len(overlap_text) if overlap_text else current_pos
        else:
            # Add to current chunk
            if current_chunk:
                current_chunk += "\n\n" + para
            else:
                current_chunk = para
        
        current_pos += len(para) + 2  # +2 for the \n\n separator
    
    # Don't forget the last chunk
    if current_chunk.strip():
        # If it's too small, try to merge with previous chunk
        if len(current_chunk.strip()) < min_size and chunks:
            # Merge with previous chunk if combined size is reasonable
            prev_chunk = chunks[-1]
            combined = prev_chunk["text"] + "\n\n" + current_chunk.strip()
            if len(combined) <= chunk_size * 1.5:  # Allow some flexibility
                chunks[-1] = {
                    "text": combined,
                    "start_pos": prev_chunk["start_pos"],
                    "end_pos": current_pos,
                    "chapter_num": prev_chunk["chapter_num"],
                    "chapter_title": prev_chunk["chapter_title"]
                }
            else:
                # Still add it even if small - better than losing content
                chunks.append({
                    "text": current_chunk.strip(),
                    "start_pos": chunk_start,
                    "end_pos": current_pos,
                    "chapter_num": current_chapter_num,
                    "chapter_title": current_chapter_title
                })
        else:
            chunks.append({
                "text": current_chunk.strip(),
                "start_pos": chunk_start,
                "end_pos": current_pos,
                "chapter_num": current_chapter_num,
                "chapter_title": current_chapter_title
            })
    
    return chunks


def get_chunk_hash(text: str) -> str:
    """Generate a unique hash for a chunk of text."""
    return hashlib.sha256(text.strip().encode('utf-8')).hexdigest()


# =============================================================================
# DATABASE FUNCTIONS
# =============================================================================

def init_db() -> sqlite3.Connection:
    """Initialize SQLite database for storing embeddings."""
    db_path = _config["db_path"]
    
    # Ensure parent directory exists
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Check if old schema exists and needs migration
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='chunks'")
    table_exists = cursor.fetchone() is not None
    
    if table_exists:
        # Check if we need to migrate
        cursor.execute("PRAGMA table_info(chunks)")
        columns = {row[1] for row in cursor.fetchall()}
        
        needs_migration = "text_hash" not in columns or "chapter_num" not in columns
        
        if needs_migration:
            print("🔄 Migrating database to new schema with chapter metadata...")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chunks_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    start_pos INTEGER,
                    end_pos INTEGER,
                    chapter_num INTEGER,
                    chapter_title TEXT,
                    embedding TEXT NOT NULL,
                    text_hash TEXT UNIQUE NOT NULL,
                    model TEXT NOT NULL
                )
            """)
            
            # Get old model info if available
            cursor.execute("SELECT value FROM metadata WHERE key='model'")
            row = cursor.fetchone()
            old_model = row[0] if row else "unknown"
            
            # Migrate existing data
            if "text_hash" in columns:
                cursor.execute("SELECT text, start_pos, end_pos, embedding, text_hash, model FROM chunks")
                rows = cursor.fetchall()
                for text, start_pos, end_pos, embedding, text_hash, model in rows:
                    cursor.execute(
                        """INSERT OR IGNORE INTO chunks_new 
                           (text, start_pos, end_pos, chapter_num, chapter_title, embedding, text_hash, model) 
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (text, start_pos, end_pos, None, None, embedding, text_hash, model)
                    )
            else:
                cursor.execute("SELECT text, start_pos, end_pos, embedding FROM chunks")
                rows = cursor.fetchall()
                for text, start_pos, end_pos, embedding in rows:
                    text_hash = get_chunk_hash(text)
                    cursor.execute(
                        """INSERT OR IGNORE INTO chunks_new 
                           (text, start_pos, end_pos, chapter_num, chapter_title, embedding, text_hash, model) 
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (text, start_pos, end_pos, None, None, embedding, text_hash, old_model)
                    )
            
            cursor.execute("DROP TABLE chunks")
            cursor.execute("ALTER TABLE chunks_new RENAME TO chunks")
            print(f"   Migrated {len(rows)} chunks to new schema")
    else:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                start_pos INTEGER,
                end_pos INTEGER,
                chapter_num INTEGER,
                chapter_title TEXT,
                embedding TEXT NOT NULL,
                text_hash TEXT UNIQUE NOT NULL,
                model TEXT NOT NULL
            )
        """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_text_hash ON chunks(text_hash)")
    conn.commit()
    return conn


def get_existing_hashes(conn: sqlite3.Connection, model: str) -> set:
    """Get all chunk hashes already in the database for a specific model."""
    cursor = conn.cursor()
    cursor.execute("SELECT text_hash FROM chunks WHERE model = ?", (model,))
    return {row[0] for row in cursor.fetchall()}


def get_embedding_stats(conn: sqlite3.Connection) -> dict:
    """Get statistics about the current embeddings."""
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) FROM chunks")
    total_chunks = cursor.fetchone()[0]
    
    cursor.execute("SELECT model, COUNT(*) FROM chunks GROUP BY model")
    by_model = {row[0]: row[1] for row in cursor.fetchall()}
    
    cursor.execute("SELECT SUM(LENGTH(text)) FROM chunks")
    total_chars = cursor.fetchone()[0] or 0
    
    return {
        "total_chunks": total_chunks,
        "by_model": by_model,
        "total_chars": total_chars
    }


# =============================================================================
# INDEX BUILDING
# =============================================================================

def build_index(force_rebuild: bool = False):
    """Read text file, chunk it, and create embeddings incrementally."""
    doc_path = _config["document_path"]
    db_path = _config["db_path"]
    
    print(f"📖 Reading {doc_path}...")
    
    if not doc_path.exists():
        print(f"❌ Document not found: {doc_path}")
        print("\n💡 To convert a PDF to text, run:")
        print(f"   ./convert_pdf.sh your_document.pdf")
        print("\n   Or manually with pdftotext:")
        print(f"   pdftotext -layout your_document.pdf {doc_path}")
        sys.exit(1)
    
    text = doc_path.read_text(encoding='utf-8', errors='ignore')
    source_chars = len(text)
    print(f"   Loaded {source_chars:,} characters from source")
    
    print("✂️  Chunking text...")
    chunks = chunk_text(text)
    total_chunks = len(chunks)
    print(f"   Created {total_chunks} chunks from source")
    
    if force_rebuild and db_path.exists():
        print("🗑️  Force rebuild: removing existing database...")
        db_path.unlink()
    
    conn = init_db()
    cursor = conn.cursor()
    
    existing_hashes = get_existing_hashes(conn, _config["embed_model"])
    print(f"📊 Found {len(existing_hashes)} existing chunks for model {_config['embed_model']}")
    
    chunks_to_embed = []
    for chunk in chunks:
        chunk_hash = get_chunk_hash(chunk["text"])
        if chunk_hash not in existing_hashes:
            chunk["hash"] = chunk_hash
            chunks_to_embed.append(chunk)
    
    new_chunks = len(chunks_to_embed)
    already_embedded = total_chunks - new_chunks
    
    if new_chunks == 0:
        print(f"\n✅ All {total_chunks} chunks are already embedded!")
        print_completion_status(conn, total_chunks, source_chars)
        conn.close()
        return
    
    print(f"🆕 {new_chunks} new chunks to embed ({already_embedded} already done)")
    print(f"🧠 Creating embeddings with {_config['embed_model']}...")
    print("   (This may take a few minutes...)\n")
    
    embedded_count = 0
    error_count = 0
    
    for i, chunk in enumerate(chunks_to_embed):
        try:
            embedding = get_embedding(chunk["text"])
            cursor.execute(
                """INSERT OR IGNORE INTO chunks 
                   (text, start_pos, end_pos, chapter_num, chapter_title, embedding, text_hash, model) 
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (chunk["text"], chunk["start_pos"], chunk["end_pos"],
                 chunk.get("chapter_num"), chunk.get("chapter_title"),
                 json.dumps(embedding), chunk["hash"], _config["embed_model"])
            )
            embedded_count += 1
            
            progress = (i + 1) / new_chunks
            bar_len = 40
            filled = int(bar_len * progress)
            bar = "█" * filled + "░" * (bar_len - filled)
            total_done = already_embedded + embedded_count
            pct_complete = (total_done / total_chunks) * 100
            print(f"\r   [{bar}] {i+1}/{new_chunks} new | {total_done}/{total_chunks} total ({pct_complete:.1f}%)", end="", flush=True)
            
            if (i + 1) % 50 == 0:
                conn.commit()
                
        except Exception as e:
            error_count += 1
            print(f"\n   ⚠️  Error on chunk {i}: {e}")
            continue
    
    print()
    
    cursor.execute(
        "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
        ("last_model", _config["embed_model"])
    )
    cursor.execute(
        "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
        ("source", str(doc_path))
    )
    cursor.execute(
        "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
        ("source_total_chunks", str(total_chunks))
    )
    cursor.execute(
        "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
        ("source_total_chars", str(source_chars))
    )
    cursor.execute(
        "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
        ("document_name", DOCUMENT_NAME)
    )
    
    conn.commit()
    
    print(f"\n✅ Embedded {embedded_count} new chunks ({error_count} errors)")
    print_completion_status(conn, total_chunks, source_chars)
    
    conn.close()


def print_completion_status(conn: sqlite3.Connection, source_chunks: int, source_chars: int):
    """Print detailed completion status."""
    stats = get_embedding_stats(conn)
    doc_path = _config["document_path"]
    
    print(f"\n{'='*60}")
    print("📈 EMBEDDING STATUS")
    print(f"{'='*60}")
    
    model = _config["embed_model"]
    model_chunks = stats["by_model"].get(model, 0)
    completion_pct = (model_chunks / source_chunks * 100) if source_chunks > 0 else 0
    
    print(f"\n📚 Document: {DOCUMENT_NAME}")
    print(f"   Source: {doc_path.name}")
    print(f"   Total characters: {source_chars:,}")
    print(f"   Total chunks: {source_chunks}")
    
    print(f"\n🧠 Model: {model}")
    print(f"   Chunks embedded: {model_chunks}/{source_chunks}")
    
    bar_len = 40
    filled = int(bar_len * (completion_pct / 100))
    bar = "█" * filled + "░" * (bar_len - filled)
    print(f"   Progress: [{bar}] {completion_pct:.1f}%")
    
    if completion_pct >= 100:
        print(f"\n🎉 COMPLETE! The entire document is embedded with {model}!")
    else:
        remaining = source_chunks - model_chunks
        print(f"\n⏳ {remaining} chunks remaining to embed")
    
    if len(stats["by_model"]) > 1:
        print(f"\n📊 All models in database:")
        for m, count in stats["by_model"].items():
            pct = (count / source_chunks * 100) if source_chunks > 0 else 0
            status = "✅" if pct >= 100 else "⏳"
            print(f"   {status} {m}: {count}/{source_chunks} ({pct:.1f}%)")
    
    db_path = _config["db_path"]
    print(f"\n💾 Database: {db_path}")
    if db_path.exists():
        print(f"   Size: {db_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"{'='*60}")


# =============================================================================
# SEARCH FUNCTIONS
# =============================================================================

def search(query: str, top_k: int = None, chapter_filter: int = None) -> list[dict]:
    """Search for relevant chunks using semantic similarity.
    
    Args:
        query: The search query
        top_k: Number of results to return
        chapter_filter: If set, only return chunks from this chapter number
    """
    if top_k is None:
        top_k = _config["top_k"]
    
    db_path = _config["db_path"]
    if not db_path.exists():
        print("❌ No index found. Run with --build first.")
        sys.exit(1)
    
    query_embedding = get_embedding(query)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    if chapter_filter is not None:
        cursor.execute(
            "SELECT id, text, embedding, chapter_num, chapter_title FROM chunks WHERE chapter_num = ?",
            (chapter_filter,)
        )
    else:
        cursor.execute("SELECT id, text, embedding, chapter_num, chapter_title FROM chunks")
    
    results = []
    for row in cursor.fetchall():
        chunk_id, text, embedding_json, chapter_num, chapter_title = row
        embedding = json.loads(embedding_json)
        similarity = cosine_similarity(query_embedding, embedding)
        results.append({
            "id": chunk_id,
            "text": text,
            "similarity": similarity,
            "chapter_num": chapter_num,
            "chapter_title": chapter_title
        })
    
    conn.close()
    
    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results[:top_k]


def detect_chapter_query(query: str) -> Optional[int]:
    """Detect if the query is asking about a specific chapter. Returns chapter number or None."""
    query_lower = query.lower()
    # Match patterns like "chapter 3", "ch 3", "chap 3", "chapter3"
    match = re.search(r'(?:chapter|chap|ch)\.?\s*(\d+)', query_lower)
    if match:
        return int(match.group(1))
    return None


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks as context for the LLM."""
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        # Build reference header with chapter info if available
        chapter_info = ""
        if chunk.get("chapter_num"):
            chapter_info = f" - Chapter {chunk['chapter_num']}"
            if chunk.get("chapter_title"):
                chapter_info += f": {chunk['chapter_title']}"
        
        header = f"[Reference {i} (relevance: {chunk['similarity']:.2f}){chapter_info}]"
        context_parts.append(f"{header}\n{chunk['text']}")
    return "\n\n---\n\n".join(context_parts)


# =============================================================================
# QUERY MODES
# =============================================================================

def query_mode(query: str, show_context: bool = True):
    """Search and display relevant content."""
    print(f"🔍 Searching for: {query}\n")
    
    # Check for chapter-specific query
    chapter_num = detect_chapter_query(query)
    if chapter_num:
        print(f"📖 Filtering for Chapter {chapter_num}\n")
        results = search(query, chapter_filter=chapter_num)
        if not results:
            print(f"   No results in Chapter {chapter_num}, searching all chapters...\n")
            results = search(query)
    else:
        results = search(query)
    
    if show_context:
        print("=" * 60)
        for i, r in enumerate(results, 1):
            chapter_info = ""
            if r.get("chapter_num"):
                chapter_info = f" [Ch.{r['chapter_num']}"
                if r.get("chapter_title"):
                    chapter_info += f": {r['chapter_title'][:30]}..."
                chapter_info += "]"
            
            print(f"\n📄 Result {i} (similarity: {r['similarity']:.3f}){chapter_info}")
            print("-" * 40)
            text = r['text'][:500] + "..." if len(r['text']) > 500 else r['text']
            print(text)
        print("\n" + "=" * 60)
    
    return results


def build_prompt(question: str, context: str) -> str:
    """Build the prompt for the LLM."""
    if CUSTOM_SYSTEM_PROMPT:
        # Use custom system prompt with placeholders
        system_prompt = CUSTOM_SYSTEM_PROMPT.format(
            document_name=DOCUMENT_NAME,
            context=context
        )
        return f"{system_prompt}\n\nQUESTION: {question}"
    
    # Default prompt
    doc_desc = f" ({DOCUMENT_DESCRIPTION})" if DOCUMENT_DESCRIPTION else ""
    return f"""You are an expert assistant for "{DOCUMENT_NAME}"{doc_desc}.
Use the following reference material to answer the question accurately and helpfully.
If the reference doesn't contain the answer, say so and provide general guidance if possible.

REFERENCE MATERIAL:
{context}

QUESTION: {question}

Provide a clear, helpful answer. Include specific details from the reference when relevant."""


def ask_with_rag(question: str):
    """Query with RAG context and send to Ollama."""
    print(f"🔍 Finding relevant content for: {question}\n")
    
    # Check if user is asking about a specific chapter
    chapter_num = detect_chapter_query(question)
    
    if chapter_num:
        print(f"📖 Detected chapter {chapter_num} query - filtering results...\n")
        # First try to get results from the specific chapter
        results = search(question, top_k=_config["top_k"] * 2, chapter_filter=chapter_num)
        
        if len(results) < 3:
            # Fall back to general search if not enough chapter-specific results
            print(f"   (Supplementing with general search results)\n")
            general_results = search(question, top_k=_config["top_k"])
            # Combine: chapter results first, then general
            seen_ids = {r["id"] for r in results}
            for r in general_results:
                if r["id"] not in seen_ids:
                    results.append(r)
                    if len(results) >= _config["top_k"]:
                        break
    else:
        results = search(question, top_k=_config["top_k"])
    
    context = format_context(results)
    
    prompt = build_prompt(question, context)
    
    llm_model = _config["llm_model"]
    print(f"📤 Sending to {llm_model} with context...\n")
    print("-" * 60)
    print(f"⏳ Waiting for model (may take a while to load)...", end="", flush=True)
    
    stop_spinner = threading.Event()
    first_token_received = threading.Event()
    
    def spinner():
        chars = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        i = 0
        while not stop_spinner.is_set() and not first_token_received.is_set():
            print(f"\r⏳ Waiting for model {chars[i % len(chars)]} ", end="", flush=True)
            time.sleep(0.1)
            i += 1
    
    spinner_thread = threading.Thread(target=spinner, daemon=True)
    spinner_thread.start()
    
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": llm_model, "prompt": prompt, "stream": True},
            stream=True,
            timeout=(10, LLM_TIMEOUT)
        )
        response.raise_for_status()
        
        for line in response.iter_lines():
            if line:
                if not first_token_received.is_set():
                    first_token_received.set()
                    print("\r" + " " * 40 + "\r", end="", flush=True)
                
                data = json.loads(line)
                print(data.get("response", ""), end="", flush=True)
                if data.get("done"):
                    print()
                    if "total_duration" in data:
                        duration = data["total_duration"] / 1e9
                        print(f"\n⏱️  Generated in {duration:.1f}s")
    except requests.exceptions.Timeout:
        stop_spinner.set()
        print(f"\n❌ Request timed out after {LLM_TIMEOUT} seconds")
    except requests.exceptions.ConnectionError:
        stop_spinner.set()
        print(f"\n❌ Cannot connect to Ollama at {OLLAMA_URL}")
        print("   Is Ollama running? Try: ollama serve")
    except Exception as e:
        stop_spinner.set()
        print(f"\n❌ Error: {e}")
    finally:
        stop_spinner.set()


def interactive_mode():
    """Interactive Q&A mode with RAG."""
    print(f"📚 RAG Assistant for: {DOCUMENT_NAME}")
    print(f"🤖 Using model: {_config['llm_model']}")
    print("   Type 'quit' to exit, 'model <name>' to change model")
    print("=" * 50)
    
    while True:
        try:
            question = input("\n❓ Your question: ").strip()
            if question.lower() in ('quit', 'exit', 'q'):
                break
            if not question:
                continue
            
            # Allow changing model mid-session
            if question.lower().startswith('model '):
                new_model = question[6:].strip()
                _config["llm_model"] = new_model
                print(f"🔄 Switched to model: {new_model}")
                continue
            
            ask_with_rag(question)
        except KeyboardInterrupt:
            break
    
    print("\n👋 Goodbye!")


def status_mode():
    """Show current embedding status without building."""
    db_path = _config["db_path"]
    doc_path = _config["document_path"]
    
    print(f"\n📋 Configuration:")
    print(f"   Document: {DOCUMENT_NAME}")
    print(f"   Source path: {doc_path}")
    print(f"   Database: {db_path}")
    print(f"   Embed model: {_config['embed_model']}")
    print(f"   LLM model: {_config['llm_model']}")
    print(f"   Ollama URL: {OLLAMA_URL}")
    
    if not db_path.exists():
        print("\n❌ No database found. Run with --build first.")
        return
    
    if not doc_path.exists():
        print(f"\n⚠️  Document not found: {doc_path}")
        print("   Cannot calculate completion percentage without source document.")
        
        # Still show what's in the database
        conn = init_db()
        stats = get_embedding_stats(conn)
        print(f"\n📊 Database contains:")
        print(f"   Total chunks: {stats['total_chunks']}")
        print(f"   Total characters: {stats['total_chars']:,}")
        for model, count in stats["by_model"].items():
            print(f"   - {model}: {count} chunks")
        conn.close()
        return
    
    text = doc_path.read_text(encoding='utf-8', errors='ignore')
    source_chars = len(text)
    chunks = chunk_text(text)
    total_chunks = len(chunks)
    
    conn = init_db()
    print_completion_status(conn, total_chunks, source_chars)
    conn.close()


def check_ollama():
    """Check if Ollama is running and accessible."""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        response.raise_for_status()
        models = response.json().get("models", [])
        print(f"✅ Ollama is running at {OLLAMA_URL}")
        print(f"   Available models: {len(models)}")
        for model in models[:10]:  # Show first 10
            print(f"   - {model['name']}")
        if len(models) > 10:
            print(f"   ... and {len(models) - 10} more")
        return True
    except requests.exceptions.ConnectionError:
        print(f"❌ Cannot connect to Ollama at {OLLAMA_URL}")
        print("   Start Ollama with: ollama serve")
        return False
    except Exception as e:
        print(f"❌ Error checking Ollama: {e}")
        return False


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=f"RAG System for {DOCUMENT_NAME} - Embed and query documents with AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
  Build the embedding index (incremental):
    python rag_embedder.py --build
    
  Force complete rebuild:
    python rag_embedder.py --build --force
    
  Check embedding progress:
    python rag_embedder.py --status
    
  Check Ollama connection:
    python rag_embedder.py --check
    
  Search for relevant content:
    python rag_embedder.py --query "main concepts"
    
  Ask a question:
    python rag_embedder.py --ask "What is this document about?"
    
  Use a different LLM model:
    python rag_embedder.py --llm "mistral:latest" --ask "Summarize the key points"
    
  Interactive mode:
    python rag_embedder.py --interactive

Configuration:
  Edit .env file to customize document path, models, and other settings.
  See .env.example for all available options.
        """
    )
    
    parser.add_argument("--build", action="store_true",
                        help="Build the embedding index (incremental)")
    parser.add_argument("--force", "-f", action="store_true",
                        help="Force complete rebuild")
    parser.add_argument("--status", "-s", action="store_true",
                        help="Show current embedding status")
    parser.add_argument("--check", "-c", action="store_true",
                        help="Check Ollama connection and list models")
    parser.add_argument("--query", "-q", type=str,
                        help="Search for relevant content")
    parser.add_argument("--ask", "-a", type=str,
                        help="Ask a question with RAG context")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Interactive Q&A mode")
    parser.add_argument("--model", "-m", type=str, default=DEFAULT_EMBED_MODEL,
                        help=f"Embedding model (default: {DEFAULT_EMBED_MODEL})")
    parser.add_argument("--llm", type=str, default=DEFAULT_LLM_MODEL,
                        help=f"LLM model for answers (default: {DEFAULT_LLM_MODEL})")
    parser.add_argument("--top-k", "-k", type=int, default=DEFAULT_TOP_K,
                        help=f"Number of chunks to retrieve (default: {DEFAULT_TOP_K})")
    parser.add_argument("--document", "-d", type=str,
                        help="Path to document (overrides .env)")
    parser.add_argument("--db", type=str,
                        help="Path to database (overrides .env)")
    
    args = parser.parse_args()
    
    # Update runtime config from command line
    _config["embed_model"] = args.model
    _config["llm_model"] = args.llm
    _config["top_k"] = args.top_k
    
    if args.document:
        _config["document_path"] = Path(args.document)
    if args.db:
        _config["db_path"] = Path(args.db)
    
    if args.build:
        build_index(force_rebuild=args.force)
    elif args.status:
        status_mode()
    elif args.check:
        check_ollama()
    elif args.query:
        query_mode(args.query)
    elif args.ask:
        ask_with_rag(args.ask)
    elif args.interactive:
        interactive_mode()
    else:
        parser.print_help()
        print(f"\n💡 Quick start:")
        print(f"   1. Copy a PDF to ./documents/")
        print(f"   2. Run: ./convert_pdf.sh documents/your_file.pdf")
        print(f"   3. Update .env with your document path")
        print(f"   4. Run: python rag_embedder.py --build")
        print(f"   5. Run: python rag_embedder.py --ask 'Your question here'")


if __name__ == "__main__":
    main()
