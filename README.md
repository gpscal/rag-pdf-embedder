# RAG PDF Embedder

A local RAG (Retrieval-Augmented Generation) system that lets you ask questions about any PDF document using Ollama's embedding and language models. All processing happens locally on your machine - no data is sent to external services.

## Features

- 📄 **PDF Support** - Convert any PDF to text and embed it for semantic search
- 🧠 **Local AI** - Uses Ollama for embeddings and LLM responses (100% local)
- 🔍 **Semantic Search** - Find relevant content based on meaning, not just keywords
- 💬 **RAG-Powered Q&A** - Get accurate answers grounded in your document
- 💭 **Reasoning Model Support** - Show thinking process with DeepSeek-R1 and similar models
- 📊 **Incremental Indexing** - Resume interrupted embedding builds
- ⚙️ **Configurable** - Choose your embedding model, LLM, and chunk settings
- 🚀 **Easy Setup** - Single script deployment

## Table of Contents

- [Quick Start](#quick-start)
- [Installation](#installation)
  - [Prerequisites](#prerequisites)
  - [Automated Setup](#automated-setup)
  - [Manual Setup](#manual-setup)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Converting PDFs](#converting-pdfs)
  - [Building the Index](#building-the-index)
  - [Asking Questions](#asking-questions)
  - [Using Reasoning Models](#using-reasoning-models)
  - [Interactive Mode](#interactive-mode)
- [Model Recommendations](#model-recommendations)
- [Troubleshooting](#troubleshooting)
- [How It Works](#how-it-works)

## Quick Start

```bash
# 1. Clone or download this repository
git clone <repository-url>
cd rag-pdf-embedder

# 2. Run setup
./setup.sh

# 3. Activate virtual environment
source venv/bin/activate

# 4. Start Ollama and pull models
ollama serve  # In a separate terminal
ollama pull nomic-embed-text
ollama pull llama3.2

# 5. Convert your PDF
./convert_pdf.sh /path/to/your/document.pdf

# 6. Update .env with your document path
nano .env  # or use your preferred editor

# 7. Build embeddings
python rag_embedder.py --build

# 8. Ask questions!
./ask.sh "What is this document about?"
```

## Installation

### Prerequisites

1. **Python 3.9+** - Check with `python3 --version`
2. **Ollama** - Local LLM runtime
3. **pdftotext** - PDF to text converter (from poppler-utils)

### Automated Setup

The easiest way to get started is with the setup script:

```bash
chmod +x setup.sh
./setup.sh
```

This script will:
- Check Python installation
- Install pdftotext (poppler-utils) if missing
- Create a Python virtual environment
- Install Python dependencies
- Create the `documents/` directory
- Copy `.env.example` to `.env`
- Check Ollama status

### Manual Setup

If you prefer manual installation:

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Install pdftotext (poppler-utils)
# Ubuntu/Debian:
sudo apt install poppler-utils

# Fedora/RHEL:
sudo dnf install poppler-utils

# macOS:
brew install poppler

# 4. Install Ollama (if not installed)
curl -fsSL https://ollama.ai/install.sh | sh

# 5. Pull required models
ollama pull nomic-embed-text
ollama pull llama3.2

# 6. Create configuration
cp .env.example .env
nano .env  # Edit with your settings

# 7. Create documents directory
mkdir -p documents
```

## Configuration

Configuration is managed through the `.env` file. Copy from the example:

```bash
cp .env.example .env
```

### Key Settings

| Variable | Description | Default |
|----------|-------------|---------|
| `DOCUMENT_PATH` | Path to your text file | `./documents/document.txt` |
| `DOCUMENT_NAME` | Display name for your document | `Document` |
| `OLLAMA_URL` | Ollama API endpoint | `http://localhost:11434` |
| `EMBED_MODEL` | Model for creating embeddings | `nomic-embed-text:latest` |
| `LLM_MODEL` | Model for answering questions | `llama3.2:latest` |
| `LLM_TIMEOUT` | Timeout for LLM responses (seconds) | `120` |
| `CHUNK_SIZE` | Characters per chunk | `1000` |
| `CHUNK_OVERLAP` | Overlap between chunks | `200` |
| `TOP_K` | Number of chunks to retrieve | `5` |
| `DB_PATH` | SQLite database location | `./embeddings.db` |

### Example Configuration

```env
# Document settings
DOCUMENT_PATH=./documents/user_manual.txt
DOCUMENT_NAME=Product User Manual
DOCUMENT_DESCRIPTION=Complete user guide for XYZ product

# Model settings
EMBED_MODEL=nomic-embed-text:latest
LLM_MODEL=deepseek-r1:8b

# Increase timeout for reasoning models
LLM_TIMEOUT=180
```

## Usage

### Converting PDFs

Before you can embed a PDF, you need to convert it to plain text:

```bash
# Basic usage - output goes to documents/
./convert_pdf.sh /path/to/document.pdf

# Specify custom output path
./convert_pdf.sh /path/to/document.pdf ./custom/path/output.txt

# Preserve layout (better for formatted documents)
./convert_pdf.sh -l document.pdf

# Raw extraction (faster)
./convert_pdf.sh -r document.pdf
```

**Manual conversion with pdftotext:**

```bash
# Standard conversion
pdftotext document.pdf documents/document.txt

# With layout preservation
pdftotext -layout document.pdf documents/document.txt

# Specific page range
pdftotext -f 1 -l 50 document.pdf documents/document.txt
```

After conversion, update your `.env` file:

```env
DOCUMENT_PATH=./documents/document.txt
DOCUMENT_NAME=My Document Title
```

### Building the Index

Build the embedding index for your document:

```bash
# Build index (incremental - resumes if interrupted)
python rag_embedder.py --build

# Force complete rebuild
python rag_embedder.py --build --force

# Check status
python rag_embedder.py --status

# Use a different embedding model
python rag_embedder.py --model mxbai-embed-large:latest --build
```

### Asking Questions

Once the index is built, you can ask questions:

```bash
# Using the main script
python rag_embedder.py --ask "What are the main topics covered?"

# Using the quick script
./ask.sh "How do I configure X?"

# Use a different LLM
./ask.sh -m mistral:latest "Explain the key concepts"
python rag_embedder.py --llm llama3.1:8b --ask "Summarize chapter 1"

# Search without LLM (just show relevant chunks)
./ask.sh -q "configuration"
python rag_embedder.py --query "installation"
```

### Using Reasoning Models

For complex questions that benefit from step-by-step reasoning, you can use models like DeepSeek-R1 with the `--think` flag to see the model's thought process:

```bash
# Show thinking/reasoning process
python rag_embedder.py --ask "Explain how to perform a network scan" --think
./ask.sh -t "What are the steps to crack a password hash?"

# Combine with model selection
./ask.sh -m deepseek-r1:8b -t "Compare these two approaches"
```

When `--think` is enabled with a reasoning model (deepseek-r1, qwq, qwen3), you'll see:
- 💭 The model's reasoning process (displayed in dim text)
- Followed by the final answer

**Note:** Reasoning models take longer to respond but can provide more thorough analysis for complex questions. Consider increasing `LLM_TIMEOUT` in your `.env` file (e.g., `LLM_TIMEOUT=180`).

### Interactive Mode

For multiple questions, use interactive mode:

```bash
# Start interactive session
python rag_embedder.py --interactive

# Or with the quick script
./ask.sh -i

# With thinking enabled
./ask.sh -i -t
```

In interactive mode:
- Type your questions and press Enter
- Type `model <name>` to switch LLM models
- Type `quit` or `exit` to end the session

### Command Reference

```bash
# Build and manage embeddings
python rag_embedder.py --build           # Build embedding index
python rag_embedder.py --build --force   # Rebuild from scratch
python rag_embedder.py --status          # Show embedding status
python rag_embedder.py --check           # Check Ollama connection

# Query and ask
python rag_embedder.py --query "text"    # Search for relevant chunks
python rag_embedder.py --ask "question"  # Ask with RAG context
python rag_embedder.py --interactive     # Interactive Q&A mode

# Options
--model, -m     Embedding model (for --build)
--llm           LLM model (for --ask)
--top-k, -k     Number of chunks to retrieve
--document, -d  Override document path
--db            Override database path
--think, -t     Show reasoning process (for deepseek-r1, qwq, qwen3)
```

**Quick script (ask.sh) options:**

```bash
./ask.sh "question"           # Ask a question
./ask.sh -m <model> "question"  # Use specific LLM model
./ask.sh -t "question"        # Show thinking/reasoning
./ask.sh -q "search term"     # Search only (no LLM)
./ask.sh -i                   # Interactive mode
./ask.sh -h                   # Show help
```

## Model Recommendations

### Embedding Models

| Model | Size | Speed | Quality | Best For |
|-------|------|-------|---------|----------|
| `nomic-embed-text:latest` | 274MB | Fast | Good | General use (recommended) |
| `mxbai-embed-large:latest` | 670MB | Medium | Higher | Better accuracy |
| `qwen3-embedding:0.6b` | 0.6GB | Fast | Good | Lightweight alternative |
| `qwen3-embedding:8b` | 8GB | Slower | Higher | Best accuracy |
| `all-minilm:latest` | 46MB | Fastest | Lower | Quick testing |

### LLM Models

| Model | Size | Speed | Quality | Best For |
|-------|------|-------|---------|----------|
| `llama3.2:latest` | 2GB | Fast | Good | General use (recommended) |
| `llama3.1:8b` | 4.7GB | Medium | Higher | Better responses |
| `mistral:latest` | 4.1GB | Medium | Good | Alternative to Llama |
| `deepseek-r1:8b` | 4.9GB | Slower | High | Complex reasoning (use with `--think`) |
| `qwen2.5:7b` | 4.4GB | Medium | Good | Multilingual |
| `phi3:latest` | 2.2GB | Fast | Good | Lightweight |

### Reasoning Models

Reasoning models like `deepseek-r1:8b` use chain-of-thought reasoning before answering. They're particularly useful for:

- **Complex analytical questions** requiring multi-step reasoning
- **Questions requiring inference** from the context
- **Synthesis of information** from multiple sources
- **Comparison and evaluation** tasks

Pull models with:

```bash
ollama pull <model-name>

# For example, to use reasoning:
ollama pull deepseek-r1:8b
```

## Troubleshooting

### Ollama Connection Issues

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Start Ollama
ollama serve

# Or as a service
sudo systemctl start ollama
```

### PDF Conversion Issues

**Problem:** pdftotext not found

```bash
# Install poppler-utils
sudo apt install poppler-utils  # Debian/Ubuntu
sudo dnf install poppler-utils  # Fedora/RHEL
brew install poppler            # macOS
```

**Problem:** PDF is scanned (image-based)

```bash
# Install OCR tools
sudo apt install ocrmypdf tesseract-ocr

# Convert with OCR
ocrmypdf input.pdf output.pdf
pdftotext output.pdf documents/output.txt
```

### Embedding Issues

**Problem:** Embedding takes too long

- Use a smaller embedding model: `--model all-minilm:latest`
- Reduce chunk size in `.env`: `CHUNK_SIZE=500`
- The process is incremental - you can interrupt and resume

**Problem:** Out of memory

- Use smaller models
- Process on a machine with more RAM
- Reduce `TOP_K` for queries

### Query Issues

**Problem:** Poor quality answers

- Increase `TOP_K` to retrieve more context
- Use a better LLM model
- Ensure your PDF converted properly (check the .txt file)
- Try rebuilding with a better embedding model

**Problem:** Reasoning model times out

- Increase `LLM_TIMEOUT` in `.env` (e.g., `LLM_TIMEOUT=180` or higher)
- Reasoning models like deepseek-r1 take longer but provide more thorough answers

## How It Works

1. **PDF Conversion**: `pdftotext` extracts text from your PDF

2. **Text Chunking**: The document is split into overlapping chunks (~1000 characters each) to maintain context across chunk boundaries

3. **Embedding**: Each chunk is converted to a high-dimensional vector using Ollama's embedding model. These vectors capture semantic meaning.

4. **Storage**: Embeddings are stored in a local SQLite database for fast retrieval

5. **Query**: When you ask a question:
   - Your question is embedded using the same model
   - Cosine similarity finds the most relevant chunks
   - The top-K chunks become context for the LLM
   - The LLM generates an answer based on the context
   - (Optional) Reasoning models show their thought process with `--think`

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Your PDF  │────▶│  pdftotext  │────▶│  .txt file  │
└─────────────┘     └─────────────┘     └─────────────┘
                                              │
                                              ▼
                                       ┌─────────────┐
                                       │   Chunking  │
                                       └─────────────┘
                                              │
                                              ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Ollama     │────▶│  Embedding  │────▶│  SQLite DB  │
│  (embed)    │     │   Vectors   │     │ (storage)   │
└─────────────┘     └─────────────┘     └─────────────┘
                                              │
                                              │
     ┌────────────────────────────────────────┘
     │
     ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Question   │────▶│  Semantic   │────▶│  Top-K      │
│  Embedding  │     │   Search    │     │  Chunks     │
└─────────────┘     └─────────────┘     └─────────────┘
                                              │
                                              ▼
                                       ┌─────────────┐
                                       │   Ollama    │
                                       │   (LLM)     │
                                       └─────────────┘
                                              │
                            ┌─────────────────┴─────────────────┐
                            │                                   │
                            ▼                                   ▼
                     ┌─────────────┐                     ┌─────────────┐
                     │  💭 Think   │ (with --think)     │   Answer    │
                     │  (reasoning)│ ─────────────────▶ │             │
                     └─────────────┘                     └─────────────┘
```

## File Structure

```
rag-pdf-embedder/
├── rag_embedder.py    # Main RAG application
├── ask.sh             # Quick ask script
├── convert_pdf.sh     # PDF to text converter
├── setup.sh           # Environment setup script
├── requirements.txt   # Python dependencies
├── .env.example       # Configuration template
├── .env               # Your configuration (not in git)
├── README.md          # This file
├── documents/         # Default location for text files
│   └── *.txt          # Your converted documents
└── *.db               # SQLite database (created on build)
```

## License

MIT License - Feel free to use, modify, and distribute.

## Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.
