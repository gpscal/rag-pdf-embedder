#!/bin/bash
# =============================================================================
# RAG PDF Embedder - Setup Script
# =============================================================================
# This script sets up the environment for the RAG PDF Embedder
# Run with: ./setup.sh
# =============================================================================

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=================================================="
echo "🚀 RAG PDF Embedder - Setup"
echo "=================================================="
echo ""

# -----------------------------------------------------------------------------
# 1. Check Python
# -----------------------------------------------------------------------------
echo "📌 Step 1: Checking Python..."

if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
    echo "   ✅ Python $PYTHON_VERSION found"
else
    echo "   ❌ Python 3 not found!"
    echo "   Install Python 3.9+ from https://www.python.org/"
    exit 1
fi

# Check Python version is at least 3.9
PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d'.' -f1)
PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d'.' -f2)
if [ "$PYTHON_MAJOR" -lt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 9 ]); then
    echo "   ⚠️  Warning: Python 3.9+ recommended (you have $PYTHON_VERSION)"
fi

# -----------------------------------------------------------------------------
# 2. Check/Install pdftotext
# -----------------------------------------------------------------------------
echo ""
echo "📌 Step 2: Checking pdftotext..."

if command -v pdftotext &> /dev/null; then
    echo "   ✅ pdftotext is installed"
else
    echo "   ⚠️  pdftotext not found"
    echo ""
    
    # Detect OS and provide installation instructions
    if [ -f /etc/os-release ]; then
        . /etc/os-release
        case "$ID" in
            ubuntu|debian|pop|linuxmint)
                echo "   Installing poppler-utils (contains pdftotext)..."
                sudo apt-get update && sudo apt-get install -y poppler-utils
                ;;
            fedora)
                echo "   Installing poppler-utils..."
                sudo dnf install -y poppler-utils
                ;;
            rhel|centos|rocky|almalinux)
                echo "   Installing poppler-utils..."
                sudo dnf install -y poppler-utils || sudo yum install -y poppler-utils
                ;;
            arch|manjaro)
                echo "   Installing poppler..."
                sudo pacman -S --noconfirm poppler
                ;;
            opensuse*)
                echo "   Installing poppler-tools..."
                sudo zypper install -y poppler-tools
                ;;
            *)
                echo "   Unknown distribution. Please install poppler-utils manually:"
                echo "   - Debian/Ubuntu: sudo apt install poppler-utils"
                echo "   - Fedora/RHEL: sudo dnf install poppler-utils"
                echo "   - Arch: sudo pacman -S poppler"
                echo "   - macOS: brew install poppler"
                ;;
        esac
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        if command -v brew &> /dev/null; then
            echo "   Installing poppler via Homebrew..."
            brew install poppler
        else
            echo "   Please install Homebrew first, then run: brew install poppler"
            echo "   Or install poppler manually from https://poppler.freedesktop.org/"
        fi
    else
        echo "   Please install poppler-utils manually for your OS"
    fi
    
    # Verify installation
    if command -v pdftotext &> /dev/null; then
        echo "   ✅ pdftotext installed successfully"
    else
        echo "   ⚠️  pdftotext installation may have failed. You can install it later."
    fi
fi

# -----------------------------------------------------------------------------
# 3. Create Python virtual environment
# -----------------------------------------------------------------------------
echo ""
echo "📌 Step 3: Setting up Python virtual environment..."

if [ -d "venv" ]; then
    echo "   📁 Virtual environment already exists"
else
    echo "   Creating virtual environment..."
    python3 -m venv venv
    echo "   ✅ Virtual environment created"
fi

# Activate virtual environment
source venv/bin/activate
echo "   ✅ Virtual environment activated"

# -----------------------------------------------------------------------------
# 4. Install Python dependencies
# -----------------------------------------------------------------------------
echo ""
echo "📌 Step 4: Installing Python dependencies..."

pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "   ✅ Dependencies installed"

# -----------------------------------------------------------------------------
# 5. Create directory structure
# -----------------------------------------------------------------------------
echo ""
echo "📌 Step 5: Creating directory structure..."

mkdir -p documents
echo "   ✅ Created documents/ directory"

# -----------------------------------------------------------------------------
# 6. Setup configuration
# -----------------------------------------------------------------------------
echo ""
echo "📌 Step 6: Setting up configuration..."

if [ -f ".env" ]; then
    echo "   📁 .env file already exists (keeping existing)"
else
    cp .env.example .env
    echo "   ✅ Created .env from .env.example"
fi

# -----------------------------------------------------------------------------
# 7. Check Ollama
# -----------------------------------------------------------------------------
echo ""
echo "📌 Step 7: Checking Ollama..."

OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"

if curl -s "$OLLAMA_URL/api/tags" > /dev/null 2>&1; then
    echo "   ✅ Ollama is running at $OLLAMA_URL"
    
    # List available models
    echo ""
    echo "   Available models:"
    curl -s "$OLLAMA_URL/api/tags" | python3 -c "
import sys, json
data = json.load(sys.stdin)
models = data.get('models', [])
for m in models[:5]:
    print(f\"      - {m['name']}\")
if len(models) > 5:
    print(f'      ... and {len(models) - 5} more')
if not models:
    print('      (no models installed)')
" 2>/dev/null || echo "      (could not parse model list)"
else
    echo "   ⚠️  Ollama is not running at $OLLAMA_URL"
    echo ""
    echo "   To install Ollama:"
    echo "      curl -fsSL https://ollama.ai/install.sh | sh"
    echo ""
    echo "   To start Ollama:"
    echo "      ollama serve"
    echo ""
    echo "   To download required models:"
    echo "      ollama pull nomic-embed-text    # For embeddings"
    echo "      ollama pull llama3.2            # For answering questions"
fi

# -----------------------------------------------------------------------------
# 8. Make scripts executable
# -----------------------------------------------------------------------------
echo ""
echo "📌 Step 8: Making scripts executable..."

chmod +x rag_embedder.py convert_pdf.sh ask.sh setup.sh 2>/dev/null || true
echo "   ✅ Scripts are executable"

# -----------------------------------------------------------------------------
# Done!
# -----------------------------------------------------------------------------
echo ""
echo "=================================================="
echo "✅ Setup Complete!"
echo "=================================================="
echo ""
echo "📋 Next steps:"
echo ""
echo "   1. Activate the virtual environment:"
echo "      source venv/bin/activate"
echo ""
echo "   2. Start Ollama (if not running):"
echo "      ollama serve"
echo ""
echo "   3. Pull required models:"
echo "      ollama pull nomic-embed-text"
echo "      ollama pull llama3.2"
echo ""
echo "   4. Convert your PDF to text:"
echo "      ./convert_pdf.sh /path/to/your/document.pdf"
echo ""
echo "   5. Update .env with your document path:"
echo "      nano .env"
echo ""
echo "   6. Build the embedding index:"
echo "      python rag_embedder.py --build"
echo ""
echo "   7. Ask questions!"
echo "      python rag_embedder.py --ask \"What is this document about?\""
echo ""
echo "   Or use the quick script:"
echo "      ./ask.sh \"Your question here\""
echo ""
echo "For more help, see README.md or run:"
echo "   python rag_embedder.py --help"
echo ""
