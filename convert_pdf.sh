#!/bin/bash
# =============================================================================
# PDF to Text Converter for RAG PDF Embedder
# =============================================================================
# Converts PDF files to plain text using pdftotext (from poppler-utils)
#
# Usage:
#   ./convert_pdf.sh <input.pdf> [output.txt]
#
# Examples:
#   ./convert_pdf.sh document.pdf                    # Output: documents/document.txt
#   ./convert_pdf.sh /path/to/book.pdf              # Output: documents/book.txt
#   ./convert_pdf.sh doc.pdf custom_output.txt      # Output: custom_output.txt
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_usage() {
    echo ""
    echo "Usage: $0 <input.pdf> [output.txt]"
    echo ""
    echo "Arguments:"
    echo "  input.pdf    Path to the PDF file to convert"
    echo "  output.txt   (Optional) Output path for the text file"
    echo "               Default: documents/<pdf_basename>.txt"
    echo ""
    echo "Examples:"
    echo "  $0 my_document.pdf"
    echo "  $0 /path/to/book.pdf"
    echo "  $0 manual.pdf ./my_manual.txt"
    echo ""
    echo "Options:"
    echo "  -h, --help   Show this help message"
    echo "  -l, --layout Preserve layout (better for formatted documents)"
    echo "  -r, --raw    Raw extraction (faster, less formatting)"
    echo ""
}

# Check for help flag
if [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
    print_usage
    exit 0
fi

# Check if pdftotext is installed
if ! command -v pdftotext &> /dev/null; then
    echo -e "${RED}❌ Error: pdftotext is not installed${NC}"
    echo ""
    echo "Install it with one of the following commands:"
    echo ""
    echo "  Ubuntu/Debian:"
    echo "    sudo apt install poppler-utils"
    echo ""
    echo "  Fedora/RHEL/CentOS:"
    echo "    sudo dnf install poppler-utils"
    echo ""
    echo "  Arch Linux:"
    echo "    sudo pacman -S poppler"
    echo ""
    echo "  macOS (Homebrew):"
    echo "    brew install poppler"
    echo ""
    exit 1
fi

# Parse options
LAYOUT_FLAG="-layout"
while [[ "$1" == -* ]]; do
    case "$1" in
        -l|--layout)
            LAYOUT_FLAG="-layout"
            shift
            ;;
        -r|--raw)
            LAYOUT_FLAG=""
            shift
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            print_usage
            exit 1
            ;;
    esac
done

# Check if input file is provided
if [ -z "$1" ]; then
    echo -e "${RED}❌ Error: No input file specified${NC}"
    print_usage
    exit 1
fi

INPUT_PDF="$1"

# Check if input file exists
if [ ! -f "$INPUT_PDF" ]; then
    echo -e "${RED}❌ Error: File not found: $INPUT_PDF${NC}"
    exit 1
fi

# Check if it's actually a PDF
if ! file "$INPUT_PDF" | grep -qi "pdf"; then
    echo -e "${YELLOW}⚠️  Warning: File may not be a PDF: $INPUT_PDF${NC}"
fi

# Determine output path
if [ -n "$2" ]; then
    OUTPUT_TXT="$2"
else
    # Create documents directory if it doesn't exist
    mkdir -p "$SCRIPT_DIR/documents"
    
    # Extract basename and change extension
    BASENAME=$(basename "$INPUT_PDF" .pdf)
    BASENAME=$(basename "$BASENAME" .PDF)
    OUTPUT_TXT="$SCRIPT_DIR/documents/${BASENAME}.txt"
fi

# Get file info
PDF_PAGES=$(pdfinfo "$INPUT_PDF" 2>/dev/null | grep "Pages:" | awk '{print $2}' || echo "unknown")
PDF_SIZE=$(du -h "$INPUT_PDF" | cut -f1)

echo ""
echo -e "${BLUE}📄 PDF to Text Converter${NC}"
echo "=================================================="
echo ""
echo -e "Input:   ${GREEN}$INPUT_PDF${NC}"
echo "Output:  $OUTPUT_TXT"
echo "Pages:   $PDF_PAGES"
echo "Size:    $PDF_SIZE"
echo ""

# Convert PDF to text
echo -e "${YELLOW}🔄 Converting...${NC}"

if pdftotext $LAYOUT_FLAG "$INPUT_PDF" "$OUTPUT_TXT" 2>&1; then
    # Get output stats
    OUTPUT_SIZE=$(du -h "$OUTPUT_TXT" | cut -f1)
    OUTPUT_LINES=$(wc -l < "$OUTPUT_TXT")
    OUTPUT_CHARS=$(wc -c < "$OUTPUT_TXT")
    
    echo ""
    echo -e "${GREEN}✅ Conversion complete!${NC}"
    echo ""
    echo "Output statistics:"
    echo "  File size:   $OUTPUT_SIZE"
    echo "  Lines:       $OUTPUT_LINES"
    echo "  Characters:  $OUTPUT_CHARS"
    echo ""
    
    # Show first few lines as preview
    echo "Preview (first 10 lines):"
    echo "--------------------------------------------------"
    head -n 10 "$OUTPUT_TXT"
    echo "--------------------------------------------------"
    echo ""
    
    # Update .env suggestion
    RELATIVE_PATH="${OUTPUT_TXT#$SCRIPT_DIR/}"
    echo -e "${BLUE}📝 Next steps:${NC}"
    echo ""
    echo "1. Update your .env file with the document path:"
    echo ""
    echo "   DOCUMENT_PATH=./$RELATIVE_PATH"
    echo "   DOCUMENT_NAME=\"Your Document Name\""
    echo ""
    echo "2. Build the embedding index:"
    echo ""
    echo "   python rag_embedder.py --build"
    echo ""
    echo "3. Start asking questions:"
    echo ""
    echo "   python rag_embedder.py --ask \"What is this document about?\""
    echo ""
else
    echo ""
    echo -e "${RED}❌ Conversion failed!${NC}"
    echo ""
    echo "Common issues:"
    echo "  - PDF is encrypted/password-protected"
    echo "  - PDF contains only images (scanned document)"
    echo "  - Corrupted PDF file"
    echo ""
    echo "For scanned PDFs, you may need OCR software like:"
    echo "  - ocrmypdf (sudo apt install ocrmypdf)"
    echo "  - Tesseract (sudo apt install tesseract-ocr)"
    echo ""
    exit 1
fi
