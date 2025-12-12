#!/bin/bash
# =============================================================================
# Quick Ask Script for RAG PDF Embedder
# =============================================================================
# A convenient wrapper to quickly ask questions about your embedded document
#
# Usage:
#   ./ask.sh "Your question here"
#   ./ask.sh -m llama3.1 "Use a specific model"
#   ./ask.sh -i  # Interactive mode
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Default values
LLM_MODEL=""
INTERACTIVE=false
QUERY_MODE=false
SHOW_THINKING=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -m|--model)
            LLM_MODEL="$2"
            shift 2
            ;;
        -i|--interactive)
            INTERACTIVE=true
            shift
            ;;
        -q|--query)
            QUERY_MODE=true
            shift
            ;;
        -t|--think)
            SHOW_THINKING=true
            shift
            ;;
        -h|--help)
            echo ""
            echo "RAG PDF Embedder - Quick Ask"
            echo ""
            echo "Usage:"
            echo "  ./ask.sh \"Your question here\""
            echo "  ./ask.sh -m <model> \"Question\"    Use specific LLM model"
            echo "  ./ask.sh -i                        Interactive mode"
            echo "  ./ask.sh -q \"search term\"         Search mode (no LLM)"
            echo ""
            echo "Options:"
            echo "  -m, --model <name>    LLM model to use (e.g., llama3.2, mistral)"
            echo "  -i, --interactive     Start interactive Q&A session"
            echo "  -q, --query           Search only (show relevant chunks)"
            echo "  -t, --think           Show thinking/reasoning (for deepseek-r1)"
            echo "  -h, --help            Show this help message"
            echo ""
            echo "Examples:"
            echo "  ./ask.sh \"What is the main topic?\""
            echo "  ./ask.sh -m mistral:latest \"Explain the key concepts\""
            echo "  ./ask.sh -t \"Complex question\"   # Show reasoning"
            echo "  ./ask.sh -q \"configuration\""
            echo "  ./ask.sh -i"
            echo ""
            exit 0
            ;;
        -*)
            echo "Unknown option: $1"
            echo "Use -h for help"
            exit 1
            ;;
        *)
            QUESTION="$1"
            shift
            ;;
    esac
done

# Build command
CMD="python3 rag_embedder.py"

if [ "$INTERACTIVE" = true ]; then
    if [ -n "$LLM_MODEL" ]; then
        CMD="$CMD --llm \"$LLM_MODEL\""
    fi
    if [ "$SHOW_THINKING" = true ]; then
        CMD="$CMD --think"
    fi
    CMD="$CMD --interactive"
elif [ "$QUERY_MODE" = true ]; then
    if [ -z "$QUESTION" ]; then
        echo "❌ Error: No search query provided"
        echo "Usage: ./ask.sh -q \"search term\""
        exit 1
    fi
    CMD="$CMD --query \"$QUESTION\""
else
    if [ -z "$QUESTION" ]; then
        echo "❌ Error: No question provided"
        echo ""
        echo "Usage: ./ask.sh \"Your question here\""
        echo "       ./ask.sh -i    # For interactive mode"
        echo ""
        echo "Use -h for more options"
        exit 1
    fi
    
    if [ -n "$LLM_MODEL" ]; then
        CMD="$CMD --llm \"$LLM_MODEL\""
    fi
    if [ "$SHOW_THINKING" = true ]; then
        CMD="$CMD --think"
    fi
    CMD="$CMD --ask \"$QUESTION\""
fi

# Execute
eval $CMD
