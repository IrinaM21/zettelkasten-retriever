# zettelkasten-retriever

A hybrid retrieval system for Zettelkasten note-taking that combines BM25 keyword search and semantic search to find related notes for linking.

## Overview

The `HybridRetriever` class helps you discover connections between notes in your Zettelkasten by finding the top 5 most related notes to any given note. It uses:

- **BM25 keyword search** - Finds notes with similar terminology and keywords
- **Semantic search** - Finds notes with similar meaning using embeddings
- **Reciprocal Rank Fusion (RRF)** - Intelligently merges both rankings for optimal results

## Features

- 🔍 **Hybrid Search**: Combines lexical (BM25) and semantic (embeddings) search
- 🎯 **Smart Ranking**: Uses RRF to merge results from both search methods
- 💾 **Persistent Storage**: Save and load retriever state with pickle
- 🚀 **Fast & Lightweight**: Built from scratch with minimal dependencies
- 📝 **Markdown-focused**: Designed for markdown-based Zettelkasten systems

## Installation

```bash
pip install numpy scikit-learn bm25s sentence-transformers
```

## Usage

### Basic Usage

```python
from retriever import HybridRetriever

# Initialize retriever with path to your notes
retriever = HybridRetriever(notes_path="path/to/your/notes")

# Load notes and build indices
retriever.load_notes()

# Find related notes for a specific note
results = retriever.find_related_notes(
    note_path="path/to/your/notes/my_note.md",
    top_k=5
)

# Results: List[(note_path, rrf_score, note_content)]
for path, score, content in results:
    print(f"{path}: {score:.4f}")
```

### Search with Custom Query

```python
# Search with any text query
results = retriever.retrieve(
    query="What are the benefits of spaced repetition?",
    top_k=5
)
```

### Save and Load State

```python
# Save retriever state (includes indices and embeddings)
retriever.save("my_zettelkasten.pkl")

# Load previously saved state
retriever = HybridRetriever()
retriever.load("my_zettelkasten.pkl")
```

## How It Works

1. **Indexing**: When you load notes, the retriever builds two indices:
   - BM25 index for keyword matching
   - Semantic embeddings using sentence-transformers

2. **Retrieval**: When searching for related notes:
   - BM25 ranks notes by keyword relevance
   - Semantic search ranks notes by embedding similarity
   - RRF merges both rankings using the formula: `score = 1/(60 + rank)`

3. **Results**: Returns the top 5 notes with their paths, scores, and content

## Implementation Details

- **Storage**: Uses simple Python dictionaries and numpy arrays (no external database)
- **BM25**: Powered by `bm25s` library
- **Embeddings**: Uses `sentence-transformers` (default: "all-MiniLM-L6-v2")
- **Similarity**: Cosine similarity via scikit-learn
- **Persistence**: State saved/loaded with pickle

## API Reference

### `HybridRetriever`

**`__init__(notes_path=None, model_name="all-MiniLM-L6-v2", rrf_k=60)`**
- Initialize the retriever
- `model_name`: Sentence transformer model for embeddings
- `rrf_k`: RRF constant (default 60)

**`load_notes(path=None)`**
- Load markdown files and build indices
- Recursively scans for `*.md` files

**`retrieve(query, top_k=5, exclude_paths=None)`**
- Search for related notes using hybrid search
- Returns: `List[(note_path, rrf_score, note_content)]`

**`find_related_notes(note_path, top_k=5)`**
- Find notes related to a specific note (excludes the source note)
- Returns: `List[(note_path, rrf_score, note_content)]`

**`save(filepath)` / `load(filepath)`**
- Persist/restore retriever state

**`get_note_content(note_path)`**
- Get content of a specific note

## License

See LICENSE file for details.