# zettelkasten-retriever

Zettelkasten-inspired knowledge management via CLI. Search for and link notes faster using BM25, semantic, and hybrid search.

## Intro

Zettelkasten is a knowledge management system that seeks to improve on traditional note taking. In Zettelkasten, each note represents one idea. The content is up to a few sentences. It can include a reference to linked ideas (e.g. [[Connected Note]]) or an external source ([Text](link)). The resulting system focuses on connecting ideas rather than collecting and organizing them [1], which has downstream benefits such as discovering unexpected connections [1].

The goal of this repository is to use this connection-focused approach to note-taking with retrieval techniques to (1) create an easy-to-use note-taking system that promotes cross-disciplinary discovery and (2) explore the capabilities of Claude Code.

In a Zettelkasten system with very many notes, it can be difficult to create and maintain links, especially unobvious ones. On note creation, this tool shows the top 5 most relevant notes according to keyword, semantic, and hybrid search. The user may also use these search methods to find relevant notes by simply inputting a query.

## Features

![Select notes directory](images/notes_dir.png)

Enter notes directory on startup

![Menu](images/menu.png)

Menu

### Add notes

![Create note step 1](images/create_note.png)

Select option 1. Enter desired note title, or press enter to use timestamp [YYYYMMDD_HHMMSS.md]

![Create note step 2](images/create_note_1.png)

Write the note, and press Ctrl+D or Ctrl+Z to save

![Create note step 3](images/create_notes_2.png)

Select y to link this note to another, n to continue without linking. When the note is created, a .md file will be added to the previously indicated directory. The BM25 index will be updated and note content will be embedded and stored for future searches. Finally, the networkx link graph will be updated with the note node and any new links.

### Search notes

![Search notes](images/search_notes.png)

Select option 2, and enter a query. Retrieves top 5 (max) results in descending order. Shows filename, score, and note content. 

Three search methods are used:

- BM25 keyword search: capture specific terms, accounts for saturation as well as length (less important in this context, see below). Implementation: [`bm25s` library](https://github.com/xhluca/bm25s) for speed (memory trade-off).
- Semantic search (cosine similarity): used to train the default embedding model [2,3], vectors not normalized
- Hybrid search: combines scores from BM25 and semantic search using Reciprocal Rank Fusion

### View a note

![View notes](images/view_note.png)

Select option 3, and enter filename to view a note.

### Delete a note

Removing notes that are redundant, inaccurate, or otherwise not useful is important to the Zettelkasten system. When this option is selected, the indicated note is removed from memory and the dictionary of notes. The graph of note links and BM25 index are updated.

![Delete notes](images/delete_note.png)

Select option 4, enter filename, and confirm to delete a note. The selected note will be
deleted from the indicated directory. BM25 index, embedding matrix, and link graph are updated accordingly.

### Rebuild link graph (sync)

Updates the retriever to include all notes and links in the directory. Useful if notes/links added without the use of this tool.

![Sync notes](images/rebuild.png)

Select option 5 to sync with indicated directory.

### Save state

Dumps notes, note_paths, embeddings, bm25 index, and link graph into a pickle file for fast startup. Runs automatically when interface is exited (using the menu option or Ctrl+C, recommended to run manually in case process terminates).

![Save](images/save_state.png)

Select option 6 to save state.

### Graph visualization

Visualize network of notes and save as a png at the specified directory. Can help plan future reading (i.e. to discover connections between idea clusters).

![Graph](images/graph.png)

Select option 7 to save visualization of notes graph. Enter desired filename, or press enter to use default name (graph.png).

![Graph example](images/link_graph_example.png)

Output

### Exit

![Exit](images/exit.png)

Select option 8 to exit. Automatically saves state.

## Dependencies

Key packages (see `requirements.txt` for pinned versions):
- **bm25s** — fast BM25 keyword search
- **sentence-transformers** — semantic embeddings
- **scikit-learn** — cosine similarity
- **networkx** + **matplotlib** — link graph and visualization

## Usage

```bash
# Clone the repository
git clone <repository-url>
cd zettelkasten-retriever

# Create virtual environment
python3 -m venv zettle-venv
source zettle-venv/bin/activate  # On Windows: zettle-venv\Scripts\activate

# Install dependencies from requirements.txt
pip install -r requirements.txt

# Set up embedding model (one-time, downloads ~90MB)
# predownloads and quantizes the embedding model (fp32 --> 16), for faster startup
python3 model_setup.py

# Run the application
python3 main.py
```

## Development

Built iteratively with [Claude Code](https://claude.ai/code) (sonnet 4.6).

Benefits:
- Significant time saved by generating scaffolding boilerplate code, rather than writing it manually
- Solid generated logic when prompted to complete small tasks (function or part of function, as opposed to full class or system design) 

Drawbacks:
- Some hallucinations in answers to design-related questions (i.e. "MiniLM-L12-v2 loads faster than MiniLM-L6-v2")
- Functional, but redundant or inefficient code that may lead to maintenance issues if not corrected during development

## Future work
- Menu option to add links
- Remove links leading to deleted note
- Use networkx functionality to explore knowledge graph structure (clusters, centrality, etc)
- Add assistant to answer questions, suggest links, further reading, etc
- Explore development with more recent models (i.e. Opus 4.6)

## Sources
[1] https://zettelkasten.de/introduction/
[2] https://discuss.huggingface.co/t/train-the-best-sentence-embedding-model-ever-with-1b-training-pairs/7354
[3] https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss 

