# zettelkasten-retriever

Zettelkasten-inspired knowledge management + faster note-linking w/ BM25, semantic, and hybrid search.

## Features

Enter notes directory on startup (default: `../notes`)

**Add** with links, optional title (default: timestamp)

**Search** Enter a query. Retrieves <= 5 notes in descending order of relevance. Shows filename, score, and note content.
Uses: 
1. BM25 keyword search: capture specific terms, accounts for saturation as well as length (less important in this context, see below). Implementation: [`bm25s` library](https://github.com/xhluca/bm25s) for speed (memory trade-off).
2. Semantic search (cosine similarity): used to train the default embedding model [2,3], vectors not normalized
3. Hybrid search: combines scores from BM25 and semantic search using Reciprocal Rank Fusion

**View** Enter filename to view a note.

**Delete a note** Remove notes that are redundant, inaccurate, or otherwise not useful to maintain the zettelkasten. When this option is selected, the indicated note is removed from memory and the dictionary of notes. BM25 index, embedding matrix, and link graph are updated accordingly.

**Save state** Dumps notes, note_paths, embeddings, bm25 index, and link graph into a pickle file for fast startup. Runs automatically when interface is exited (using the menu option or Ctrl+C, recommended to run manually in case process terminates).

**Graph visualization** (pyvis + streamlit) Shows network of notes, to help plan future reading (i.e. to discover connections between idea clusters).

Click on a node to see the zettel body + links:
![Graph example](images/see_in_graph.png)

## Demo

![webpage](images/ui.png)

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

## Background

Zettelkasten is a knowledge management system that seeks to improve on traditional note taking. In Zettelkasten, each note represents one idea. The content is up to a few sentences. It can include a reference to linked ideas (e.g. `[[Connected Note]]`) or an external source (`[Text](link)`). The resulting system focuses on connecting ideas rather than collecting and organizing them [1], which has downstream benefits such as discovering unexpected connections [1].


***Goal:*** use this connection-focused approach to note-taking with retrieval techniques to create an easy-to-use note-taking system that promotes cross-disciplinary discovery. In a Zettelkasten system with very many notes, it can be difficult to create and maintain links, especially unobvious ones. On note creation + search, this tool shows the top 5 most relevant notes according to keyword, semantic, and hybrid search.

## Development

### 2026-03
experimented with [Claude Code](https://claude.ai/code) (sonnet 4.6). Notes:

Benefits
- Significant time saved by generating scaffolding boilerplate code, rather than writing it manually (est. ~10x faster)
- Solid logic when prompted to complete small tasks 

Drawbacks
- Inaccurate responses to design-related queries (i.e. "MiniLM-L12-v2 loads faster than MiniLM-L6-v2")
- Some redundant or inefficient code

Conclusions
- manual mode, review line-by-line, manually make + document design decisions --> implementation aligned w/design goals, catch redundant/inefficient changes early
- write skeleton code, prompt agent to fill in --> clean, easier to maintain code from the start (avoid refactoring later)
- prompt agent to test manually written code ( + very effective (can skip writing unit tests) - can burn a lot of tokens, esp. if prompted to generate dummy data files in place of personal info)

### 2026-11
- CLI --> `streamlit` ui (+ more intuitive)
- static png graph vis --> `pyvis` graph (+ more interactive, readable - slow to load atm, esp w many notes + links)

## Future work
- Menu option to add links (existing notes)
- Color nodes by subject and/or search notes --> display neighborhood (more user-friendly than whole graph)
- Track unlinked notes ("inbox")
- Use networkx functionality to explore knowledge graph structure (clusters, centrality, etc)
- Add to UI? ^
- Add assistant to answer questions, suggest links + further reading, help clean graph (- redundant/contradictory nodes, edges)

## Sources
[1] https://zettelkasten.de/introduction/
[2] https://discuss.huggingface.co/t/train-the-best-sentence-embedding-model-ever-with-1b-training-pairs/7354
[3] https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss 

