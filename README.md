# zettelkasten-retriever

Zettelkasten-inspired knowledge management + faster note-linking w/ keyword and semantic search.

![community](images/community-louvain.png)

## Features

Enter notes directory on startup (default: `../notes`)

**Add** with links, optional title (default: timestamp). Keyword search bar, plus a "Find similar" button that shows the 15 notes most similar to the draft. Select links from the results, each with link types and an optional reason ("why"). Pick existing tags or type new ones (saved as a `tags: a, b` line, lowercased).

**Search** Enter a query, and optionally filter by tags (results must have every selected tag). Results show each note's tags.
1. Keyword search (always shown): notes containing every word of the query (SQLite `LIKE`), sorted by filename.
2. Semantic search (on "Find similar"): the 5 notes most similar to the query by cosine similarity, used to train the default embedding model [2,3], vectors not normalized

**Edit** Enter a filename to edit matching notes (note body + tags + links), with the same search bar and "Find similar" button as Add.

**Inbox** Select an unconnected note to edit.

**Delete a note** Remove notes that are redundant, inaccurate, or otherwise not useful to maintain the zettelkasten. The note, its embedding, and its links are removed from the database.

**Rebuild** Syncs the database with the notes directory (for edits made outside the app). Only notes whose content changed are re-embedded.

**Storage** Notes, embeddings, and links live in a SQLite database (`retriever_state.db`), written on every add, edit, and delete. See `docs/data.md`.

**Graph visualization** (pyvis + streamlit) Shows network of notes, to help plan future reading (i.e. to discover connections between idea clusters). Select one community (Louvain) or full graph (colored by community).

Click on a node to see the zettel body + links:
![Graph example](images/see_in_graph.png)

## Demo

![add](images/add.png)

![search](images/search.png)

![webpage](images/full-graph.png)

![tag](images/tag-graph.png)

## Dependencies

Key packages (see `requirements.txt` for pinned versions):
- **bm25s** — fast BM25 keyword search
- **sentence-transformers** — semantic embeddings
- **scikit-learn** — cosine similarity
- **networkx** + **matplotlib** — link graph and visualization
- **streamlit** + **pyvis** — web UI and interactive graph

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
streamlit run app.py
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
- edit notes + links, inbox for unconnected notes, Girvan-Newman communities in graph

## Future work
- Use more networkx functionality to explore knowledge graph structure (communities + closeness centrality done)
- Add assistant to answer questions, suggest links + further reading, help clean graph (- redundant/contradictory nodes, edges)

## Sources
[1] https://zettelkasten.de/introduction/
[2] https://discuss.huggingface.co/t/train-the-best-sentence-embedding-model-ever-with-1b-training-pairs/7354
[3] https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html#multiplenegativesrankingloss 

