# Data

## Original implementation

All state lived in memory on `HybridRetriever` and was persisted as one pickle file (`retriever_state.pkl`).

| Attribute | Type | Holds |
|---|---|---|
| `notes` | `dict[str, str]` | note path → content (the main store) |
| `note_paths` | `list[str]` | ordered paths: position *i* = row *i* of `embeddings` and BM25 doc id *i* |
| `embeddings` | `np.ndarray` (N × 384) | sentence-transformer vectors, one row per note |
| `bm25_index` | `bm25s.BM25` | keyword index |
| `link_graph` | `networkx.DiGraph` | nodes = note paths, edges = links, each edge has a `"types"` set |
| `communities` | `dict[str, subgraph view]` or `None` | cached Girvan–Newman result, `None` = stale |

Search ran BM25 and semantic (cosine similarity) rankings over all notes and merged them with Reciprocal Rank Fusion.

### Costs

- **Every add or delete re-embedded the whole corpus.** `_build_indices` rebuilt BM25 and the embeddings together. BM25 genuinely needs a full rebuild (IDF and average document length change with every note, and `bm25s` can't update in place), but embeddings are per-note: adding one note changes no other note's vector.
- **Link resolution was a linear scan** of `note_paths` per link, and `add_note` re-parsed every note, so adding a note was roughly O(N × links × N).
- **Every save rewrote the whole pickle**, including all embeddings and the graph.
- **Pickle is fragile**: it stores `bm25s` and `networkx` objects that can fail to load after a library upgrade, a crash mid-write corrupts the file, and loading a pickle can execute code.

### First change

BM25 was commented out (search is semantic-only, and RRF over one ranking keeps its order). `add_note` encodes only the new note and appends its row, and `delete_note` removes the row with `np.delete`. Only a full rebuild from disk re-embedded everything.

## SQLite database

*Superseded by [Database as the only store](#database-as-the-only-store) below. Kept for the reasoning.*

The `.md` files remain the source of truth. SQLite replaces the pickle as the saved index. numpy (cosine similarity) and networkx (communities) still run in memory, loaded from the database at startup.

### Why SQLite

- **Atomic saves**: one transaction per save, so a crash can't corrupt state.
- **Rebuilds skip unchanged notes**: each note stores the hash of the content its embedding was computed from. A rebuild re-encodes only notes whose content hash is new. The hash must track the *embedded* content, not the current content — editing a note in the app changes its content without re-embedding, and a current-content hash would make the next rebuild skip it.
- **Keyword search without full rebuilds**: SQLite's FTS5 updates per row and has a `bm25()` ranking function (not used yet).
- **Plain data instead of pickled objects**, with no library-version or code-execution issues.
- **Queryable links**: backlinks via an index on `dst`, and link targets resolve through a filename index instead of a scan.

### Costs

- The in-memory structures stay. SQLite is a storage layer, not a replacement.
- The database can drift from the `.md` files if notes are edited outside the app, until the next rebuild.
- More code: schema, embedding ↔ bytes conversion, schema changes over time.
- Streamlit shares one retriever across threads, and SQLite connections are thread-bound by default, so `save`/`load` open a fresh connection per call.
- At hundreds to a few thousand notes, raw speed gains over pickle are small. The wins are the points above.

### Why not Neo4j

Neo4j would likely be slower here. The expensive work (embedding, cosine similarity, community detection) runs in memory either way. Neo4j is a separate JVM server: seconds to start, ~0.5–1 GB of memory, a network round trip per query, plus Docker, credentials, and backups. Its strengths — deep traversals on millions of edges, HNSW vector search at 100k+ vectors — don't apply at this scale. Its Graph Data Science library has Louvain/Leiden but (as far as we know) not Girvan–Newman. The real speedup for communities is switching Girvan–Newman (≈ O(m²n)) to `networkx.community.louvain_communities`, which needs no new database.

### Schema

```sql
CREATE TABLE notes (
    path      TEXT PRIMARY KEY,
    name      TEXT NOT NULL,   -- filename, link targets resolve through this
    content   TEXT NOT NULL,
    hash      TEXT NOT NULL,   -- sha256 of the content the embedding was computed from
    embedding BLOB NOT NULL    -- float32 bytes (384 × 4 = 1.5 KB per note)
);
CREATE INDEX notes_name ON notes(name);

CREATE TABLE links (
    src   TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
    dst   TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
    types TEXT NOT NULL,       -- JSON array, e.g. ["supports", "extends"]
    why   TEXT,                -- optional description of the link
    PRIMARY KEY (src, dst)
);
CREATE INDEX links_dst ON links(dst);

CREATE TABLE communities (
    path TEXT PRIMARY KEY REFERENCES notes(path) ON DELETE CASCADE,
    key  TEXT NOT NULL         -- community key (content of its center note)
);
```

- `name` is not unique: the same filename can exist in two folders. A link resolves to the first match.
- Links to notes that don't exist aren't stored (`dst` must be a note).
- `ON DELETE CASCADE` removes a note's links, matching `remove_node` in the graph. `PRAGMA foreign_keys = ON` is set on every connection.
- `bm25_index`, `notes_path`, and `rrf_k` are no longer persisted (BM25 is disabled, and the other two come from the constructor).

### Link types and reasons

One row per (src, dst) pair, with all of that link's types stored as a JSON array, since a note can link to the same target with several types (`supports: [a]` and `extends: [a]`).

Each link can have a **why**: a short description of why the link exists. It must live in the `.md` file, not only in the database — a rebuild re-reads everything from disk, and other editors (e.g. Obsidian) should see it. Syntax:

```
supports: [note-a] -- shows the effect holds at scale
extends: [note-b] [note-c]
```

A line with a reason holds one link, with the reason after ` -- `. Lines without a reason keep the multi-link form, so existing notes still parse. If a link's reasons conflict, the first one wins. The app writes the reason on the line for the link's first type and lists its other types on plain lines.

### Migration

None in code. On first start the database is empty. "Rebuild link graph" embeds every note once. After that `retriever_state.pkl` can be deleted.

## Database as the only store

The first SQLite version still kept everything in memory (`notes` dict, embedding matrix, networkx graph) and wrote it all back on every save. Now the database is the only copy of the state: each add, edit, or delete writes just its own rows, in one transaction.

### Code layout

| File | Role |
|---|---|
| `queries.py` | Every SQL statement, as a `queries` dict with a comment per query |
| `db.py` | Functions that run those queries (one connection per call, since Streamlit shares the app across threads), link parsing, the networkx converter, and communities |
| `retriever.py` | The embedding model: embeds notes on add/edit/rebuild and runs semantic search |
| `app.py` | The UI. Reads go to `db.py`, writes that need an embedding go through the retriever |

### Schema

```sql
CREATE TABLE notes (
    path    TEXT PRIMARY KEY,
    name    TEXT NOT NULL,     -- filename, link targets resolve through this
    content TEXT NOT NULL
);
CREATE INDEX notes_name ON notes(name);

CREATE TABLE embeddings (
    path   TEXT PRIMARY KEY REFERENCES notes(path) ON DELETE CASCADE,
    hash   TEXT NOT NULL,      -- sha256 of the content the vector was computed from
    vector BLOB NOT NULL       -- float32 bytes
);

CREATE TABLE links (
    src   TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
    dst   TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
    types TEXT NOT NULL,       -- JSON array, e.g. ["supports", "extends"]
    why   TEXT,
    PRIMARY KEY (src, dst)
);
CREATE INDEX links_dst ON links(dst);
```

The `communities` table is gone. Communities are computed when the graph page needs them.

The database stores its schema version in `PRAGMA user_version`. On startup, a database with a different version is dropped and recreated empty, and "Rebuild from notes directory" repopulates it from the `.md` files. That's safe because the database only caches what's on disk.

### Embeddings table

Zettels are short, so the note text stays in `notes`, and vectors get their own table keyed by the note's path.

- **Keyword scans stay small**: `LIKE` scans `notes` without reading past 1.5 KB vectors on every row.
- **The hash lives with the vector it describes**. A note needs re-encoding when it has no row in `embeddings`, or the row's hash doesn't match the note's current content (`LEFT JOIN`, compared in Python).
- **Deleting a note deletes its vector** (`ON DELETE CASCADE`).
- **Room for a second model later**: add a `model` column and make `(path, model)` the key.
- Semantic search loads all vectors into one numpy matrix per search. That's a few MB and milliseconds at a few thousand notes, so no vector extension is needed.
- Vectors are keyed by path, so renaming a file outside the app re-encodes it on the next rebuild.

### When notes are embedded

- **Add and edit**: the note is embedded right away (one short text, so it's fast). Edits made in the app are fully current, with no rebuild needed.
- **Rebuild**: only notes with no embedding or a stale hash are encoded. Notes deleted from disk lose their rows.

### Links

Links are written when a note is saved. `_write_links` replaces the note's outgoing links with the ones parsed from its content, resolving each `[name]` through the `notes_name` index (first path with that filename).

- **Adding a note** also re-resolves notes that already mention `[name]` (found with `instr`), so links written before the target existed start working.
- **Deleting a note** re-resolves the notes that linked to it, in case another note has the same filename.
- **Rebuild** clears all links and re-parses every note.

### Search

The **keyword search bar** is always shown on the Search, Add, and Edit pages (and the Inbox, which uses the edit form).

- The query is split into words, and a note matches when its content contains **every** word: one `content LIKE '%word%'` condition per word, joined with `AND`. `%`, `_`, and `\` in words are escaped so they match literally.
- Limits: substring matching ("cat" matches "education"), case-insensitive for ASCII letters only, and no ranking (results are sorted by filename, up to 20). FTS5 could fix all three later without changing the UI.
- `LIKE '%…%'` can't use an index, so every search scans the whole table. At a few thousand short notes that takes milliseconds.

**Semantic search runs only when "Find similar" is clicked.** Before, the Add and Edit pages ran it on every Streamlit rerun, which encoded the draft with the model on every widget interaction.

- On Search it uses the search bar text. On Add and Edit it uses the note text.
- Results are kept in session state, so they stay visible while picking links.
- BM25 and Reciprocal Rank Fusion are removed (the original code is in git history).

### networkx and communities

networkx is no longer part of the main path. It's imported only inside these `db.py` functions:

- `to_networkx(db_path)` builds a `DiGraph` from the database: nodes are note paths with a `content` attribute, edges carry `types` and `why`. Useful for inspecting the graph outside the app.
- `communities(graph)` partitions that graph and returns `{key: subgraph}`, largest first. The key is the text of the community's most central note (closeness centrality), with links removed.
- `save_graph_image(graph, filepath)` saves a PNG, also for use outside the app.

Communities use **Louvain** instead of Girvan–Newman. Girvan–Newman recomputes edge betweenness after every edge it removes (≈ O(m²n)), while Louvain is close to linear. The result is randomized, so a fixed seed keeps the partition and graph colors the same across reruns. Louvain groups notes differently from Girvan–Newman.

The Inbox used to list notes alone in their community. That's the same as notes with no links in either direction, which is now one SQL query.

## Tags

Notes can have tags, written in the `.md` file as a `tags:` line in the note's trailer (the link and tag lines after the body):

```
Body of the zettel.

tags: memory, deep learning
supports: [note-a] -- shows the effect holds at scale
extends: [note-b]
```

- Tags are comma-separated, so a tag can contain spaces.
- Tags are lowercased and whitespace is collapsed, so `Deep  Learning` and `deep learning` are the same tag.
- Only `tags:` lines in the trailer count. A `tags:` line inside the body is just text. The trailer is the run of link and tag lines at the end of the note, and a blank line or any other line ends it.
- The app writes the `tags:` line first, then the link lines.

### Schema

```sql
CREATE TABLE tags (
    path TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
    tag  TEXT NOT NULL,
    PRIMARY KEY (path, tag)
);
CREATE INDEX tags_tag ON tags(tag);
```

Tags are re-parsed from a note's content whenever it's saved, and for every note on a rebuild, the same as links. Deleting a note deletes its tags.

This is schema version 3. A version 2 database is upgraded in place: the `tags` table is created and filled from the note content already stored in `notes`, so no rebuild or re-embedding is needed. Older versions are still reset.

### In the app

- **Add, Edit, and Inbox**: a tag picker above the search panel. It offers existing tags and accepts new ones.
- **Search**: a tag filter next to the search bar. Results must have every selected tag, for keyword search (one extra `path IN (... GROUP BY path HAVING count(*) = number of tags)` condition) and for Find similar (similarity is computed for all notes, then results are limited to the tagged ones). With tags but no keywords, the keyword results list every note with those tags.
- **Search results** show each note's tags after its name.
- **Graph**: a tag filter next to the community picker shows only notes with every selected tag, within the chosen community. The caption gives the count in the full graph too, since a tag's notes can sit in other communities. Node tooltips show the note's tags.
