# --------------------------------------------------------------------------
#### SQL queries used by db.py (SQLite: ? placeholders) ####
# --------------------------------------------------------------------------
queries = {}

# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------

# Notes: the text of each .md file. name = filename; link targets resolve through it
# (not unique: the same filename can exist in two folders)
# Embeddings: one vector (float32 bytes) per note; hash = sha256 of the content it was
# computed from, so a rebuild only re-encodes notes whose content changed
# Links: one row per (src, dst); types = JSON array, why = optional description
queries["schema"] = """
CREATE TABLE notes (
    path    TEXT PRIMARY KEY,
    name    TEXT NOT NULL,
    content TEXT NOT NULL
);
CREATE INDEX notes_name ON notes(name);

CREATE TABLE embeddings (
    path   TEXT PRIMARY KEY REFERENCES notes(path) ON DELETE CASCADE,
    hash   TEXT NOT NULL,
    vector BLOB NOT NULL
);

CREATE TABLE links (
    src   TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
    dst   TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
    types TEXT NOT NULL,
    why   TEXT,
    PRIMARY KEY (src, dst)
);
CREATE INDEX links_dst ON links(dst);
"""

# Tags: one row per (note, tag), lowercased. Added in schema version 3, so it's
# separate from queries["schema"]: version 2 databases get just this table added
queries["schema_tags"] = """
CREATE TABLE tags (
    path TEXT NOT NULL REFERENCES notes(path) ON DELETE CASCADE,
    tag  TEXT NOT NULL,
    PRIMARY KEY (path, tag)
);
CREATE INDEX tags_tag ON tags(tag);
"""

# Drop every table (including the old communities table), for resetting an older schema
queries["drop_all"] = """
DROP TABLE IF EXISTS tags;
DROP TABLE IF EXISTS communities;
DROP TABLE IF EXISTS links;
DROP TABLE IF EXISTS embeddings;
DROP TABLE IF EXISTS notes;
"""

# Schema version stored in the database file; db.SCHEMA_VERSION is formatted in
# (PRAGMA can't take ? parameters)
queries["get_version"] = "PRAGMA user_version;"
queries["set_version"] = "PRAGMA user_version = {version};"

# Off by default in SQLite; needed on every connection for ON DELETE CASCADE
queries["foreign_keys_on"] = "PRAGMA foreign_keys = ON;"

# --------------------------------------------------------------------------
# Notes
# --------------------------------------------------------------------------

# Add a note, or update its content if the path exists
queries["upsert_note"] = """
INSERT INTO notes (path, name, content) VALUES (?, ?, ?)
ON CONFLICT(path) DO UPDATE SET content = excluded.content;
"""

# Delete a note; its embedding and links go with it (ON DELETE CASCADE)
queries["delete_note"] = "DELETE FROM notes WHERE path = ?;"

# Content of one note
queries["get_note"] = "SELECT content FROM notes WHERE path = ?;"

# Path and content of several notes; {placeholders} = one ? per path
queries["get_notes"] = "SELECT path, content FROM notes WHERE path IN ({placeholders});"

# Every note path (for syncing with disk)
queries["all_paths"] = "SELECT path FROM notes;"

# Every note path, by filename (for selectboxes)
queries["paths_by_name"] = "SELECT path FROM notes ORDER BY name, path;"

# Notes whose filename contains the text (case-sensitive, like Python's "in")
queries["find_by_name"] = "SELECT path FROM notes WHERE instr(name, ?) > 0 ORDER BY name, path;"

# First note with this filename, to resolve a [link]. ORDER BY path so the choice is
# stable when the same filename exists in two folders
queries["resolve_name"] = "SELECT path FROM notes WHERE name = ? ORDER BY path LIMIT 1;"

# Notes (other than the given one) whose content mentions [stem] or [name.md];
# their links are re-resolved when that note is added
queries["mentions"] = """
SELECT path, content FROM notes
WHERE path != ? AND (instr(content, ?) > 0 OR instr(content, ?) > 0);
"""

# Notes with no links in either direction (Inbox page)
queries["unlinked_notes"] = """
SELECT path FROM notes
WHERE path NOT IN (SELECT src FROM links) AND path NOT IN (SELECT dst FROM links)
ORDER BY name, path;
"""

# Keyword search: notes containing every word of the query as a substring.
# {conditions} = "content LIKE ? ESCAPE '\'" once per word, joined with AND.
# LIKE is case-insensitive for ASCII only; results are unranked, by filename
queries["keyword_search"] = "SELECT path, content FROM notes WHERE {conditions} ORDER BY name, path LIMIT ?;"
queries["keyword_condition"] = "content LIKE ? ESCAPE '\\'"

# Tag filter for keyword search: notes having every selected tag.
# {placeholders} = one ? per tag, then ? = the number of tags
queries["tag_condition"] = (
    "path IN (SELECT path FROM tags WHERE tag IN ({placeholders}) GROUP BY path HAVING count(*) = ?)"
)

# Number of notes / links (header caption)
queries["count_notes"] = "SELECT count(*) FROM notes;"
queries["count_links"] = "SELECT count(*) FROM links;"

# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------

# Add or replace a note's embedding
queries["upsert_embedding"] = """
INSERT INTO embeddings (path, hash, vector) VALUES (?, ?, ?)
ON CONFLICT(path) DO UPDATE SET hash = excluded.hash, vector = excluded.vector;
"""

# Every note with its embedding hash (NULL if not embedded yet); notes whose hash
# doesn't match their content need re-encoding
queries["embedding_hashes"] = """
SELECT n.path, n.content, e.hash
FROM notes n LEFT JOIN embeddings e ON e.path = n.path;
"""

# Every embedding, for semantic search
queries["all_embeddings"] = "SELECT path, vector FROM embeddings ORDER BY path;"

# --------------------------------------------------------------------------
# Links
# --------------------------------------------------------------------------

# Add a link (types as a JSON array)
queries["insert_link"] = "INSERT INTO links (src, dst, types, why) VALUES (?, ?, ?, ?);"

# Remove a note's outgoing links, before re-parsing its content
queries["delete_links_from"] = "DELETE FROM links WHERE src = ?;"

# Remove every link, before re-parsing all notes on a rebuild
queries["delete_all_links"] = "DELETE FROM links;"

# Notes (other than itself) linking to a note; re-resolved when it's deleted
queries["linked_from"] = "SELECT src FROM links WHERE dst = ? AND src != ?;"

# Every link (for building the networkx graph)
queries["all_links"] = "SELECT src, dst, types, why FROM links;"

# Every note with content (for building the networkx graph, and filling in tags)
queries["all_notes"] = "SELECT path, content FROM notes;"

# --------------------------------------------------------------------------
# Tags
# --------------------------------------------------------------------------

# Add a tag to a note (IGNORE: the same tag twice is a no-op)
queries["insert_tag"] = "INSERT OR IGNORE INTO tags (path, tag) VALUES (?, ?);"

# Remove a note's tags, before re-parsing its content
queries["delete_tags_of"] = "DELETE FROM tags WHERE path = ?;"

# Remove every tag, before re-parsing all notes on a rebuild
queries["delete_all_tags"] = "DELETE FROM tags;"

# Every tag with how many notes have it (tag pickers)
queries["all_tags"] = "SELECT tag, count(*) FROM tags GROUP BY tag ORDER BY tag;"

# Tags of several notes (search results); {placeholders} = one ? per path
queries["tags_of_notes"] = "SELECT path, tag FROM tags WHERE path IN ({placeholders}) ORDER BY tag;"

# Every (note, tag) pair (for building the networkx graph)
queries["all_note_tags"] = "SELECT path, tag FROM tags ORDER BY tag;"

# Notes having every selected tag (semantic search filter);
# {placeholders} = one ? per tag, then ? = the number of tags
queries["paths_with_tags"] = (
    "SELECT path FROM tags WHERE tag IN ({placeholders}) GROUP BY path HAVING count(*) = ?;"
)
