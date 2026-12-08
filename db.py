"""
SQLite storage for notes, embeddings, and links (see docs/data.md).
All SQL lives in queries.py.

The database is the only copy of the app's state; the .md files are the source of
truth it is synced from. Every function opens its own connection, since Streamlit
shares the app across threads and SQLite connections are thread-bound by default.

networkx is only used by to_networkx(), communities(), and save_graph_image(), for
the graph page and for inspecting the graph outside the app.
"""
from pathlib import Path
from contextlib import contextmanager
import hashlib
import json
import re
import sqlite3

import numpy as np

from queries import queries

# Link types; the first is the default for untyped links
LINK_TYPES = ["relates", "supports", "contradicts", "extends", "example-of",
              "refines", "questions", "references"]
LINK_TOKEN = re.compile(r'\[([^\]]+)\]')  # [note_name]
LINK_LINE = re.compile(r'^\s*([\w-]+):\s*((?:\[[^\]]+\]\s*)+)$')  # type: [a] [b]
LINK_WHY_LINE = re.compile(r'^\s*([\w-]+):\s*\[([^\]]+)\]\s+--\s+(.*\S)\s*$')  # type: [a] -- why
UNTYPED_LINK_LINE = re.compile(r'^\s*(\[[^\]]+\]\s*)+$')  # [a] [b]
TAG_LINE = re.compile(r'^\s*tags:\s*(.*?)\s*$', re.IGNORECASE)  # tags: a, b

# Bump when the schema changes. init() upgrades version 2 (adds tags) and resets
# anything else older (rebuild repopulates it)
SCHEMA_VERSION = 3


def content_hash(content):
    """sha256 of note content; an embedding is current if its hash matches."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _to_blob(vector):
    """Embedding vector as float32 bytes."""
    return np.asarray(vector, dtype=np.float32).tobytes()


@contextmanager
def _connect(db_path):
    """Connection with foreign keys on; commits on success, rolls back on error, always closes."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(queries["foreign_keys_on"])
        with conn:
            yield conn
    finally:
        conn.close()


def init(db_path):
    """
    Create the schema, or upgrade an older one.

    Version 2 gets the tags table, filled from the stored note content (no
    rebuild or re-embedding needed). Anything else older is reset, and
    rebuild repopulates it from disk.
    """
    conn = sqlite3.connect(db_path)
    try:
        version = conn.execute(queries["get_version"]).fetchone()[0]
        if version == SCHEMA_VERSION:
            return
        if version == 2:
            conn.executescript(queries["schema_tags"])
            for path, content in conn.execute(queries["all_notes"]).fetchall():
                _write_tags(conn, path, content)
        else:
            conn.executescript(queries["drop_all"])
            conn.executescript(queries["schema"])
            conn.executescript(queries["schema_tags"])
        conn.execute(queries["set_version"].format(version=SCHEMA_VERSION))
        conn.commit()
    finally:
        conn.close()


# --- Links -------------------------------------------------------------------

def parse_links(content):
    """
    Parse links [note_name] from content, with their link types and reasons.

    A line "type: [a] -- why" with a type from LINK_TYPES gives one link with
    that type and reason. A line "type: [a] [b]" gives its links that type.
    Every other [note_name] gets the default type (LINK_TYPES[0]).

    Returns:
        List of (linked note name, link type, why) triples; why is "" if none
    """
    links = []
    for line in content.split("\n"):
        why_match = LINK_WHY_LINE.match(line)
        if why_match and why_match.group(1) in LINK_TYPES:
            links.append((why_match.group(2), why_match.group(1), why_match.group(3)))
            continue
        match = LINK_LINE.match(line)
        if match and match.group(1) in LINK_TYPES:
            link_type, line = match.group(1), match.group(2)
        else:
            link_type = LINK_TYPES[0]
        links += [(name, link_type, "") for name in LINK_TOKEN.findall(line)]
    return links


def is_link_line(line):
    """True for "type: [a] -- why", "type: [a] [b]" (type from LINK_TYPES), and "[a] [b]" lines."""
    for pattern in (LINK_WHY_LINE, LINK_LINE):
        match = pattern.match(line)
        if match and match.group(1) in LINK_TYPES:
            return True
    return bool(UNTYPED_LINK_LINE.match(line))


def normalize_tag(tag):
    """Lowercase, trimmed, single-spaced tag ("" if blank)."""
    return " ".join(tag.lower().split())


def split_tags(text):
    """Comma-separated tags as a list of normalized tags, without blanks."""
    return [tag for tag in (normalize_tag(part) for part in text.split(",")) if tag]


def parse_tags(content):
    """
    Tags from "tags: a, b" lines in the note's trailer: the link and tag lines at
    the end, after the body. A "tags:" line in the body is just text.

    Returns:
        Sorted list of lowercased tags
    """
    tags = set()
    for line in reversed(content.rstrip().split("\n")):
        match = TAG_LINE.match(line)
        if match:
            tags.update(split_tags(match.group(1)))
        elif not is_link_line(line):
            break
    return sorted(tags)


def strip_links(content):
    """Note content without "type: [a] -- why" lines, "tags:" lines, and [links]."""
    body = "\n".join(
        line for line in content.split("\n")
        if not LINK_WHY_LINE.match(line) and not TAG_LINE.match(line)
    )
    return re.sub(r'\[[^\]]+\]', '', body).strip()


def _write_tags(conn, path, content):
    """Replace a note's tags with the ones parsed from its content."""
    conn.execute(queries["delete_tags_of"], (path,))
    conn.executemany(queries["insert_tag"], [(path, tag) for tag in parse_tags(content)])


def _write_links(conn, src, content):
    """Replace src's outgoing links with the ones parsed from its content."""
    conn.execute(queries["delete_links_from"], (src,))
    links = {}
    for name, link_type, why in parse_links(content):
        # Support both "note.md" and "note" formats
        if not name.endswith(".md"):
            name += ".md"
        row = conn.execute(queries["resolve_name"], (name,)).fetchone()
        if row is None:
            continue
        # One link per target: every type, and the first reason
        link = links.setdefault(row[0], {"types": [], "why": ""})
        if link_type not in link["types"]:
            link["types"].append(link_type)
        if why and not link["why"]:
            link["why"] = why
    conn.executemany(
        queries["insert_link"],
        [(src, dst, json.dumps(link["types"]), link["why"] or None) for dst, link in links.items()],
    )


def _relink_mentions(conn, path):
    """Re-resolve links in notes that mention this note's name (e.g. after it was added)."""
    name = Path(path).name
    stem = name[:-3] if name.endswith(".md") else name
    for src, content in conn.execute(queries["mentions"], (path, f"[{stem}]", f"[{name}]")).fetchall():
        _write_links(conn, src, content)


# --- Writes ------------------------------------------------------------------

def save_note(db_path, path, content, hash, vector):
    """Add or update a note with its embedding and tags, and resolve links to and from it."""
    with _connect(db_path) as conn:
        conn.execute(queries["upsert_note"], (path, Path(path).name, content))
        conn.execute(queries["upsert_embedding"], (path, hash, _to_blob(vector)))
        _write_tags(conn, path, content)
        _write_links(conn, path, content)
        _relink_mentions(conn, path)


def delete_note(db_path, path):
    """Delete a note; its embedding and links go with it (ON DELETE CASCADE)."""
    with _connect(db_path) as conn:
        sources = [src for (src,) in conn.execute(queries["linked_from"], (path, path))]
        conn.execute(queries["delete_note"], (path,))
        # Links to this note may now resolve to another note with the same filename
        for src in sources:
            (content,) = conn.execute(queries["get_note"], (src,)).fetchone()
            _write_links(conn, src, content)


def sync(db_path, files):
    """
    Make the notes table match files ({path: content}, e.g. read from disk) and
    re-parse every link and tag. Notes not in files are deleted with their
    embeddings; use needs_embedding() to find notes to (re-)encode.
    """
    with _connect(db_path) as conn:
        existing = {path for (path,) in conn.execute(queries["all_paths"])}
        conn.executemany(queries["delete_note"], [(path,) for path in existing - set(files)])
        conn.executemany(
            queries["upsert_note"],
            [(path, Path(path).name, content) for path, content in files.items()],
        )
        conn.execute(queries["delete_all_links"])
        conn.execute(queries["delete_all_tags"])
        for path, content in files.items():
            _write_links(conn, path, content)
            _write_tags(conn, path, content)


def put_embeddings(db_path, rows):
    """Store embeddings; rows are (path, hash, vector)."""
    with _connect(db_path) as conn:
        conn.executemany(
            queries["upsert_embedding"],
            [(path, hash, _to_blob(vector)) for path, hash, vector in rows],
        )


# --- Reads -------------------------------------------------------------------

def counts(db_path):
    """(number of notes, number of links)."""
    with _connect(db_path) as conn:
        (notes,) = conn.execute(queries["count_notes"]).fetchone()
        (links,) = conn.execute(queries["count_links"]).fetchone()
    return notes, links


def get_note(db_path, path):
    """Content of a note, or None if it doesn't exist."""
    with _connect(db_path) as conn:
        row = conn.execute(queries["get_note"], (path,)).fetchone()
    return row[0] if row else None


def get_notes(db_path, paths):
    """{path: content} for the given paths."""
    paths = list(paths)
    if not paths:
        return {}
    sql = queries["get_notes"].format(placeholders=", ".join("?" * len(paths)))
    with _connect(db_path) as conn:
        return dict(conn.execute(sql, paths).fetchall())


def note_paths(db_path):
    """All note paths, sorted by filename."""
    with _connect(db_path) as conn:
        return [path for (path,) in conn.execute(queries["paths_by_name"])]


def find_by_name(db_path, text):
    """Paths of notes whose filename contains text (case-sensitive), sorted by filename."""
    with _connect(db_path) as conn:
        return [path for (path,) in conn.execute(queries["find_by_name"], (text,))]


def unlinked_notes(db_path):
    """Paths of notes with no links in either direction, sorted by filename."""
    with _connect(db_path) as conn:
        return [path for (path,) in conn.execute(queries["unlinked_notes"])]


def _escape_like(text):
    """Escape LIKE wildcards so they match literally (queries use ESCAPE '\\')."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def keyword_search(db_path, query, limit=20, tags=None):
    """
    Notes whose content contains every word of the query, as substrings, and
    that have every one of the given tags.

    Case-insensitive for ASCII only (SQLite LIKE). Unranked; sorted by filename.
    With tags but no words, returns the notes with those tags.

    Returns:
        List of (path, content), at most limit
    """
    words = query.split()
    tags = list(tags or [])
    if not words and not tags:
        return []
    conditions = [queries["keyword_condition"]] * len(words)
    params = [f"%{_escape_like(word)}%" for word in words]
    if tags:
        conditions.append(queries["tag_condition"].format(placeholders=", ".join("?" * len(tags))))
        params += tags + [len(tags)]
    sql = queries["keyword_search"].format(conditions=" AND ".join(conditions))
    with _connect(db_path) as conn:
        return conn.execute(sql, params + [limit]).fetchall()


def all_tags(db_path):
    """Every tag with its number of notes, as (tag, count), sorted by tag."""
    with _connect(db_path) as conn:
        return conn.execute(queries["all_tags"]).fetchall()


def tags_of(db_path, paths):
    """{path: [tags]} for the given paths (notes without tags are left out)."""
    paths = list(paths)
    if not paths:
        return {}
    sql = queries["tags_of_notes"].format(placeholders=", ".join("?" * len(paths)))
    result = {}
    with _connect(db_path) as conn:
        for path, tag in conn.execute(sql, paths):
            result.setdefault(path, []).append(tag)
    return result


def paths_with_tags(db_path, tags):
    """Set of paths of notes having every one of the given tags."""
    tags = list(tags)
    sql = queries["paths_with_tags"].format(placeholders=", ".join("?" * len(tags)))
    with _connect(db_path) as conn:
        return {path for (path,) in conn.execute(sql, tags + [len(tags)])}


def needs_embedding(db_path):
    """Notes with no embedding or one computed from different content, as (path, content)."""
    with _connect(db_path) as conn:
        rows = conn.execute(queries["embedding_hashes"]).fetchall()
    return [(path, content) for path, content, hash in rows if hash != content_hash(content)]


def load_embeddings(db_path):
    """(paths, matrix) with row i the embedding of paths[i]; ([], None) if there are none."""
    with _connect(db_path) as conn:
        rows = conn.execute(queries["all_embeddings"]).fetchall()
    if not rows:
        return [], None
    return [path for path, _ in rows], np.vstack([np.frombuffer(vector, dtype=np.float32) for _, vector in rows])


# --- networkx (graph page and inspection) ------------------------------------

def to_networkx(db_path):
    """
    Build a networkx DiGraph from the database.

    Nodes are note paths with "content" and "tags" (sorted list) attributes; edges
    are links with "types" (list) and "why" ("" if none) attributes.
    """
    import networkx as nx

    with _connect(db_path) as conn:
        notes = conn.execute(queries["all_notes"]).fetchall()
        links = conn.execute(queries["all_links"]).fetchall()
        tag_rows = conn.execute(queries["all_note_tags"]).fetchall()

    tags = {}
    for path, tag in tag_rows:
        tags.setdefault(path, []).append(tag)

    graph = nx.DiGraph()
    graph.add_nodes_from(
        (path, {"content": content, "tags": tags.get(path, [])}) for path, content in notes
    )
    graph.add_edges_from(
        (src, dst, {"types": json.loads(types), "why": why or ""}) for src, dst, types, why in links
    )
    return graph


def communities(graph, seed=0):
    """
    Partition a graph from to_networkx() into communities with Louvain.

    Runs on an undirected copy, since link direction doesn't matter for grouping.
    The fixed seed keeps the partition (and graph colors) stable across reruns.

    Returns:
        {key: subgraph view of graph}, one per community, largest first. The key is
        the content (links removed) of the community's note with the highest
        closeness centrality, plus the filename if that text is empty or taken.
        Empty dict if the graph has no nodes.
    """
    import networkx as nx

    undirected = graph.to_undirected()
    if undirected.number_of_nodes() == 0:
        return {}

    result = {}
    parts = nx.community.louvain_communities(undirected, seed=seed)
    for community in sorted(parts, key=len, reverse=True):
        closeness = nx.closeness_centrality(undirected.subgraph(community))
        center = max(closeness, key=closeness.get)
        key = strip_links(graph.nodes[center].get("content", ""))
        if not key or key in result:
            key = f"{key} ({Path(center).name})".strip()
        result[key] = graph.subgraph(community)
    return result


def save_graph_image(graph, filepath="graph.png"):
    """Save a graph from to_networkx() as a PNG image (for inspection outside the app)."""
    import networkx as nx
    import matplotlib.pyplot as plt

    if graph.number_of_nodes() == 0:
        return

    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(graph, k=0.5, iterations=50)
    nx.draw_networkx_nodes(graph, pos, node_color='lightblue', node_size=500, alpha=0.9)
    nx.draw_networkx_edges(graph, pos, edge_color='gray', arrows=True, arrowsize=20, alpha=0.5)
    nx.draw_networkx_labels(graph, pos, {path: Path(path).name for path in graph.nodes()}, font_size=8)
    plt.title(f"Note Link Graph ({graph.number_of_nodes()} notes, {graph.number_of_edges()} links)")
    plt.axis('off')
    plt.tight_layout()

    output_path = Path(filepath)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
    plt.close()
