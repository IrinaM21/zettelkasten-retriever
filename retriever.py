from typing import List, Tuple, Optional, Dict, Set # for type hints (to catch bugs and improve readability)
from pathlib import Path
import logging
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

import db

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Embedding model + semantic search over notes stored in SQLite (see db.py).

    Keyword search and all other reads are in db.py; this class handles the
    writes that need an embedding (add, edit, rebuild) and semantic search.
    """

    def __init__(
        self,
        notes_path: Optional[str] = None,
        model_path: str = "models/minilm-fp16",
        db_path="retriever_state.db",
    ):
        """
        Initialize the HybridRetriever.

        Args:
            notes_path: Path to the directory containing notes
            model_path: Path to local embedding model (default: models/minilm-fp16)
            db_path: Path to the SQLite database (created if missing)
        """
        self.notes_path = Path(notes_path) if notes_path else None
        self.db_path = db_path
        db.init(db_path)

        # Load model from local directory
        model_path_obj = Path(model_path)
        if not model_path_obj.exists():
            logger.error(f"Model not found at {model_path}")
            raise FileNotFoundError(f"Model not found at {model_path}. Run save.py to set up.")

        logger.info(f"Loading model from {model_path}...")
        self.model = SentenceTransformer(str(model_path))
        logger.info("Model loaded")

    def save_note(self, note_path, content):
        """
        Add or update a note: store it, embed it, and resolve its links.

        Args:
            note_path: Path where the note is stored
            content: The content of the note
        """
        vector = self.model.encode([content], convert_to_numpy=True)[0]
        db.save_note(self.db_path, note_path, content, db.content_hash(content), vector)
        logger.info(f"Saved note: {Path(note_path).name}")

    def delete_note(self, note_path: str) -> None:
        """
        Delete a note with its embedding and links.

        Args:
            note_path: Path to the note to delete
        """
        db.delete_note(self.db_path, note_path)
        logger.info(f"Note deleted: {Path(note_path).name}")

    def semantic_search(self, query, top_k=5, exclude_paths=None, only_paths=None):
        """
        Find the notes most similar to the query by cosine similarity.

        Args:
            query: Query text (e.g. the content of the note to find links for)
            top_k: Number of results to return
            exclude_paths: Note paths to leave out of the results
            only_paths: If given, only these note paths can be results (e.g. a tag filter)

        Returns:
            List of tuples: (note_path, similarity, note_content)
        """
        paths, embeddings = db.load_embeddings(self.db_path)
        if embeddings is None:
            return []

        query_embedding = self.model.encode([query], convert_to_numpy=True)
        similarities = cosine_similarity(query_embedding, embeddings)[0]

        exclude = set(exclude_paths or [])
        ranked = [
            (paths[idx], float(similarities[idx]))
            for idx in np.argsort(similarities)[::-1]
            if paths[idx] not in exclude and (only_paths is None or paths[idx] in only_paths)
        ][:top_k]

        contents = db.get_notes(self.db_path, [path for path, _ in ranked])
        return [(path, score, contents[path]) for path, score in ranked]

    def find_related_notes(
        self,
        note_path: str,
        top_k: int = 5
    ) -> List[Tuple[str, float, str]]:
        """
        Find related notes for a given note (for potential linking).

        Args:
            note_path: Path to the source note
            top_k: Number of related notes to return (default 5)

        Returns:
            List of tuples: (note_path, similarity, note_content)
        """
        content = db.get_note(self.db_path, note_path)
        if content is None:
            raise ValueError(f"Note not found: {note_path}")
        return self.semantic_search(content, top_k=top_k, exclude_paths=[note_path])

    def rebuild_link_graph(self) -> None:
        """
        Sync the database with the notes directory on disk.

        Notes, links, and embeddings are updated; only notes whose content changed
        since they were last embedded are re-encoded.
        """
        if not self.notes_path:
            logger.error("No notes path configured")
            return

        logger.info(f"Syncing with notes directory: {self.notes_path}")
        files = {
            str(file_path): file_path.read_text(encoding="utf-8")
            for file_path in sorted(self.notes_path.rglob("*.md"))
        }
        db.sync(self.db_path, files)

        stale = db.needs_embedding(self.db_path)
        logger.info(f"Encoding {len(stale)} of {len(files)} notes (others unchanged)...")
        if stale:
            vectors = self.model.encode(
                [content for _, content in stale],
                convert_to_numpy=True,
                show_progress_bar=True
            )
            db.put_embeddings(
                self.db_path,
                [(path, db.content_hash(content), vector) for (path, content), vector in zip(stale, vectors)],
            )

        notes, links = db.counts(self.db_path)
        logger.info(f"Rebuild complete: {notes} notes, {links} links")
