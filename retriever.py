"""
Hybrid Retriever for Zettelkasten note linking using BM25 and semantic search.
Uses Reciprocal Rank Fusion to merge results.
Implemented from scratch with minimal dependencies.
"""

from typing import List, Tuple, Optional, Dict
from pathlib import Path
import pickle
import logging
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import bm25s
from sentence_transformers import SentenceTransformer
import networkx as nx
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    A hybrid retriever combining BM25 keyword search and semantic search
    to find the top 5 related notes for potential linking.
    Uses Reciprocal Rank Fusion to merge rankings.
    """

    def __init__(
        self,
        notes_path: Optional[str] = None,
        model_path: str = "models/minilm-fp16",
        rrf_k: int = 60
    ):
        """
        Initialize the HybridRetriever.

        Args:
            notes_path: Path to the directory containing notes
            model_path: Path to local embedding model (default: models/minilm-fp16)
            rrf_k: Constant for Reciprocal Rank Fusion (default 60)
        """
        self.notes_path = Path(notes_path) if notes_path else None

        # Load model from local directory
        model_path_obj = Path(model_path)
        if not model_path_obj.exists():
            logger.error(f"Model not found at {model_path}")
            logger.error("Run 'python3 save.py' to set up the model first")
            raise FileNotFoundError(f"Model not found at {model_path}. Run save.py to set up.")

        logger.info(f"Loading model from {model_path}...")
        self.model = SentenceTransformer(str(model_path))
        logger.info("Model loaded")

        self.rrf_k = rrf_k

        # Core storage
        self.notes: Dict[str, str] = {}  # {path: content}
        self.note_paths: List[str] = []  # ordered list of paths
        self.embeddings: Optional[np.ndarray] = None  # semantic embeddings
        self.bm25_index = None  # BM25 index
        self.link_graph = nx.DiGraph()  # directed graph for links

    def _parse_links(self, content: str) -> List[str]:
        """
        Parse links [note_name] from content.

        Args:
            content: Note content

        Returns:
            List of linked note names
        """
        # Match [note_name]
        pattern = r'\[([^\]]+)\]'
        links = re.findall(pattern, content)
        return links

    def _update_link_graph(self, note_path: str, content: str) -> None:
        """
        Update the link graph for a note.

        Args:
            note_path: Path to the note
            content: Note content
        """
        # Add node if not exists
        if not self.link_graph.has_node(note_path):
            self.link_graph.add_node(note_path)

        # Parse links from content
        linked_names = self._parse_links(content)

        # Add edges for each link
        for linked_name in linked_names:
            # Try to find the full path for the linked note
            # Support both "note.md" and "note" formats
            if not linked_name.endswith('.md'):
                linked_name += '.md'

            # Find matching note path
            target_path = None
            for path in self.note_paths:
                if Path(path).name == linked_name:
                    target_path = path
                    break

            # Add edge if target exists
            if target_path:
                self.link_graph.add_edge(note_path, target_path)

    def add_note(self, content: str, note_path: str) -> None:
        """
        Add a single note to the retriever and update indices.

        Args:
            content: The content of the note
            note_path: Path where the note is stored
        """
        if note_path in self.notes:
            logger.warning(f"Note already exists: {note_path}")
            return

        # Add note to storage
        self.notes[note_path] = content
        self.note_paths.append(note_path)

        # Update link graph
        self._update_link_graph(note_path, content)

        # Update links from other notes that might reference this new note
        for other_path, other_content in self.notes.items():
            if other_path != note_path:
                self._update_link_graph(other_path, other_content)

        # Rebuild indices
        self._build_indices()

        logger.info(f"Added note to retriever: {Path(note_path).name}")

    def _build_indices(self) -> None:
        """Build BM25 and semantic indices."""
        if not self.notes:
            return

        corpus = [self.notes[path] for path in self.note_paths]

        # Build BM25 index
        logger.info("Building BM25 index...")
        corpus_tokens = bm25s.tokenize(corpus, stopwords="en")
        self.bm25_index = bm25s.BM25()
        self.bm25_index.index(corpus_tokens)

        # Build semantic embeddings
        logger.info("Building semantic embeddings...")
        self.embeddings = self.model.encode(
            corpus,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        logger.info("Indices built successfully")

    def _reciprocal_rank_fusion(
        self,
        rankings: List[List[str]]
    ) -> Dict[str, float]:
        """
        Merge multiple rankings using Reciprocal Rank Fusion.

        Args:
            rankings: List of ranked note paths from different retrieval methods

        Returns:
            Dictionary mapping note paths to RRF scores
        """
        rrf_scores = {}

        for ranking in rankings:
            for rank, note_path in enumerate(ranking, start=1):
                if note_path not in rrf_scores:
                    rrf_scores[note_path] = 0.0
                rrf_scores[note_path] += 1.0 / (self.rrf_k + rank)

        return rrf_scores

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        exclude_paths: Optional[List[str]] = None
    ) -> List[Tuple[str, float, str]]:
        """
        Retrieve top-k related notes using hybrid search with RRF.

        Args:
            query: Query text (content of the note to find links for)
            top_k: Number of top results to return (default 5)
            exclude_paths: List of note paths to exclude from results

        Returns:
            List of tuples: (note_path, rrf_score, note_content)
        """
        if not self.note_paths:
            return []

        exclude_paths = set(exclude_paths or [])

        # BM25 keyword search
        query_tokens = bm25s.tokenize([query], stopwords="en")
        bm25_results, _ = self.bm25_index.retrieve(
            query_tokens,
            k=len(self.note_paths)
        )

        bm25_ranking = [
            self.note_paths[idx]
            for idx in bm25_results[0]
            if self.note_paths[idx] not in exclude_paths
        ]

        # Semantic search
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]

        semantic_ranking = [
            self.note_paths[idx]
            for idx in np.argsort(similarities)[::-1]
            if self.note_paths[idx] not in exclude_paths
        ]

        # Apply Reciprocal Rank Fusion
        rrf_scores = self._reciprocal_rank_fusion([bm25_ranking, semantic_ranking])

        # Build results with content
        results = [
            (note_path, score, self.notes[note_path])
            for note_path, score in rrf_scores.items()
        ]

        # Sort by RRF score and return top-k
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def retrieve_with_rankings(
        self,
        query: str,
        top_k: int = 5,
        exclude_paths: Optional[List[str]] = None
    ) -> Dict[str, List[Tuple[str, float, str]]]:
        """
        Retrieve top-k related notes with separate BM25, semantic, and hybrid results.

        Args:
            query: Query text (content of the note to find links for)
            top_k: Number of top results to return (default 5)
            exclude_paths: List of note paths to exclude from results

        Returns:
            Dictionary with keys 'bm25', 'semantic', 'hybrid', each containing
            List of tuples: (note_path, score, note_content)
        """
        if not self.note_paths:
            return {'bm25': [], 'semantic': [], 'hybrid': []}

        exclude_paths = set(exclude_paths or [])

        # BM25 keyword search
        query_tokens = bm25s.tokenize([query], stopwords="en")
        bm25_results, bm25_scores = self.bm25_index.retrieve(
            query_tokens,
            k=len(self.note_paths)
        )

        bm25_ranking = [
            (self.note_paths[idx], bm25_scores[0][i], self.notes[self.note_paths[idx]])
            for i, idx in enumerate(bm25_results[0])
            if self.note_paths[idx] not in exclude_paths
        ][:top_k]

        # Semantic search
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]

        semantic_indices = np.argsort(similarities)[::-1]
        semantic_ranking = [
            (self.note_paths[idx], similarities[idx], self.notes[self.note_paths[idx]])
            for idx in semantic_indices
            if self.note_paths[idx] not in exclude_paths
        ][:top_k]

        # Hybrid (RRF)
        bm25_paths = [self.note_paths[idx] for idx in bm25_results[0] if self.note_paths[idx] not in exclude_paths]
        semantic_paths = [self.note_paths[idx] for idx in semantic_indices if self.note_paths[idx] not in exclude_paths]

        rrf_scores = self._reciprocal_rank_fusion([bm25_paths, semantic_paths])

        hybrid_ranking = [
            (note_path, score, self.notes[note_path])
            for note_path, score in rrf_scores.items()
        ]
        hybrid_ranking.sort(key=lambda x: x[1], reverse=True)
        hybrid_ranking = hybrid_ranking[:top_k]

        return {
            'bm25': bm25_ranking,
            'semantic': semantic_ranking,
            'hybrid': hybrid_ranking
        }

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
            List of tuples: (note_path, rrf_score, note_content)
        """
        if note_path not in self.notes:
            raise ValueError(f"Note not found: {note_path}")

        query = self.notes[note_path]
        return self.retrieve(query, top_k=top_k, exclude_paths=[note_path])

    def get_note_content(self, note_path: str) -> Optional[str]:
        """Get content of a specific note."""
        return self.notes.get(note_path)

    def save(self, filepath: str = "retriever_state.pkl") -> None:
        """
        Save the retriever state to disk.

        Args:
            filepath: Path to save the state
        """
        state = {
            'notes': self.notes,
            'note_paths': self.note_paths,
            'embeddings': self.embeddings,
            'bm25_index': self.bm25_index,
            'link_graph': self.link_graph,
            'notes_path': str(self.notes_path) if self.notes_path else None,
            'rrf_k': self.rrf_k
        }

        with open(filepath, 'wb') as f:
            pickle.dump(state, f)

        logger.info(f"Retriever state saved to {filepath}")

    def load(self, filepath: str = "retriever_state.pkl") -> None:
        """
        Load the retriever state from disk.

        Args:
            filepath: Path to load the state from
        """
        with open(filepath, 'rb') as f:
            state = pickle.load(f)

        self.notes = state['notes']
        self.note_paths = state['note_paths']
        self.embeddings = state['embeddings']
        self.bm25_index = state['bm25_index']
        self.link_graph = state.get('link_graph', nx.DiGraph())  # Handle old saves
        self.notes_path = Path(state['notes_path']) if state['notes_path'] else None
        self.rrf_k = state['rrf_k']

        logger.info(f"Retriever state loaded from {filepath}")
        logger.info(f"Loaded {len(self.notes)} notes")
        logger.info(f"Link graph: {self.link_graph.number_of_nodes()} nodes, {self.link_graph.number_of_edges()} edges")

    def delete_note(self, note_path: str) -> None:
        """
        Delete a note from the retriever and rebuild indices.

        Args:
            note_path: Path to the note to delete
        """
        if note_path not in self.notes:
            raise ValueError(f"Note not found: {note_path}")

        logger.info(f"Removing from notes storage...")
        del self.notes[note_path]

        logger.info(f"Removing from note paths...")
        self.note_paths.remove(note_path)

        logger.info(f"Removing from link graph...")
        if self.link_graph.has_node(note_path):
            self.link_graph.remove_node(note_path)

        logger.info(f"Rebuilding indices...")
        self._build_indices()

        logger.info(f"Note deleted successfully: {Path(note_path).name}")

    def rebuild_link_graph(self) -> None:
        """
        Rebuild all indices to match the notes directory on disk.
        Syncs notes, note_paths, embeddings, BM25 index, and link graph.
        """
        if not self.notes_path:
            logger.error("No notes path configured")
            return

        logger.info(f"Syncing with notes directory: {self.notes_path}")

        # Clear all data structures
        self.notes.clear()
        self.note_paths.clear()
        self.link_graph.clear()

        # Scan directory for all .md files
        for file_path in sorted(self.notes_path.rglob("*.md")):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            path_str = str(file_path)
            self.notes[path_str] = content
            self.note_paths.append(path_str)

            logger.info(f"Loaded: {file_path.name}")

        logger.info(f"Loaded {len(self.notes)} notes from disk")

        # Rebuild all indices
        logger.info("Rebuilding indices...")
        self._build_indices()

        # Rebuild link graph
        logger.info("Rebuilding link graph...")
        for note_path, content in self.notes.items():
            self._update_link_graph(note_path, content)

        logger.info(f"Rebuild complete: {len(self.notes)} notes, {self.link_graph.number_of_nodes()} nodes, {self.link_graph.number_of_edges()} links")

    def save_graph_visualization(self, filepath: str = "graph.png") -> None:
        """
        Save the link graph as a PNG image.

        Args:
            filepath: Path to save the graph image (default: graph.png)
        """
        if self.link_graph.number_of_nodes() == 0:
            logger.warning("No notes in graph to visualize")
            return

        # Create figure
        plt.figure(figsize=(12, 8))

        # Use spring layout for better visualization
        pos = nx.spring_layout(self.link_graph, k=0.5, iterations=50)

        # Draw the graph
        nx.draw_networkx_nodes(
            self.link_graph,
            pos,
            node_color='lightblue',
            node_size=500,
            alpha=0.9
        )

        nx.draw_networkx_edges(
            self.link_graph,
            pos,
            edge_color='gray',
            arrows=True,
            arrowsize=20,
            alpha=0.5
        )

        # Add labels (use filename only, not full path)
        labels = {path: Path(path).name for path in self.link_graph.nodes()}
        nx.draw_networkx_labels(
            self.link_graph,
            pos,
            labels,
            font_size=8
        )

        plt.title(f"Note Link Graph ({self.link_graph.number_of_nodes()} notes, {self.link_graph.number_of_edges()} links)")
        plt.axis('off')
        plt.tight_layout()

        # Save to file
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Graph visualization saved to {output_path}")

    def reload(self) -> None:
        """Reload notes from disk and rebuild indices."""
        self.load_notes()
