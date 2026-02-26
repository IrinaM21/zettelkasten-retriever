"""
Interactive CLI for Zettelkasten note management.
"""

import logging
from retriever import HybridRetriever
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class ZettelkastenCLI:
    """Interactive CLI for Zettelkasten note management."""

    def __init__(self, notes_dir: str, state_file: str = "retriever_state.pkl"):
        self.notes_dir = Path(notes_dir)
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = state_file
        self.retriever = HybridRetriever(notes_path=str(self.notes_dir))

        # Try to load existing state
        if Path(self.state_file).exists():
            logger.info(f"Loading existing retriever state from {self.state_file}")
            self.retriever.load(self.state_file)
        else:
            logger.info("Starting with empty retriever")

    def _display_rankings(self, rankings):
        """Display BM25, semantic, and hybrid search results."""
        # Display BM25 results
        logger.info("\n" + "=" * 80)
        logger.info("BM25 KEYWORD SEARCH RESULTS")
        logger.info("=" * 80)
        if rankings['bm25']:
            for i, (path, score, content) in enumerate(rankings['bm25'], 1):
                filename = Path(path).name
                preview = content[:100].replace('\n', ' ').strip()
                if len(content) > 100:
                    preview += "..."
                logger.info(f"\n{i}. {filename}")
                logger.info(f"   Score: {score:.4f}")
                logger.info(f"   Preview: {preview}")
        else:
            logger.info("No results found")

        # Display Semantic results
        logger.info("\n" + "=" * 80)
        logger.info("SEMANTIC SEARCH RESULTS")
        logger.info("=" * 80)
        if rankings['semantic']:
            for i, (path, score, content) in enumerate(rankings['semantic'], 1):
                filename = Path(path).name
                preview = content[:100].replace('\n', ' ').strip()
                if len(content) > 100:
                    preview += "..."
                logger.info(f"\n{i}. {filename}")
                logger.info(f"   Score: {score:.4f}")
                logger.info(f"   Preview: {preview}")
        else:
            logger.info("No results found")

        # Display Hybrid results
        logger.info("\n" + "=" * 80)
        logger.info("HYBRID (RRF) RESULTS")
        logger.info("=" * 80)
        if rankings['hybrid']:
            for i, (path, score, content) in enumerate(rankings['hybrid'], 1):
                filename = Path(path).name
                preview = content[:100].replace('\n', ' ').strip()
                if len(content) > 100:
                    preview += "..."
                logger.info(f"\n{i}. {filename}")
                logger.info(f"   Score: {score:.4f}")
                logger.info(f"   Preview: {preview}")
        else:
            logger.info("No results found")

    def show_menu(self):
        """Display the main menu."""
        num_notes = len(self.retriever.notes)
        num_links = self.retriever.link_graph.number_of_edges()

        logger.info("\n" + "=" * 80)
        logger.info("ZETTELKASTEN NOTE LINKER")
        logger.info(f"Notes: {num_notes} | Links: {num_links}")
        logger.info("=" * 80)
        logger.info("1. Create new note")
        logger.info("2. Search notes")
        logger.info("3. View note")
        logger.info("4. Delete note")
        logger.info("5. Rebuild link graph")
        logger.info("6. Save state")
        logger.info("7. Save graph visualization")
        logger.info("8. Exit")
        logger.info("=" * 80)

    def create_note(self):
        """Create a new note and find related notes."""
        logger.info("\n" + "=" * 80)
        logger.info("CREATE NEW NOTE")
        logger.info("=" * 80)

        # Get note title
        title = input("Note title (or press Enter for timestamp): ").strip()
        if not title:
            title = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Get note content
        logger.info("\nEnter note content (press Ctrl+D or Ctrl+Z when done):")
        logger.info("-" * 80)

        try:
            lines = []
            while True:
                line = input()
                lines.append(line)
        except EOFError:
            pass

        content = "\n".join(lines).strip()

        if not content:
            logger.warning("No content provided, note not created")
            return

        # Prepare file path
        filename = f"{title}.md"
        note_path = self.notes_dir / filename

        # Find and display related notes (if not first note)
        if len(self.retriever.notes) > 0:
            rankings = self.retriever.retrieve_with_rankings(
                content,
                top_k=5
            )
            self._display_rankings(rankings)

            # Prompt to add links
            logger.info("\n" + "=" * 80)
            add_links = input("Add links to this note? (y/n): ").strip().lower()

            if add_links == 'y':
                logger.info("\nEnter note filenames to link (one per line, press Ctrl+D or Ctrl+Z when done):")
                logger.info("Format: [filename.md]")
                logger.info("-" * 80)

                try:
                    link_lines = []
                    while True:
                        link = input().strip()
                        if link:
                            # Ensure proper format
                            if not link.startswith('['):
                                link = '[' + link
                            if not link.endswith(']'):
                                link = link + ']'
                            link_lines.append(link)
                except EOFError:
                    pass

                if link_lines:
                    # Add links to content
                    content = content + "\n\n" + " ".join(link_lines)
                    logger.info(f"Added {len(link_lines)} link(s) to note")
        else:
            logger.info("This is your first note - no related notes to show")

        # Save to disk once (final content with links if any)
        with open(note_path, 'w', encoding='utf-8') as f:
            f.write(content)

        logger.info(f"Note saved: {note_path}")

        # Index once (final content)
        self.retriever.add_note(content, str(note_path))

    def search_notes(self):
        """Search for notes using a query."""
        if not self.retriever.notes:
            logger.warning("No notes in retriever")
            return

        logger.info("\n" + "=" * 80)
        logger.info("SEARCH NOTES")
        logger.info("=" * 80)

        query = input("Enter search query: ").strip()

        if not query:
            logger.warning("No query provided")
            return

        rankings = self.retriever.retrieve_with_rankings(query, top_k=5)
        self._display_rankings(rankings)

    def view_note(self):
        """View the content of a specific note by filename."""
        if not self.retriever.notes:
            logger.warning("No notes in retriever")
            return

        logger.info("\n" + "=" * 80)
        logger.info("VIEW NOTE")
        logger.info("=" * 80)

        filename = input("Enter note filename: ").strip()

        if not filename:
            logger.warning("No filename provided")
            return

        # Add .md extension if not present
        if not filename.endswith('.md'):
            filename += '.md'

        # Find the note
        note_path = self.notes_dir / filename
        note_path_str = str(note_path)

        if note_path_str in self.retriever.notes:
            content = self.retriever.notes[note_path_str]

            logger.info("\n" + "=" * 80)
            logger.info(f"NOTE: {filename}")
            logger.info("=" * 80)
            logger.info(content)
            logger.info("=" * 80)
        else:
            logger.warning(f"Note not found: {filename}")

    def delete_note(self):
        """Delete a note by filename."""
        if not self.retriever.notes:
            logger.warning("No notes in retriever")
            return

        logger.info("\n" + "=" * 80)
        logger.info("DELETE NOTE")
        logger.info("=" * 80)

        filename = input("Enter note filename to delete: ").strip()

        if not filename:
            logger.warning("No filename provided")
            return

        # Add .md extension if not present
        if not filename.endswith('.md'):
            filename += '.md'

        # Construct note path
        note_path_str = str(self.notes_dir / filename)

        if note_path_str not in self.retriever.notes:
            logger.warning(f"Note not found: {filename}")
            return

        # Confirm deletion
        confirm = input(f"Are you sure you want to delete '{filename}'? (y/n): ").strip().lower()

        if confirm != 'y':
            logger.info("Deletion cancelled")
            return

        # Delete from retriever (memory)
        self.retriever.delete_note(note_path_str)

        # Delete file from disk
        Path(note_path_str).unlink()
        logger.info("File deleted from disk")

    def rebuild_graph(self):
        """Rebuild the link graph from all notes."""
        self.retriever.rebuild_link_graph()

    def save_state(self):
        """Save the retriever state to disk."""
        self.retriever.save(self.state_file)
        logger.info("State saved successfully")

    def save_graph(self):
        """Save the link graph visualization."""
        if self.retriever.link_graph.number_of_nodes() == 0:
            logger.warning("No notes in graph yet")
            return

        filepath = input("Save graph as (default: graph.png): ").strip()
        if not filepath:
            filepath = "graph.png"

        self.retriever.save_graph_visualization(filepath)

    def run(self):
        """Run the interactive CLI."""
        logger.info(f"Notes directory: {self.notes_dir}")
        logger.info(f"State file: {self.state_file}")

        while True:
            self.show_menu()

            try:
                choice = input("\nSelect option: ").strip()

                if choice == '1':
                    self.create_note()
                elif choice == '2':
                    self.search_notes()
                elif choice == '3':
                    self.view_note()
                elif choice == '4':
                    self.delete_note()
                elif choice == '5':
                    self.rebuild_graph()
                elif choice == '6':
                    self.save_state()
                elif choice == '7':
                    self.save_graph()
                elif choice == '8':
                    logger.info("Saving state before exit...")
                    self.save_state()
                    logger.info("Goodbye!")
                    break
                else:
                    logger.warning("Invalid option, please try again")

            except KeyboardInterrupt:
                logger.info("\n")
                logger.info("Saving state before exit...")
                self.save_state()
                logger.info("Goodbye!")
                break
            except Exception as e:
                logger.error(f"Error: {e}")
