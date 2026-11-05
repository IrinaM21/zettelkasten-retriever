import logging
from retriever import HybridRetriever
from pathlib import Path
from datetime import datetime

import streamlit as st
from pyvis.network import Network

logger = logging.getLogger(__name__)


class App:
    """Streamlit app for Zettelkasten note management."""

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

    def suggest_links(self, rankings):
        """Display BM25, semantic, and hybrid search results."""
        tabs = st.tabs(["Hybrid (RRF)", "BM25", "Semantic"])
        for tab, key in zip(tabs, ['hybrid', 'bm25', 'semantic']):
            with tab:
                if not rankings[key]:
                    st.write("No results found")
                for i, (path, score, content) in enumerate(rankings[key], 1):
                    with st.expander(f"{i}. {Path(path).name} ({score:.4f})"):
                        st.markdown(content)

    def show_menu(self):
        """Display the main menu and return the selected option."""
        st.header("Options:")
        choice = st.selectbox(
            "Select option",
            [
                "Create new note",
                "Search notes",
                "View note",
                "Delete note",
                "Rebuild link graph",
                "Save state",
                "Save graph visualization",
                "Exit",
            ],
        )
        return choice

    def create_note(self):
        """Create a new note and find related notes."""
        st.subheader("Add note")
        title = st.text_input("Note title (leave blank for timestamp)").strip()
        content = st.text_area("Your zettel here", height=250).strip()

        # Find related notes (if not first note) and let the user pick links
        links = []
        if content and self.retriever.notes:
            rankings = self.retriever.retrieve_with_rankings(content, top_k=5)
            self.suggest_links(rankings)
            candidates = {Path(path).name for results in rankings.values() for path, _, _ in results}
            links = st.multiselect("Add links to this note", sorted(candidates))
        elif content:
            st.info("This is your first note - no related notes to show")

        if st.button("Save note", disabled=not content):
            if not title:
                title = datetime.now().strftime("%Y%m%d_%H%M%S")
            note_path = self.notes_dir / f"{title}.md"

            if note_path.exists():
                st.error(f"A note named {note_path.name} already exists")
                return

            if links:
                content = content + "\n\n" + " ".join(f"[{name}]" for name in links)

            with open(note_path, 'w', encoding='utf-8') as f:
                f.write(content)

            self.retriever.add_note(content, str(note_path))
            self.retriever.save(self.state_file)
            st.success(f"Note saved: {note_path}")

    def show_graph(self):
        """Display the link graph as an interactive network."""
        nt = Network(height="1000px", width="100%", bgcolor="#222222", font_color="white")

        # Show note content as the hover tooltip
        for node in self.retriever.link_graph.nodes():
            nt.add_node(node, label=Path(node).name, title=self.retriever.get_note_content(node))

        for source, target in self.retriever.link_graph.edges():
            nt.add_edge(source, target)

        st.iframe(nt.generate_html(notebook=False), height=720)

    def search_notes(self):
        """Search for notes using a query."""
        if not self.retriever.notes:
            st.warning("No notes in retriever")
            return

        query = st.text_input("Search query").strip()
        if query:
            self.suggest_links(self.retriever.retrieve_with_rankings(query, top_k=5))

    def view_note(self):
        """View the content of notes whose filename matches the input."""
        if not self.retriever.notes:
            st.warning("No notes in retriever")
            return

        query = st.text_input("Filename").strip()
        if not query:
            return

        matches = [path for path in self.retriever.note_paths if query in Path(path).name]
        if not matches:
            st.warning(f"No notes matching: {query}")
        for path in matches:
            st.markdown(f"**{Path(path).name}**")
            st.markdown(self.retriever.get_note_content(path))

    def delete_note(self):
        """Delete a note by filename."""
        if not self.retriever.notes:
            st.warning("No notes in retriever")
            return

        note_path = st.selectbox(
            "Note to delete",
            sorted(self.retriever.note_paths, key=lambda path: Path(path).name),
            format_func=lambda path: Path(path).name,
        )

        # Keyed by path so switching notes resets the confirmation
        confirm = st.checkbox(f"Yes, delete {Path(note_path).name}", key=f"confirm_delete_{note_path}")

        if st.button("Delete note", disabled=not confirm):
            self.retriever.delete_note(note_path)
            Path(note_path).unlink(missing_ok=True)
            self.retriever.save(self.state_file)
            st.success(f"Deleted {Path(note_path).name}")

    def rebuild_graph(self):
        """Rebuild the link graph from all notes."""
        if st.button("Rebuild link graph"):
            self.retriever.rebuild_link_graph()
            self.retriever.save(self.state_file)
            st.success(
                f"Rebuilt: {len(self.retriever.notes)} notes, "
                f"{self.retriever.link_graph.number_of_edges()} links"
            )

    def save_state(self):
        """Save the retriever state to disk."""
        if st.button("Save state"):
            self.retriever.save(self.state_file)
            st.success("State saved successfully")

    def save_graph(self):
        """Save the link graph visualization."""
        pass

    def run(self):
        """Run the Streamlit app."""
        st.header("Notes Graph")
        st.caption(
            f"Notes: {len(self.retriever.notes)} | "
            f"Links: {self.retriever.link_graph.number_of_edges()}"
        )

        try:
            if st.toggle("Show graph", value=True):
                self.show_graph()

            self.create_note()

            search_tab, view_tab, delete_tab, maintain_tab = st.tabs(
                ["Search", "View", "Delete", "Maintenance"]
            )
            with search_tab:
                self.search_notes()
            with view_tab:
                self.view_note()
            with delete_tab:
                self.delete_note()
            with maintain_tab:
                self.rebuild_graph()
                self.save_state()
        except Exception as e:
            logger.error(f"Error: {e}")
            st.error(f"Error: {e}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    st.set_page_config(layout="wide")

    notes_dir = st.text_input("Notes directory", "../notes").strip() or "../notes"

    # Keep one App per session so the model and state load only once
    if st.session_state.get("notes_dir") != notes_dir:
        st.session_state.app = App(notes_dir)
        st.session_state.notes_dir = notes_dir

    st.session_state.app.run()
