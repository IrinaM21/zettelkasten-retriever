import logging
import os
import re
import db
from db import LINK_TYPES, LINK_TOKEN, LINK_LINE, LINK_WHY_LINE, TAG_LINE
from retriever import HybridRetriever
from pathlib import Path
from datetime import datetime

import streamlit as st
from pyvis.network import Network

logger = logging.getLogger(__name__)

# Edge color per link type in the graph
EDGE_COLORS = {
    "relates": "#9e9e9e",
    "supports": "#43a047",
    "contradicts": "#e53935",
    "extends": "#1e88e5",
    "example-of": "#fdd835",
    "refines": "#8e24aa",
    "questions": "#fb8c00",
    "references": "#00acc1",
}

DEFAULT_NOTES_DIR = "../notes"

# Graph page: characters of note content in node tooltips, and physics iterations
# the browser runs to lay out the graph before drawing it
TOOLTIP_CHARS = 300
STABILIZATION_ITERATIONS = 200

# Injected before the end of pyvis's drawGraph(): stop the physics simulation once
# the layout has stabilized, so the browser doesn't keep animating every node
FREEZE_AFTER_STABILIZING = (
    'network.once("stabilizationIterationsDone", function () {'
    " network.setOptions({physics: false}); });\n"
    "                  return network;"
)

# Graph page community picker option for the whole graph (can't clash with a community key)
FULL_GRAPH = "\0full"


def flash(message):
    """Show message as a toast after the next full rerun (st.rerun() clears this run's output)."""
    st.session_state["flash"] = message


def add_link(links_key, name):
    """Callback for a search result's Link button: add the note to the Links box."""
    selected = st.session_state.get(links_key, [])
    if name not in selected:
        st.session_state[links_key] = selected + [name]


class App:
    """Streamlit app for Zettelkasten note management."""

    def __init__(self, notes_dir: str, state_file: str = "retriever_state.db"):
        self.notes_dir = Path(notes_dir)
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = state_file
        self.retriever = HybridRetriever(notes_path=str(self.notes_dir), db_path=self.db_path)

    def edit_page_obj(self):
        """The Edit page, for st.navigation and st.switch_page."""
        return st.Page(self.edit_page, title="Edit", url_path="edit")

    # --- Search ---------------------------------------------------------------

    def show_result(self, path, label, content, key, links_key=None, edit=False, tags=None):
        """One search result: expandable content (tags in the label), plus Link and/or Edit buttons."""
        if tags:
            label = f"{label} · {', '.join(tags)}"
        buttons = int(bool(links_key)) + int(edit)
        cols = st.columns([12] + [1] * buttons) if buttons else [st.container()]
        with cols[0]:
            with st.expander(label):
                st.markdown(content)
        col = 1
        if links_key:
            cols[col].button(
                "Link", key=f"{key}_link", on_click=add_link, args=(links_key, Path(path).name),
                help="Add to the Links box",
            )
            col += 1
        if edit and cols[col].button("Edit", key=f"{key}_edit"):
            st.session_state["edit_target"] = path
            st.switch_page(self.edit_page_obj())

    def search_panel(self, key, similar_text=None, exclude=None, top_k=5, links_key=None, edit=False,
                     tag_filter=False):
        """
        Keyword search bar, with a "Find similar" button below it for semantic search.

        Args:
            key: Unique prefix for widget keys
            similar_text: Text to find similar notes for; None = the search bar text
            exclude: Note path to leave out of the results (the note being edited)
            top_k: Number of similar notes to show
            links_key: Session state key of a Links box; if set, results get a Link button
            edit: If True, results get an Edit button (opens the Edit page)
            tag_filter: If True, show a tag picker that limits both searches to notes
                having every selected tag
        """
        if tag_filter:
            query_col, tags_col = st.columns([3, 1])
            with tags_col:
                tags = st.multiselect(
                    "Tags", [tag for tag, _ in db.all_tags(self.db_path)], key=f"{key}_tag_filter",
                    placeholder="Any tag",
                )
        else:
            query_col, tags = st.container(), []
        with query_col:
            query = st.text_input(
                "Keyword search", key=f"{key}_keyword", placeholder="Notes containing all of these words"
            ).strip()

        if query or tags:
            results = [
                (path, content)
                for path, content in db.keyword_search(self.db_path, query, tags=tags)
                if path != exclude
            ]
            if not results:
                st.write("No keyword matches")
            result_tags = db.tags_of(self.db_path, [path for path, _ in results])
            for path, content in results:
                self.show_result(
                    path, Path(path).name, content, f"{key}_kw_{path}", links_key, edit, result_tags.get(path)
                )

        # Semantic search only on click; results are kept in session state so
        # they survive reruns (e.g. while picking links)
        text = query if similar_text is None else similar_text
        similar_key = f"{key}_similar"
        if st.button("Find similar", key=f"{key}_find_similar", disabled=not text.strip()):
            st.session_state[similar_key] = self.retriever.semantic_search(
                text,
                top_k=top_k,
                exclude_paths=[exclude] if exclude else None,
                only_paths=db.paths_with_tags(self.db_path, tags) if tags else None,
            )
        similar = st.session_state.get(similar_key)
        if similar is not None:
            if not similar:
                st.write("No similar notes")
            result_tags = db.tags_of(self.db_path, [path for path, _, _ in similar])
            for i, (path, score, content) in enumerate(similar, 1):
                label = f"{i}. {Path(path).name} ({score:.3f})"
                self.show_result(
                    path, label, content, f"{key}_sim_{path}", links_key, edit, result_tags.get(path)
                )

    def search_notes(self):
        """Keyword search, plus semantic search for the same query on click."""
        if not db.counts(self.db_path)[0]:
            st.warning("No notes in retriever")
            return
        self.search_panel("search", top_k=5, edit=True, tag_filter=True)

    # --- Links ----------------------------------------------------------------

    @staticmethod
    def _split_links(content: str):
        """
        Split the trailing link and tag lines off the note body.

        Link lines are "type: [a] -- why", "type: [a] [b]" (type from LINK_TYPES),
        or untyped "[a] [b]" (default type). Tag lines are "tags: a, b".
        Returns (body, {note name: {"types": [link types], "why": reason or ""}}, [tags]).
        """
        lines = content.rstrip().split("\n")
        links = {}
        tags = set()
        while lines:
            line = lines[-1].strip()
            tag_match = TAG_LINE.match(line)
            if tag_match:
                tags.update(db.split_tags(tag_match.group(1)))
                lines.pop()
                continue
            why_match = LINK_WHY_LINE.match(line)
            match = LINK_LINE.match(line)
            if why_match and why_match.group(1) in LINK_TYPES:
                entries = [(why_match.group(2), why_match.group(1), why_match.group(3))]
            elif match and match.group(1) in LINK_TYPES:
                entries = [(name, match.group(1), "") for name in LINK_TOKEN.findall(match.group(2))]
            elif re.fullmatch(r'(\[[^\]]+\]\s*)+', line):
                entries = [(name, LINK_TYPES[0], "") for name in LINK_TOKEN.findall(line)]
            else:
                break
            for name, link_type, why in entries:
                link = links.setdefault(name, {"types": [], "why": ""})
                if link_type not in link["types"]:
                    link["types"].append(link_type)
                if why and not link["why"]:
                    link["why"] = why
            lines.pop()
        return "\n".join(lines).rstrip(), links, sorted(tags)

    @classmethod
    def with_trailer(cls, body, links, tags):
        """Note body followed by a "tags: a, b" line and the link lines (blank line before them)."""
        trailer = [f"tags: {', '.join(tags)}"] if tags else []
        if links:
            trailer.append(cls.format_links(links))
        return body + "\n\n" + "\n".join(trailer) if trailer else body

    @staticmethod
    def format_links(links):
        """
        Build trailing link lines from {note name: {"types": [...], "why": str}}.

        A link with a reason gets one "type: [name] -- why" line (its first type);
        its other types and all links without a reason go in "type: [a] [b]" lines.
        """
        lines = []
        grouped = {link_type: [] for link_type in LINK_TYPES}
        for name, link in links.items():
            types = sorted(link["types"], key=LINK_TYPES.index)
            if link["why"]:
                lines.append(f"{types[0]}: [{name}] -- {link['why']}")
                types = types[1:]
            for link_type in types:
                grouped[link_type].append(name)
        lines += [
            f"{link_type}: " + " ".join(f"[{name}]" for name in names)
            for link_type, names in grouped.items()
            if names
        ]
        return "\n".join(lines)

    def link_inputs(self, current, key):
        """
        Links box (any note, type to filter) plus, for each selected note, a types
        picker and a "why" input.

        Args:
            current: {note name: {"types": [...], "why": str}} to pre-fill
            key: Unique prefix for widget keys; the Links box is st.session_state[f"{key}_links"]

        Returns:
            {note name: {"types": [...], "why": str}} for the selected notes
        """
        links_key = f"{key}_links"
        # Set through session state (not default=) so Link buttons can add to it
        if links_key not in st.session_state:
            st.session_state[links_key] = list(current)
        names = {Path(path).name for path in db.note_paths(self.db_path)}
        options = sorted(names | set(current) | set(st.session_state[links_key]))
        selected = st.multiselect("Links", options, key=links_key, placeholder="Type to find a note")

        links = {}
        for name in selected:
            link = current.get(name, {"types": [LINK_TYPES[0]], "why": ""})
            type_col, why_col = st.columns([1, 2])
            with type_col:
                types = st.multiselect(
                    name,
                    LINK_TYPES,
                    default=sorted(link["types"], key=LINK_TYPES.index),
                    key=f"{key}_types_{name}",
                )
            with why_col:
                why = st.text_input(
                    "Why",
                    value=link["why"],
                    placeholder="Why link these notes?",
                    key=f"{key}_why_{name}",
                )
            # At least one type; no type picked means the default
            links[name] = {"types": types or [LINK_TYPES[0]], "why": why.strip()}
        return links

    def tag_input(self, current, key):
        """
        Tag picker: existing tags, or type a new one.

        current is the default, so when the options change (a new tag was saved)
        and Streamlit resets the widget, it shows the note's saved tags.

        Returns:
            Sorted, lowercased tags
        """
        options = sorted({tag for tag, _ in db.all_tags(self.db_path)} | set(current))
        selected = st.multiselect(
            "Tags", options, default=current, key=f"{key}_tags",
            accept_new_options=True, placeholder="Pick or type tags",
        )
        return sorted({tag for value in selected for tag in db.split_tags(value)})

    # --- Add / edit -----------------------------------------------------------

    @st.fragment
    def links_and_save(self, key, path=None, current=None, current_tags=None):
        """
        Tags, search panel, links, and Save (plus Delete when editing) for one note.

        A fragment: tagging, searching, linking, and picking link types rerun only
        this part of the page. The note text is read from st.session_state[f"{key}_text"]
        (and the title from f"{key}_title" for a new note), saving or deleting
        reruns the full app.

        Args:
            key: Unique prefix for widget keys
            path: Path of the note being edited, None for a new note
            current: Its current links, {note name: {"types": [...], "why": str}}
            current_tags: Its current tags
        """
        text = st.session_state.get(f"{key}_text", "").strip()
        tags = self.tag_input(current_tags or [], key)
        self.search_panel(key, similar_text=text, exclude=path, top_k=15, links_key=f"{key}_links")
        links = self.link_inputs(current or {}, key)

        if path is None:
            if st.button("Save note", key=f"{key}_save", disabled=not text, type="primary"):
                self.save_new_note(st.session_state.get(f"{key}_title", "").strip(), text, links, tags)
            return

        if st.button("Submit", key=f"{key}_submit", type="primary"):
            new_text = self.with_trailer(text, links, tags)
            with open(path, 'w', encoding='utf-8') as f:
                f.write(new_text)
            # Re-embeds this note and re-resolves its links
            self.retriever.save_note(path, new_text)
            flash(f"Saved {Path(path).name}")
            st.rerun()

        with st.expander("Delete note"):
            confirm = st.checkbox(f"Yes, delete {Path(path).name}", key=f"{key}_confirm_delete")
            if st.button("Delete", key=f"{key}_delete", disabled=not confirm):
                self.retriever.delete_note(path)
                Path(path).unlink(missing_ok=True)
                if st.session_state.get("edit_target") == path:
                    del st.session_state["edit_target"]
                flash(f"Deleted {Path(path).name}")
                st.rerun()

    def save_new_note(self, title, content, links, tags):
        """Write a new note to disk and the database (title defaults to a timestamp)."""
        if not title:
            title = datetime.now().strftime("%Y%m%d_%H%M%S")
        note_path = self.notes_dir / f"{title}.md"

        if note_path.exists():
            st.error(f"A note named {note_path.name} already exists")
            return

        content = self.with_trailer(content, links, tags)

        with open(note_path, 'w', encoding='utf-8') as f:
            f.write(content)

        self.retriever.save_note(str(note_path), content)
        flash(f"Note saved: {note_path.name}")
        st.rerun()

    def create_note(self):
        """Create a new note, searching existing notes to link to."""
        st.subheader("Add note")
        st.text_input("Note title (leave blank for timestamp)", key="create_title")
        content = st.text_area("Your zettel here", height=250, key="create_text").strip()
        if content and not db.counts(self.db_path)[0]:
            st.info("This is your first note - no related notes to show")
        self.links_and_save("create")

    def edit_note_form(self, path, key_prefix):
        """Text area, then tags, search panel, links, Submit, and Delete for one note."""
        body, links, tags = self._split_links(db.get_note(self.db_path, path) or "")
        key = f"{key_prefix}_{path}"
        st.text_area("Note text", value=body, height=250, key=f"{key}_text")
        self.links_and_save(key, path, links, tags)

    def edit_page(self):
        """Edit notes whose filename matches the input, or the note opened from Search."""
        if not db.counts(self.db_path)[0]:
            st.warning("No notes in retriever")
            return

        query = st.text_input("Filename", key="edit_query").strip()
        target = st.session_state.get("edit_target")
        if query:
            matches = db.find_by_name(self.db_path, query)
            if not matches:
                st.warning(f"No notes matching: {query}")
        elif target and db.get_note(self.db_path, target) is not None:
            matches = [target]
        else:
            st.caption("Type a filename, or click Edit on a search result")
            matches = []

        for path in matches:
            st.markdown(f"**{Path(path).name}**")
            self.edit_note_form(path, "edit")

    def inbox(self):
        """Edit notes that have no links in either direction, one at a time."""
        singles = db.unlinked_notes(self.db_path)
        if not singles:
            st.info("No unconnected notes")
            return

        # After a note gets linked it leaves the list: move on to the next one by name
        if st.session_state.get("inbox_select") not in singles:
            last = st.session_state.get("inbox_last")
            later = [p for p in singles if last and (Path(p).name, p) > (Path(last).name, last)]
            st.session_state["inbox_select"] = later[0] if later else singles[0]

        select_col, skip_col = st.columns([6, 1], vertical_alignment="bottom")
        with select_col:
            path = st.selectbox(
                f"Unconnected notes ({len(singles)} left)",
                singles,
                format_func=lambda path: Path(path).name,
                key="inbox_select",
            )
        skip_col.button("Skip", on_click=self.skip_inbox, args=(singles,))
        st.session_state["inbox_last"] = path
        self.edit_note_form(path, "inbox")

    @staticmethod
    def skip_inbox(singles):
        """Callback for the Inbox Skip button: select the next unconnected note."""
        current = st.session_state.get("inbox_select")
        i = singles.index(current) if current in singles else -1
        st.session_state["inbox_select"] = singles[(i + 1) % len(singles)]

    # --- Graph ----------------------------------------------------------------

    @st.fragment
    def show_graph(self):
        """
        Display the link graph as an interactive network. A fragment: picking a
        community reruns only the graph.
        """
        # directed=True: pyvis skips its O(edges) duplicate check on every add_edge
        # (only done for undirected networks), draws arrows, and keeps a->b and b->a
        nt = Network(height="1000px", width="100%", bgcolor="#222222", font_color="white", directed=True)
        nt.options.physics.stabilization.iterations = STABILIZATION_ITERATIONS

        full_graph, communities = load_graph(self.db_path, os.stat(self.db_path).st_mtime_ns)

        # Map each note to its community index so pyvis colors it by group
        groups = {
            node: idx
            for idx, subgraph in enumerate(communities.values())
            for node in subgraph.nodes()
        }

        def label(key):
            if key == FULL_GRAPH:
                return f"Full graph ({full_graph.number_of_nodes()} notes)"
            text = key if len(key) <= 60 else key[:60] + "..."
            size = communities[key].number_of_nodes()
            return f"{text} ({size} note{'s' if size != 1 else ''})"

        # Communities are largest first, so the default is the largest one
        community_col, tags_col = st.columns([3, 1])
        with community_col:
            choice = st.selectbox("Community", list(communities) + [FULL_GRAPH], format_func=label)
        with tags_col:
            tags = st.multiselect(
                "Tags", [tag for tag, _ in db.all_tags(self.db_path)], key="graph_tags",
                placeholder="Any tag",
            )
        if choice is None:
            return
        graph = full_graph if choice == FULL_GRAPH else communities[choice]

        # Only notes having every selected tag (within the chosen community)
        if tags:
            tagged = {
                node for node, data in full_graph.nodes(data=True) if set(tags) <= set(data.get("tags", []))
            }
            graph = graph.subgraph(node for node in graph.nodes() if node in tagged)
            where = "" if choice == FULL_GRAPH else f" in this community ({len(tagged)} in the full graph)"
            st.caption(f"{graph.number_of_nodes()} notes with {', '.join(tags)}{where}")

        # Show the start of the note content (and its tags) as the hover tooltip
        for node, data in graph.nodes(data=True):
            options = {"group": groups[node]} if node in groups else {}
            content = data.get("content", "")
            title = content if len(content) <= TOOLTIP_CHARS else content[:TOOLTIP_CHARS] + "..."
            if data.get("tags"):
                title = f"tags: {', '.join(data['tags'])}\n\n{title}"
            nt.add_node(node, label=Path(node).name, title=title, **options)

        # Color edges by link type, list types and the reason in the hover tooltip
        for source, target, data in graph.edges(data=True):
            types = sorted(data.get("types", [LINK_TYPES[0]]), key=LINK_TYPES.index)
            title = ", ".join(types) + (f": {data['why']}" if data.get("why") else "")
            nt.add_edge(source, target, title=title, color=EDGE_COLORS[types[0]])

        html = nt.generate_html(notebook=False).replace("return network;", FREEZE_AFTER_STABILIZING, 1)
        st.iframe(html, height=720)

    def graph_page(self):
        """Graph, behind a toggle."""
        if st.toggle("Show graph", value=True):
            self.show_graph()

    # --- Maintenance ----------------------------------------------------------

    def save(self):
        """Save the notes directory input to session state (survives page switches)."""
        st.session_state.notes_dir_value = (
            st.session_state.notes_dir_input.strip() or DEFAULT_NOTES_DIR
        )

    def maintenance(self):
        """Notes directory, and rebuilding the database from it."""
        st.text_input(
            "Notes directory",
            value=st.session_state.get("notes_dir_value", DEFAULT_NOTES_DIR),
            key="notes_dir_input",
            on_change=self.save,
        )
        if st.button("Rebuild from notes directory", help="For edits made outside the app"):
            self.retriever.rebuild_link_graph()
            notes, links = db.counts(self.db_path)
            st.success(f"Rebuilt: {notes} notes, {links} links")

    def assistant(self):
        """Assistant page (placeholder)."""
        st.info("Assistant coming soon")

    def run(self):
        """Run the Streamlit app."""
        if message := st.session_state.pop("flash", None):
            st.toast(message)

        notes, links = db.counts(self.db_path)
        st.header("Notes Graph")
        st.caption(f"Notes: {notes} | Links: {links}")

        # Top navigation: only the selected page's code runs on each rerun
        page = st.navigation(
            [
                st.Page(self.create_note, title="Add", default=True),
                st.Page(self.inbox, title="Inbox"),
                st.Page(self.graph_page, title="Graph"),
                st.Page(self.search_notes, title="Search"),
                self.edit_page_obj(),
                st.Page(self.maintenance, title="Maintenance"),
                st.Page(self.assistant, title="Assistant"),
            ],
            position="top",
        )

        try:
            page.run()
        except Exception as e:
            logger.error(f"Error: {e}")
            st.error(f"Error: {e}")


@st.cache_resource(max_entries=1, show_spinner="Finding communities...")
def load_graph(db_path, db_mtime):
    """
    Link graph and its communities, from the database.

    db_mtime (the database file's modification time) is only part of the cache key:
    any write to the database changes it, so communities are recomputed after a
    change instead of on every rerun. The returned objects are shared; don't mutate them.
    """
    graph = db.to_networkx(db_path)
    return graph, db.communities(graph)


@st.cache_resource(max_entries=1, show_spinner="Loading model...")
def load_app(notes_dir):
    """One App per notes directory, shared across sessions (loads once per server start)."""
    return App(notes_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    st.set_page_config(layout="wide")

    # Set by the input on the Maintenance page; kept outside the widget's own key
    # because Streamlit clears widget state on pages that don't draw it
    notes_dir = st.session_state.get("notes_dir_value", DEFAULT_NOTES_DIR)

    load_app(notes_dir).run()
