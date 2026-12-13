"""
Diagrams for Phase 2: Binary Tree, BST and Graph.

Why this file exists: the old tree_svg / graph_svg drawings were shown with
st.html(), which can silently drop SVG, so the tabs stayed empty. This file
draws the same things with st.graphviz_chart(), which Streamlit draws itself
in the browser (nothing extra to install).

Works with your classes as they are:
    trees : nodes with .left / .right and .value (Binary Tree) or .bus_number (BST)
    graph : object with .adjacency = {stop: [(neighbour, distance), ...]}
"""

import streamlit as st

LINE = "#94A3B8"          # lines
TEXT = "#E2E8F0"          # text drawn outside nodes (edge labels)
DARK = "#0F172A"          # text inside nodes
MARK_FILL = "#DBEAFE"     # highlighted / numbered node
MARK_LINE = "#60A5FA"
PALETTE = ["#60A5FA", "#34D399", "#FBBF24", "#F472B6", "#A78BFA"]


def _esc(text):
    return str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _node_name(node):
    for attr in ("bus_number", "value"):
        v = getattr(node, attr, None)
        if v is not None:
            return str(v)
    return str(node)


# ==========================================================================
# TREES
# ==========================================================================

def tree_dot(root, mode="binary", highlight=None):
    """DOT text for a binary tree / BST. highlight = list of values, numbered
    in the order given (e.g. a traversal order, or the BST search result)."""
    rank = {}
    for i, v in enumerate(highlight or []):
        rank.setdefault(str(v), i + 1)

    base_fill, base_line = ("#ECFEFF", "#0EA5E9") if mode == "bst" else ("#DBEAFE", "#60A5FA")
    lines = [
        "digraph Tree {",
        '  bgcolor="transparent";',
        f'  node [shape=circle, style=filled, fontname=Helvetica, fontsize=12, '
        f'fontcolor="{DARK}", fillcolor="{base_fill}", color="{base_line}", penwidth=2];',
        f'  edge [color="{LINE}", arrowhead=none, penwidth=1.6];',
    ]
    counter = [0]

    def new_id(prefix):
        counter[0] += 1
        return f"{prefix}{counter[0]}"

    def visit(node):
        nid = new_id("n")
        name = _node_name(node)
        if name in rank:
            lines.append(f'  {nid} [label="{_esc(name)}\\n#{rank[name]}", '
                         f'fillcolor="{MARK_FILL}", color="{MARK_LINE}", penwidth=3];')
        else:
            lines.append(f'  {nid} [label="{_esc(name)}"];')

        left = getattr(node, "left", None)
        right = getattr(node, "right", None)
        for child, other in ((left, right), (right, left)):
            if child is not None:
                cid = visit(child)
                lines.append(f"  {nid} -> {cid};")
            elif other is not None:
                # invisible placeholder keeps a lone child on the correct side
                ghost = new_id("g")
                lines.append(f'  {ghost} [label="", style=invis, width=0.01, height=0.01];')
                lines.append(f"  {nid} -> {ghost} [style=invis];")
        return nid

    if root is not None:
        visit(root)
    lines.append("}")
    return "\n".join(lines)


def show_tree(root, mode="binary", highlight=None):
    """Draws a binary tree or BST in Streamlit."""
    if root is None:
        st.info("Tree is empty.")
        return
    st.graphviz_chart(tree_dot(root, mode, highlight))


# ==========================================================================
# GRAPH
# ==========================================================================

def graph_dot(graph, highlight=None, mode="network"):
    """DOT text for the stop network. highlight = list of stops in route
    order (numbered, with the route's lines coloured). mode='connectivity'
    colours each connected group differently."""
    adjacency = graph.adjacency
    highlight = list(highlight or [])
    rank = {stop: i + 1 for i, stop in enumerate(highlight)}
    on_path = set(zip(highlight, highlight[1:])) | set(zip(highlight[1:], highlight))

    group_of = {}
    if mode == "connectivity" and hasattr(graph, "connected_components"):
        for idx, group in enumerate(graph.connected_components()):
            for stop in group:
                group_of[stop] = idx

    lines = [
        "graph Network {",
        '  bgcolor="transparent";',
        "  rankdir=LR;",
        f'  node [shape=ellipse, style=filled, fontname=Helvetica, fontsize=12, '
        f'fontcolor="{DARK}", fillcolor="#DBEAFE", color="#60A5FA", penwidth=2];',
        f'  edge [color="{LINE}", fontcolor="{TEXT}", fontname=Helvetica, fontsize=11, penwidth=1.6];',
    ]
    for stop in adjacency:
        label = str(stop)
        attrs = ""
        if stop in group_of:
            attrs = f', fillcolor="{PALETTE[group_of[stop] % len(PALETTE)]}"'
        if stop in rank:
            label += f"\n#{rank[stop]}"
            attrs = f', fillcolor="{MARK_FILL}", color="{MARK_LINE}", penwidth=3'
        lines.append(f'  "{_esc(stop)}" [label="{_esc(label)}"{attrs}];')

    seen = set()
    for a, neighbours in adjacency.items():
        for b, dist in neighbours:
            key = frozenset((a, b))
            if key in seen:
                continue
            seen.add(key)
            extra = f', color="{MARK_LINE}", penwidth=3.5' if (a, b) in on_path else ""
            lines.append(f'  "{_esc(a)}" -- "{_esc(b)}" [label="{_esc(dist)}"{extra}];')
    lines.append("}")
    return "\n".join(lines)


def show_graph(graph, highlight=None, mode="network"):
    """Draws the stop network in Streamlit."""
    if not graph.adjacency:
        st.info("Graph is empty.")
        return
    st.graphviz_chart(graph_dot(graph, highlight, mode))
