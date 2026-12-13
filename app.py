"""
==========================================================================
DATA-DRIVEN STUDENT TRANSPORTATION AND ROUTE OPTIMIZATION SYSTEM  (Streamlit app)
==========================================================================
Phase 1: Linked List (buses), Priority Queue (waiting students),
         Stack (route history), Recursion, Stack application
         (infix -> postfix route score)
Phase 2: Binary Tree, Binary Search Tree, Graph (BFS, DFS, Dijkstra)

Run with:   streamlit run app.py
==========================================================================
"""

import heapq
import io
import itertools
import math
from collections import deque
from contextlib import redirect_stdout

import streamlit as st

import phase2
import phase3
import phase4


def _as_text_table(data):
    if data is None:
        return "| Value |\n| --- |\n| No data. |"
    if isinstance(data, list):
        if not data:
            return "| Value |\n| --- |\n| No data. |"
        if all(isinstance(item, dict) for item in data):
            headers = list(data[0].keys())
            rows = ["| " + " | ".join(str(h) for h in headers) + " |",
                    "| " + " | ".join("---" for _ in headers) + " |"]
            for item in data:
                rows.append("| " + " | ".join(str(item.get(h, "")) for h in headers) + " |")
            return "\n".join(rows)
        return "| Value |\n| --- |\n| " + " |\n| ".join(str(item) for item in data) + " |"
    return f"| Value |\n| --- |\n| {data} |"


def _table_style(frame):
    """Apply borders and cell separators only to table data, without styling the rest of the UI."""
    try:
        import pandas as pd
    except ImportError:
        return frame

    if frame is None:
        return None
    if hasattr(frame, "style"):
        df = frame
    elif isinstance(frame, list):
        if not frame:
            df = pd.DataFrame([{"Value": "No data."}])
        else:
            df = pd.DataFrame(frame)
    else:
        df = pd.DataFrame([{"Value": frame}])

    return df.style.set_table_styles(
        [
            {
                "selector": "th, td",
                "props": [
                    ("border", "1px solid rgba(148, 163, 184, 0.9) !important"),
                    ("border-collapse", "collapse !important"),
                    ("padding", "0.65rem 0.8rem !important"),
                    ("text-align", "left !important"),
                    ("vertical-align", "middle !important"),
                    ("color", "#eaf2ff !important"),
                    ("background-color", "rgba(15, 23, 42, 0.5) !important"),
                ],
            },
            {
                "selector": "th",
                "props": [
                    ("background-color", "rgba(30, 41, 59, 0.95) !important"),
                    ("font-weight", "700 !important"),
                    ("color", "#f8fafc !important"),
                ],
            },
            {
                "selector": "tbody tr:nth-child(even) td",
                "props": [("background-color", "rgba(15, 23, 42, 0.7) !important")],
            },
        ],
        overwrite=False,
    )


def _table_css():
    return """
    <style>
        div[data-testid="stDataFrame"] table,
        div[data-testid="stDataFrame"] th,
        div[data-testid="stDataFrame"] td,
        div[data-testid="stMarkdownContainer"] table,
        div[data-testid="stMarkdownContainer"] th,
        div[data-testid="stMarkdownContainer"] td {
            border: 1px solid rgba(148, 163, 184, 0.9) !important;
            border-collapse: collapse !important;
            border-spacing: 0 !important;
            color: #eaf2ff !important;
            background: rgba(15, 23, 42, 0.5) !important;
            vertical-align: middle !important;
        }
        div[data-testid="stDataFrame"] th,
        div[data-testid="stMarkdownContainer"] th {
            background: rgba(30, 41, 59, 0.95) !important;
            font-weight: 700 !important;
            color: #f8fafc !important;
            padding: 0.7rem 0.8rem !important;
            text-align: left !important;
        }
        div[data-testid="stDataFrame"] td,
        div[data-testid="stMarkdownContainer"] td {
            padding: 0.65rem 0.8rem !important;
            background: rgba(15, 23, 42, 0.5) !important;
        }
        div[data-testid="stDataFrame"] tbody tr:nth-child(even) td,
        div[data-testid="stMarkdownContainer"] tbody tr:nth-child(even) td {
            background: rgba(15, 23, 42, 0.7) !important;
        }
    </style>
    """


def safe_dataframe(data, **kwargs):
    """Render Streamlit tables with clear visible gridlines while leaving all non-table UI unchanged."""
    try:
        st.markdown(_table_css(), unsafe_allow_html=True)
        styled = _table_style(data)
        if styled is None:
            return None
        return st.dataframe(styled, **kwargs)
    except (ImportError, OSError, TypeError, ValueError):
        st.markdown(_table_css(), unsafe_allow_html=True)
        return st.markdown(_as_text_table(data), unsafe_allow_html=False)


# ==========================================================================
# PHASE 1
# ==========================================================================


# ==========================================================================
# 1. LINKED LIST  ->  Bus Records
# ==========================================================================

class BusNode:
    """A single node in the Bus Linked List. Represents one bus."""

    def __init__(self, bus_number, route, stops, timing, fare, capacity):
        self.bus_number = bus_number
        self.route = route
        self.stops = stops              # list of stop names
        self.timing = timing            # e.g. "08:00 AM"
        self.fare = fare
        self.capacity = capacity
        self.occupancy = 0              # current number of students on board
        self.next = None                # pointer to next BusNode

    def __str__(self):
        return (f"Bus No: {self.bus_number} | Route: {self.route} | "
                f"Stops: {', '.join(self.stops)} | Timing: {self.timing} | "
                f"Fare: {self.fare} | Occupancy: {self.occupancy}/{self.capacity}")


class BusLinkedList:
    """Singly Linked List that dynamically stores/manages bus records."""

    def __init__(self):
        self.head = None
        self.size = 0

    # ---- Add a new bus record at the end of the list ----
    def add_bus(self, bus_number, route, stops, timing, fare, capacity):
        if self.find_bus(bus_number):
            print(f"[!] Bus {bus_number} already exists. Use update instead.")
            return
        new_node = BusNode(bus_number, route, stops, timing, fare, capacity)
        if self.head is None:
            self.head = new_node
        else:
            current = self.head
            while current.next:
                current = current.next
            current.next = new_node
        self.size += 1
        print(f"[+] Bus {bus_number} added successfully.")

    # ---- Remove a bus record by bus number ----
    def remove_bus(self, bus_number):
        current = self.head
        previous = None
        while current:
            if current.bus_number == bus_number:
                if previous is None:
                    self.head = current.next
                else:
                    previous.next = current.next
                self.size -= 1
                print(f"[-] Bus {bus_number} removed successfully.")
                return True
            previous = current
            current = current.next
        print(f"[!] Bus {bus_number} not found.")
        return False

    # ---- Search for a bus record by bus number ----
    def find_bus(self, bus_number):
        current = self.head
        while current:
            if current.bus_number == bus_number:
                return current
            current = current.next
        return None

    # ---- Update occupancy of a bus (e.g. when a seat is filled/freed) ----
    def update_occupancy(self, bus_number, change):
        bus = self.find_bus(bus_number)
        if not bus:
            print(f"[!] Bus {bus_number} not found.")
            return False
        new_occ = bus.occupancy + change
        if new_occ < 0 or new_occ > bus.capacity:
            print(f"[!] Invalid occupancy update for Bus {bus_number}.")
            return False
        bus.occupancy = new_occ
        return True

    # ---- Check if a bus has a free seat ----
    def has_free_seat(self, bus_number):
        bus = self.find_bus(bus_number)
        return bus is not None and bus.occupancy < bus.capacity

    # ---- Display all bus records ----
    def display_all(self):
        if not self.head:
            print("No bus records available.")
            return
        print("\n----- BUS RECORDS -----")
        current = self.head
        while current:
            print(current)
            current = current.next
        print("------------------------\n")


# ==========================================================================
# 2. PRIORITY QUEUE  ->  Waiting Students
# ==========================================================================

class Student:
    """Represents a waiting student and their travel request."""

    def __init__(self, student_id, source, destination, travel_distance,
                 waiting_time, priority_level=None):
        self.student_id = student_id
        self.source = source
        self.destination = destination
        self.travel_distance = travel_distance
        self.waiting_time = waiting_time      # arrival/request time
        self.priority_level = priority_level  # optional explicit priority

    def __str__(self):
        return (f"Student ID: {self.student_id} | {self.source} -> "
                f"{self.destination} | Distance: {self.travel_distance} km | "
                f"Waiting since: {self.waiting_time}")


class PriorityQueueNode:
    """Internal node used by the array-based Priority Queue."""

    def __init__(self, student, arrival_order):
        self.student = student
        # arrival_order is used as a tie-breaker (FIFO for equal distance)
        self.arrival_order = arrival_order


class StudentPriorityQueue:
    """
    Priority Queue implemented with a simple list (max-priority-first).

    Priority rule:
        - Higher travel_distance = higher priority (served first).
        - If travel_distance is equal, the student who arrived earlier
          (smaller arrival_order) is served first -> First In, First Out.
    """

    def __init__(self):
        self.queue = []                       # list of PriorityQueueNode
        self._counter = itertools.count()     # generates increasing arrival_order

    def is_empty(self):
        return len(self.queue) == 0

    # ---- Insert a student into the waiting queue ----
    def enqueue(self, student):
        order = next(self._counter)
        node = PriorityQueueNode(student, order)
        self.queue.append(node)
        print(f"[+] Student {student.student_id} added to waiting queue "
              f"(distance={student.travel_distance} km).")

    # ---- Remove and return the highest priority student ----
    def dequeue(self):
        if self.is_empty():
            print("[!] No students waiting.")
            return None

        # Find the node with max travel_distance; break ties using
        # the smallest arrival_order (FIFO).
        best_index = 0
        for i in range(1, len(self.queue)):
            current = self.queue[i]
            best = self.queue[best_index]
            if current.student.travel_distance > best.student.travel_distance:
                best_index = i
            elif current.student.travel_distance == best.student.travel_distance:
                if current.arrival_order < best.arrival_order:
                    best_index = i

        node = self.queue.pop(best_index)
        print(f"[>] Student {node.student.student_id} allotted a seat "
              f"(distance={node.student.travel_distance} km).")
        return node.student

    # ---- Look at the next student without removing them ----
    def peek(self):
        if self.is_empty():
            return None
        best = max(
            self.queue,
            key=lambda n: (n.student.travel_distance, -n.arrival_order)
        )
        return best.student

    # ---- Display the current waiting list in priority order ----
    def display_all(self):
        if self.is_empty():
            print("No students currently waiting.")
            return
        ordered = sorted(
            self.queue,
            key=lambda n: (-n.student.travel_distance, n.arrival_order)
        )
        print("\n----- STUDENT WAITING QUEUE (priority order) -----")
        for rank, node in enumerate(ordered, start=1):
            print(f"{rank}. {node.student}")
        print("----------------------------------------------------\n")


# ==========================================================================
# 3. STACK  ->  Route Search / Selection History
# ==========================================================================

class RouteHistoryStack:
    """
    Stack (LIFO) used to store recently searched/selected routes.
    Supports backtracking to the previous route if the current one
    is unsuitable.
    """

    def __init__(self):
        self.stack = []

    def is_empty(self):
        return len(self.stack) == 0

    # ---- Push a newly searched/selected route onto the stack ----
    def push_route(self, route):
        self.stack.append(route)
        print(f"[+] Route pushed to history: {route}")

    # ---- Pop the most recent route (backtrack) ----
    def pop_route(self):
        if self.is_empty():
            print("[!] Route history is empty.")
            return None
        route = self.stack.pop()
        print(f"[<] Backtracked from route: {route}")
        return route

    # ---- Peek at the most recently searched route ----
    def peek_route(self):
        if self.is_empty():
            return None
        return self.stack[-1]

    # ---- Display full route history (most recent first) ----
    def display_all(self):
        if self.is_empty():
            print("No route search history available.")
            return
        print("\n----- ROUTE SEARCH HISTORY (most recent first) -----")
        for i, route in enumerate(reversed(self.stack), start=1):
            print(f"{i}. {route}")
        print("------------------------------------------------------\n")


# ==========================================================================
# 4. RECURSION  ->  Recursive helpers for the Bus Linked List
# ==========================================================================

def recursive_count_buses(node):
    """Recursively counts how many bus nodes exist from `node` onward.
    Call as: recursive_count_buses(bus_list.head)
    """
    if node is None:
        return 0
    return 1 + recursive_count_buses(node.next)


def recursive_display(node):
    """Recursively prints every bus record from `node` onward.
    Call as: recursive_display(bus_list.head)
    """
    if node is None:
        return
    print(node)
    recursive_display(node.next)


def recursive_search(node, bus_number):
    """Recursively searches for a bus by bus_number starting at `node`.
    Call as: recursive_search(bus_list.head, "B102")
    Returns the matching BusNode, or None if not found.
    """
    if node is None:
        return None
    if node.bus_number == bus_number:
        return node
    return recursive_search(node.next, bus_number)


def recursive_total_occupancy(node):
    """Recursively sums the occupancy across all buses from `node` onward.
    Call as: recursive_total_occupancy(bus_list.head)
    """
    if node is None:
        return 0
    return node.occupancy + recursive_total_occupancy(node.next)


# ==========================================================================
# 5. STACK APPLICATION  ->  Infix to Postfix Conversion
# ==========================================================================

class OperatorStack:
    """A minimal LIFO stack used only for infix-to-postfix conversion."""

    def __init__(self):
        self.items = []

    def is_empty(self):
        return len(self.items) == 0

    def push(self, item):
        self.items.append(item)

    def pop(self):
        if self.is_empty():
            return None
        return self.items.pop()

    def peek(self):
        if self.is_empty():
            return None
        return self.items[-1]


def _precedence(operator):
    """Returns the precedence rank of an operator (higher = tighter binding)."""
    if operator in ("+", "-"):
        return 1
    if operator in ("*", "/"):
        return 2
    if operator == "^":
        return 3
    return 0


def _is_operator(token):
    return token in ("+", "-", "*", "/", "^")


def _tokenize_expression(expression):
    """Split an infix expression into numbers, variables, operators, and parentheses."""
    tokens = []
    i = 0
    text = expression.replace(" ", "")

    while i < len(text):
        ch = text[i]

        if ch.isdigit() or ch == ".":
            j = i
            decimal_seen = ch == "."
            while j < len(text):
                current = text[j]
                if current.isdigit():
                    j += 1
                    continue
                if current == "." and not decimal_seen:
                    decimal_seen = True
                    j += 1
                    continue
                break
            tokens.append(text[i:j])
            i = j

        elif ch.isalpha() or ch == "_":
            j = i
            while j < len(text) and (text[j].isalnum() or text[j] == "_"):
                j += 1
            tokens.append(text[i:j])
            i = j

        elif ch in ("(", ")", "+", "-", "*", "/", "^"):
            tokens.append(ch)
            i += 1

        else:
            print(f"[!] Skipping unrecognized character: {ch}")
            i += 1

    return tokens


def infix_to_postfix(expression):
    """
    Converts an infix expression string (e.g. "A+B*(C-D)") to postfix
    notation (e.g. "A B C D - * +") using the standard stack-based algorithm.
    """
    operator_stack = OperatorStack()
    postfix_tokens = []

    for token in _tokenize_expression(expression):
        if token.isdigit() or (token.count(".") == 1 and token.replace(".", "").isdigit()):
            postfix_tokens.append(token)

        elif token.isalpha() or ("_" in token):
            postfix_tokens.append(token)

        elif token == "(":
            operator_stack.push(token)

        elif token == ")":
            while not operator_stack.is_empty() and operator_stack.peek() != "(":
                postfix_tokens.append(operator_stack.pop())
            if operator_stack.is_empty():
                print("[!] Mismatched closing parenthesis in expression.")
                continue
            operator_stack.pop()

        elif _is_operator(token):
            while (not operator_stack.is_empty()
                   and operator_stack.peek() != "("
                   and _precedence(operator_stack.peek()) >= _precedence(token)):
                postfix_tokens.append(operator_stack.pop())
            operator_stack.push(token)

        else:
            print(f"[!] Skipping unrecognized token: {token}")

    while not operator_stack.is_empty():
        postfix_tokens.append(operator_stack.pop())

    return " ".join(postfix_tokens)


def evaluate_postfix(postfix_expression, variables=None):
    """Evaluates a postfix expression using a stack and optional variable values."""
    stack = []
    values = variables or {}

    for token in postfix_expression.split():
        if token in ("+", "-", "*", "/", "^"):
            if len(stack) < 2:
                raise ValueError(f"Invalid postfix expression: {postfix_expression}")
            right = stack.pop()
            left = stack.pop()

            if token == "+":
                stack.append(left + right)
            elif token == "-":
                stack.append(left - right)
            elif token == "*":
                stack.append(left * right)
            elif token == "/":
                if right == 0:
                    raise ZeroDivisionError("Division by zero in postfix expression.")
                stack.append(left / right)
            elif token == "^":
                stack.append(left ** right)

        else:
            if token in values:
                stack.append(float(values[token]))
            else:
                try:
                    stack.append(float(token))
                except ValueError as exc:
                    raise ValueError(f"Unknown value or variable: {token}") from exc

    if len(stack) != 1:
        raise ValueError(f"Malformed postfix expression: {postfix_expression}")

    result = stack[0]
    return int(result) if result.is_integer() else result


def seed_sample_data(bus_list, waiting_queue, history_stack):
    """Pre-loads a smaller, realistic sample dataset for the bus network and waiting students."""
    bus_rows = [
        ("B101", "City Center - College", ["City Center", "Park Road", "Market Square", "College Gate"], "07:30 AM", 25, 42),
        ("B102", "North Gate - University", ["North Gate", "Mall Road", "Hospital Junction", "University Gate"], "08:00 AM", 20, 36),
        ("B103", "East Side - College", ["East Side", "River Road", "Tech Park", "College Gate"], "08:15 AM", 30, 45),
        ("B104", "Station Road - University", ["Station Road", "Bus Stand", "Civic Center", "University Gate"], "07:45 AM", 28, 38),
        ("B105", "Old Town - College", ["Old Town", "Lake View", "Market Square", "College Gate"], "08:20 AM", 24, 32),
        ("B106", "Airport Road - Tech Park", ["Airport Road", "Government School", "IT Park", "Tech Park"], "08:35 AM", 35, 50),
    ]

    for bus_number, route, stops, timing, fare, capacity in bus_rows:
        bus_list.add_bus(bus_number, route, stops, timing, fare, capacity)

    occupancy_map = {
        "B101": 18,
        "B102": 12,
        "B103": 25,
        "B104": 20,
        "B105": 14,
        "B106": 27,
    }
    for bus_number, occupancy in occupancy_map.items():
        bus = bus_list.find_bus(bus_number)
        if bus:
            bus.occupancy = occupancy

    student_rows = [
        ("S001", "City Center", "College", 12, "07:35 AM"),
        ("S002", "City Center", "College", 9, "07:36 AM"),
        ("S003", "Park Road", "College", 11, "07:38 AM"),
        ("S004", "North Gate", "University", 18, "07:41 AM"),
        ("S005", "Mall Road", "University", 13, "07:44 AM"),
        ("S006", "East Side", "College", 17, "07:47 AM"),
        ("S007", "River Road", "College", 16, "07:50 AM"),
        ("S008", "Station Road", "University", 20, "07:53 AM"),
        ("S009", "Old Town", "College", 9, "07:59 AM"),
        ("S010", "Airport Road", "Tech Park", 21, "08:14 AM"),
    ]

    for student_id, source, destination, travel_distance, waiting_time in student_rows:
        waiting_queue.enqueue(Student(student_id, source, destination, travel_distance, waiting_time))

    history_stack.push_route("City Center - College")
    history_stack.push_route("North Gate - University")


# ==========================================================================
# PHASE 2
# ==========================================================================


# ==========================================================================
# 1. BINARY TREE  ->  Hierarchical representation of bus records
# ==========================================================================

class TreeNode:
    """A single node in the (generic) Binary Tree."""

    def __init__(self, value):
        self.value = value
        self.left = None
        self.right = None


class BinaryTree:
    """
    A simple Binary Tree used to organize bus numbers hierarchically.

    Insertion fills the tree level by level (like a complete binary tree),
    so it stays balanced regardless of the order buses are added in. This
    is purely a STRUCTURAL representation - unlike a BST, values are NOT
    ordered left/right by comparison. (Efficient searching is handled
    separately by the BST below.)
    """

    def __init__(self):
        self.root = None

    # ---- Insert a value at the first available position (level order) ----
    def insert(self, value):
        new_node = TreeNode(value)
        if self.root is None:
            self.root = new_node
            return

        queue = deque([self.root])
        while queue:
            current = queue.popleft()
            if current.left is None:
                current.left = new_node
                return
            queue.append(current.left)
            if current.right is None:
                current.right = new_node
                return
            queue.append(current.right)

    # ---- Traversals (recursive) ----
    def preorder(self, node="__root__", result=None):
        """Root -> Left -> Right"""
        if result is None:
            result = []
        if node == "__root__":
            node = self.root
        if node is None:
            return result
        result.append(node.value)
        self.preorder(node.left, result)
        self.preorder(node.right, result)
        return result

    def inorder(self, node="__root__", result=None):
        """Left -> Root -> Right"""
        if result is None:
            result = []
        if node == "__root__":
            node = self.root
        if node is None:
            return result
        self.inorder(node.left, result)
        result.append(node.value)
        self.inorder(node.right, result)
        return result

    def postorder(self, node="__root__", result=None):
        """Left -> Right -> Root"""
        if result is None:
            result = []
        if node == "__root__":
            node = self.root
        if node is None:
            return result
        self.postorder(node.left, result)
        self.postorder(node.right, result)
        result.append(node.value)
        return result

    def display_all_traversals(self):
        if self.root is None:
            print("Tree is empty.")
            return
        print("\n----- BINARY TREE TRAVERSALS -----")
        print("Preorder  :", " -> ".join(self.preorder()))
        print("Inorder   :", " -> ".join(self.inorder()))
        print("Postorder :", " -> ".join(self.postorder()))
        print("------------------------------------\n")


# ==========================================================================
# 2. BINARY SEARCH TREE  ->  Efficient bus search by bus number
# ==========================================================================

class BSTNode:
    """A single node in the Bus BST. Stores the bus number as the search
    key and a reference to the full bus record (BusNode from phase1)."""

    def __init__(self, bus_number, bus_data):
        self.bus_number = bus_number
        self.bus_data = bus_data
        self.left = None
        self.right = None


class BusBST:
    """
    Binary Search Tree that indexes buses by bus_number, so a bus can be
    found in O(log n) average time instead of scanning the whole Linked
    List from Phase 1.
    """

    def __init__(self):
        self.root = None

    # ---- Insert a bus into the BST ----
    def insert(self, bus_number, bus_data):
        self.root = self._insert_recursive(self.root, bus_number, bus_data)

    def _insert_recursive(self, node, bus_number, bus_data):
        if node is None:
            return BSTNode(bus_number, bus_data)
        if bus_number < node.bus_number:
            node.left = self._insert_recursive(node.left, bus_number, bus_data)
        elif bus_number > node.bus_number:
            node.right = self._insert_recursive(node.right, bus_number, bus_data)
        else:
            print(f"[!] Bus {bus_number} already exists in BST.")
        return node

    # ---- Search for a bus by bus number ----
    def search(self, bus_number):
        return self._search_recursive(self.root, bus_number)

    def _search_recursive(self, node, bus_number):
        if node is None:
            return None
        if bus_number == node.bus_number:
            return node.bus_data
        if bus_number < node.bus_number:
            return self._search_recursive(node.left, bus_number)
        return self._search_recursive(node.right, bus_number)

    # ---- Inorder traversal gives bus numbers in sorted order ----
    def inorder_sorted(self, node="__root__", result=None):
        if result is None:
            result = []
        if node == "__root__":
            node = self.root
        if node is None:
            return result
        self.inorder_sorted(node.left, result)
        result.append(node.bus_number)
        self.inorder_sorted(node.right, result)
        return result

    def display_sorted(self):
        ordered = self.inorder_sorted()
        if not ordered:
            print("BST is empty.")
            return
        print("\n----- BUSES SORTED BY BUS NUMBER (BST inorder) -----")
        print(" -> ".join(ordered))
        print("------------------------------------------------------\n")


# ==========================================================================
# 3. GRAPH (ADJACENCY LIST)  ->  Bus stop network
# ==========================================================================

class Graph:
    """
    Undirected graph representing the transportation network.
    Bus stops are vertices; a route between two consecutive stops is an
    edge. Edge weight represents distance (defaults to 1 "hop").
    """

    def __init__(self):
        self.adjacency = {}   # stop_name -> list of (neighbor_stop, distance)

    # ---- Add a stop (vertex) ----
    def add_stop(self, stop):
        if stop not in self.adjacency:
            self.adjacency[stop] = []

    # ---- Add an edge (route) between two stops ----
    def add_edge(self, stop_a, stop_b, distance=1):
        self.add_stop(stop_a)
        self.add_stop(stop_b)
        if not any(neighbor == stop_b for neighbor, _ in self.adjacency[stop_a]):
            self.adjacency[stop_a].append((stop_b, distance))
        if not any(neighbor == stop_a for neighbor, _ in self.adjacency[stop_b]):
            self.adjacency[stop_b].append((stop_a, distance))

    # ---- BFS: explore stops level by level ----
    def bfs(self, start):
        """Returns the list of stops in the order BFS visits them."""
        if start not in self.adjacency:
            print(f"[!] Stop '{start}' not found in the network.")
            return []

        visited = {start}
        order = []
        queue = deque([start])

        while queue:
            stop = queue.popleft()
            order.append(stop)
            for neighbor, _ in self.adjacency[stop]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        return order

    # ---- BFS shortest path (fewest stops) between source and destination ----
    def shortest_route_bfs(self, source, destination):
        if source not in self.adjacency or destination not in self.adjacency:
            print("[!] Source or destination stop not found in the network.")
            return None

        visited = {source}
        parent = {source: None}
        queue = deque([source])

        while queue:
            stop = queue.popleft()
            if stop == destination:
                break
            for neighbor, _ in self.adjacency[stop]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    parent[neighbor] = stop
                    queue.append(neighbor)

        if destination not in visited:
            return None

        # Reconstruct path by walking backward through parents
        path = []
        node = destination
        while node is not None:
            path.append(node)
            node = parent[node]
        path.reverse()
        return path

    # ---- DFS: explore one route deeply, recursively ----
    def dfs(self, start, visited=None, order=None):
        """Returns the list of stops in the order DFS visits them."""
        if start not in self.adjacency:
            print(f"[!] Stop '{start}' not found in the network.")
            return []

        if visited is None:
            visited = set()
        if order is None:
            order = []

        visited.add(start)
        order.append(start)

        for neighbor, _ in self.adjacency[start]:
            if neighbor not in visited:
                self.dfs(neighbor, visited, order)

        return order

    # ---- DFS with backtracking: find ONE alternative route ----
    def find_route_dfs(self, source, destination, visited=None, path=None):
        """
        Explores a route deeply; if it hits a dead end it backtracks and
        tries another stop, until it either reaches the destination or
        exhausts all options. Returns a list of stops (the route), or
        None if no route exists.
        """
        if source not in self.adjacency or destination not in self.adjacency:
            print("[!] Source or destination stop not found in the network.")
            return None

        if visited is None:
            visited = set()
        if path is None:
            path = []

        visited.add(source)
        path.append(source)

        if source == destination:
            return list(path)

        for neighbor, _ in self.adjacency[source]:
            if neighbor not in visited:
                result = self.find_route_dfs(destination=destination, source=neighbor,
                                              visited=visited, path=path)
                if result:
                    return result

        # Dead end -> backtrack
        path.pop()
        return None

    # ---- Dijkstra: shortest route by total distance (weighted) ----
    def shortest_route_dijkstra(self, source, destination):
        """Returns (path, total_distance), or (None, None) if unreachable."""
        if source not in self.adjacency or destination not in self.adjacency:
            print("[!] Source or destination stop not found in the network.")
            return None, None

        dist = {stop: float("inf") for stop in self.adjacency}
        parent = {source: None}
        dist[source] = 0
        heap = [(0, source)]

        while heap:
            d, stop = heapq.heappop(heap)
            if d > dist[stop]:
                continue                      # stale heap entry
            if stop == destination:
                break
            for neighbor, weight in self.adjacency[stop]:
                new_d = d + weight
                if new_d < dist[neighbor]:
                    dist[neighbor] = new_d
                    parent[neighbor] = stop
                    heapq.heappush(heap, (new_d, neighbor))

        if dist[destination] == float("inf"):
            return None, None

        path = []
        node = destination
        while node is not None:
            path.append(node)
            node = parent[node]
        path.reverse()
        return path, dist[destination]

    # ---- Connected components: groups of stops that can reach each other ----
    def connected_components(self):
        visited = set()
        components = []
        for stop in self.adjacency:
            if stop not in visited:
                group = self.bfs(stop)
                visited.update(group)
                components.append(group)
        return components

    # ---- Display the adjacency list ----
    def display_network(self):
        if not self.adjacency:
            print("Graph is empty.")
            return
        print("\n----- BUS STOP NETWORK (adjacency list) -----")
        for stop, neighbors in self.adjacency.items():
            neighbor_text = ", ".join(f"{n}({d})" for n, d in neighbors) or "-"
            print(f"{stop:15s} -> {neighbor_text}")
        print("------------------------------------------------\n")


# ==========================================================================
# SEEDING PHASE 2 STRUCTURES FROM PHASE 1 DATA
# ==========================================================================

def seed_binary_tree(tree, bus_list):
    """Loads every bus number from the Phase 1 Linked List into the tree."""
    current = bus_list.head
    while current:
        tree.insert(current.bus_number)
        current = current.next


def seed_bst(bst, bus_list):
    """Loads every bus record from the Phase 1 Linked List into the BST.
    The initial tree is rooted at B103 so the BST shows a clear, balanced
    parent structure instead of starting from the smallest bus number.
    """
    numbers = []
    current = bus_list.head
    while current:
        numbers.append(current.bus_number)
        current = current.next

    numbers = sorted(numbers)
    if "B103" in numbers:
        insertion_order = ["B103"] + [n for n in numbers if n != "B103"]
    else:
        insertion_order = numbers

    for bus_number in insertion_order:
        bus = bus_list.find_bus(bus_number)
        bst.insert(bus_number, bus)


def seed_graph(graph, bus_list):
    """
    Builds the bus-stop network from the stops listed on each bus's
    route in Phase 1 (consecutive stops on a route become connected
    edges). Distance defaults to 1 "hop" between consecutive stops.
    """
    current = bus_list.head
    while current:
        stops = current.stops
        for stop in stops:
            graph.add_stop(stop)
        for i in range(len(stops) - 1):
            graph.add_edge(stops[i], stops[i + 1], 1)
        current = current.next


def buses_serving_stop(bus_list, stop):
    """Returns the bus numbers (from the Phase 1 Linked List) that stop at `stop`."""
    result = []
    current = bus_list.head
    while current:
        if stop in current.stops:
            result.append(current.bus_number)
        current = current.next
    return result


# ==========================================================================
# STREAMLIT USER INTERFACE
# ==========================================================================

st.set_page_config(page_title="Data-Driven Student Transportation And Route Optimization System", layout="wide")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def call(fn, *args, **kwargs):
    """Runs a phase1/phase2 method (which print()s) and returns
    (return_value, printed_text) so the text can be shown in the UI."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        result = fn(*args, **kwargs)
    return result, buf.getvalue().strip()


def show(text):
    """Shows captured print output as a success or warning message."""
    if not text:
        return
    for line in text.splitlines():
        if line.startswith("[!]"):
            st.warning(line)
        else:
            st.success(line)


def build_phase2_from_buses():
    """(Re)builds the Phase 2 structures from the Phase 1 bus records."""
    tree, bst, graph = BinaryTree(), BusBST(), Graph()
    seed_binary_tree(tree, st.session_state.bus_list)
    seed_bst(bst, st.session_state.bus_list)
    seed_graph(graph, st.session_state.bus_list)
    st.session_state.tree = tree
    st.session_state.bst = bst
    st.session_state.graph = graph


def init_state():
    if "bus_list" in st.session_state:
        return
    bus_list = BusLinkedList()
    queue = StudentPriorityQueue()
    history = RouteHistoryStack()
    call(seed_sample_data, bus_list, queue, history)   # silence seed prints
    st.session_state.bus_list = bus_list
    st.session_state.queue = queue
    st.session_state.history = history
    build_phase2_from_buses()


def bus_numbers():
    nums, node = [], st.session_state.bus_list.head
    while node:
        nums.append(node.bus_number)
        node = node.next
    return nums


def bus_rows():
    rows, node = [], st.session_state.bus_list.head
    while node:
        rows.append({
            "Bus No": node.bus_number,
            "Route": node.route,
            "Stops": ", ".join(node.stops),
            "Timing": node.timing,
            "Fare": node.fare,
            "Occupancy": f"{node.occupancy}/{node.capacity}",
        })
        node = node.next
    return rows


init_state()
bus_list = st.session_state.bus_list
queue = st.session_state.queue
history = st.session_state.history

st.title("Data-Driven Student Transportation And Route Optimization System")

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(135deg, #07182a 0%, #0f1d2e 30%, #13263d 100%);
            color: #eaf2ff;
        }
        .stApp > header,
        [data-testid="stHeader"] {
            background: linear-gradient(135deg, #07182a 0%, #0f1d2e 30%, #13263d 100%);
            box-shadow: none;
            border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        }
        .stApp [data-testid="stToolbar"] {
            background: rgba(7, 24, 42, 0.9);
        }
        .main .block-container {
            padding-top: 2rem;
            color: #edf5ff;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
            background: rgba(15,23,42,0.6);
            border-radius: 12px;
            padding: 6px;
        }
        .stTabs [data-baseweb="tab"] {
            background: rgba(30,41,59,0.8);
            border-radius: 10px;
            color: #eaf2ff;
            padding: 0.6rem 1rem;
        }
        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, #2563eb, #7c3aed);
            color: white;
        }
        .stTextInput label,
        .stNumberInput label,
        .stSelectbox label,
        .stTextArea label,
        .stDateInput label,
        .stRadio label,
        .stCheckbox label,
        .stMarkdown h1,
        .stMarkdown h2,
        .stMarkdown h3,
        .stMarkdown p,
        .stMarkdown li,
        .stCaption,
        .stSubheader,
        .stHeader,
        .stDataFrame,
        .stButton button,
        .stTabs [data-baseweb="tab"],
        [data-testid="stExpander"] summary,
        [data-testid="stSidebar"] *,
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"],
        [data-testid="stMarkdownContainer"] {
            color: #edf5ff !important;
        }
        .stTextInput input,
        .stNumberInput input,
        .stSelectbox div[role="combobox"],
        .stTextArea textarea,
        .stDateInput input,
        .stSelectbox [data-testid="stBaseButton-secondary"],
        .stSelectbox [data-testid="stBaseButton-primary"] {
            background: rgba(241, 245, 249, 0.96) !important;
            color: #0f172a !important;
            border: 1px solid rgba(148, 163, 184, 0.6) !important;
        }
        .stTextInput input::placeholder,
        .stNumberInput input::placeholder,
        .stTextArea textarea::placeholder,
        .stSelectbox [role="button"] * {
            color: rgba(15, 23, 42, 0.65) !important;
        }
        .stButton button,
        .stDownloadButton button,
        .stFormSubmitButton button,
        button[kind="primary"],
        button[kind="secondary"] {
            background: rgba(255,255,255,0.92);
            color: #0f172a !important;
            border: 1px solid rgba(148, 163, 184, 0.7);
        }
        .stButton button * {
            color: #0f172a !important;
        }
        [data-testid="stExpander"] {
            background: rgba(15,23,42,0.6);
            border: 1px solid rgba(148,163,184,0.2);
            border-radius: 12px;
        }
        [data-testid="stExpander"] .streamlit-expanderHeader {
            color: #edf5ff !important;
        }
        .metric-card {
            background: rgba(15,23,42,0.7);
            border: 1px solid rgba(96,165,250,0.2);
            border-radius: 14px;
            padding: 0.8rem 1rem;
        }
        div[data-testid="stMetric"] > div {
            background: rgba(15,23,42,0.7);
            border: 1px solid rgba(96,165,250,0.2);
            border-radius: 14px;
            padding: 0.8rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Controls")
    if st.button("Reset everything to sample data"):
        for key in ["bus_list", "queue", "history", "tree", "bst", "graph"]:
            st.session_state.pop(key, None)
        st.rerun()
    st.caption("Phase 1: linked list, priority queue, stack, recursion, "
               "infix to postfix.\n\nPhase 2: binary tree, BST, graph.\n\n"
               "Phase 3: search and sort.\n\nPhase 4: greedy, knapsack, backtracking.")

tabs = st.tabs([
    "Buses", "Waiting Queue", "Route History", "Recursion", "Route Score",
    "Binary Tree", "BST", "Graph", "Search & Sort", "Optimization",
])

# --------------------------------------------------------------------------
# PHASE 1: Buses (Linked List)
# --------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Bus records (Linked List)")
    c1, c2 = st.columns(2)

    with c1:
        with st.form("add_bus", clear_on_submit=True):
            st.markdown("**Add a bus**")
            number = st.text_input("Bus number")
            route = st.text_input("Route")
            stops = st.text_input("Stops (comma separated)")
            timing = st.text_input("Timing", placeholder="08:00 AM")
            fare = st.number_input("Fare", min_value=0, step=1)
            capacity = st.number_input("Capacity", min_value=1, step=1, value=40)
            if st.form_submit_button("Add bus"):
                stop_list = [s.strip() for s in stops.split(",") if s.strip()]
                if not number.strip() or not stop_list:
                    st.warning("[!] Bus number and at least one stop are required.")
                else:
                    _, out = call(bus_list.add_bus, number.strip(), route.strip(),
                                  stop_list, timing.strip(), int(fare), int(capacity))
                    show(out)
                    new_bus = bus_list.find_bus(number.strip())
                    if new_bus and "added successfully" in out:
                        # keep Phase 2 structures in sync with the new bus
                        st.session_state.tree.insert(new_bus.bus_number)
                        st.session_state.bst.insert(new_bus.bus_number, new_bus)
                        for s in new_bus.stops:
                            st.session_state.graph.add_stop(s)
                        for a, b in zip(new_bus.stops, new_bus.stops[1:]):
                            st.session_state.graph.add_edge(a, b, 1)

    with c2:
        st.markdown("**Remove a bus**")
        nums = bus_numbers()
        if nums:
            to_remove = st.selectbox("Bus to remove", nums, key="rm_bus")
            if st.button("Remove bus"):
                _, out = call(bus_list.remove_bus, to_remove)
                build_phase2_from_buses()   # BST has no delete, so rebuild
                show(out)
                st.rerun()

        st.markdown("**Search for a bus**")
        q = st.text_input("Bus number", key="search_bus")
        if q:
            found = bus_list.find_bus(q.strip())
            if found:
                st.info(str(found))
            else:
                st.warning("[!] Bus not found.")
    rows = bus_rows()
    if rows:
        safe_dataframe(rows, width="stretch", hide_index=True)
    else:
        st.info("No bus records available.")

# --------------------------------------------------------------------------
# PHASE 1: Waiting Queue (Priority Queue)
# --------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Student waiting queue (Priority Queue)")
    st.caption("Longer travel distance = higher priority. Ties go to whoever arrived first.")
    c1, c2 = st.columns(2)

    with c1:
        with st.form("add_student", clear_on_submit=True):
            st.markdown("**Add a waiting student**")
            sid = st.text_input("Student ID")
            source = st.text_input("Source")
            dest = st.text_input("Destination", value="College")
            dist = st.number_input("Travel distance (km)", min_value=0.0, step=0.5)
            wtime = st.text_input("Waiting since", placeholder="08:05 AM")
            if st.form_submit_button("Add student"):
                if not sid.strip():
                    st.warning("[!] Student ID is required.")
                else:
                    _, out = call(queue.enqueue,
                                  Student(sid.strip(), source.strip(), dest.strip(),
                                          dist, wtime.strip()))
                    show(out)

    with c2:
        st.markdown("**Allot seat to next priority student**")
        nums = bus_numbers()
        if nums:
            target = st.selectbox("Bus", nums, key="allot_bus")
            if st.button("Allot seat"):
                if bus_list.has_free_seat(target):
                    student, out = call(queue.dequeue)
                    show(out)
                    if student:
                        bus_list.update_occupancy(target, +1)
                else:
                    st.warning("[!] Selected bus has no free seats.")
        nxt = queue.peek()
        if nxt:
            st.info(f"Next in line: {nxt}")

    ordered = sorted(queue.queue,
                     key=lambda n: (-n.student.travel_distance, n.arrival_order))
    if ordered:
        safe_dataframe(
            [{"Rank": i, "Student": n.student.student_id,
              "From": n.student.source, "To": n.student.destination,
              "Distance (km)": n.student.travel_distance,
              "Waiting since": n.student.waiting_time}
             for i, n in enumerate(ordered, start=1)],
            width="stretch", hide_index=True)
    else:
        st.info("No students currently waiting.")

# --------------------------------------------------------------------------
# PHASE 1: Route History (Stack)
# --------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Route search history (Stack)")
    c1, c2 = st.columns(2)
    with c1:
        with st.form("push_route", clear_on_submit=True):
            new_route = st.text_input("Route searched / selected")
            if st.form_submit_button("Push route"):
                if new_route.strip():
                    _, out = call(history.push_route, new_route.strip())
                    show(out)
                else:
                    st.warning("[!] Enter a route.")
    with c2:
        st.markdown("**Backtrack**")
        if st.button("Pop (backtrack to previous route)"):
            _, out = call(history.pop_route)
            show(out)

    if history.is_empty():
        st.info("No route search history available.")
    else:
        st.markdown("**Most recent first**")
        for i, r in enumerate(reversed(history.stack), start=1):
            st.write(f"{i}. {r}")

# --------------------------------------------------------------------------
# PHASE 1: Recursion
# --------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Recursive helpers on the bus linked list")
    c1, c2 = st.columns(2)
    c1.metric("Total buses (recursive)", recursive_count_buses(bus_list.head))
    c2.metric("Total occupancy (recursive)", recursive_total_occupancy(bus_list.head))

    if st.button("Recursively display all buses"):
        rows = []
        node = bus_list.head
        while node:
            rows.append({
                "Bus": node.bus_number,
                "Route": node.route,
                "Stops": ", ".join(node.stops),
                "Timing": node.timing,
                "Fare": node.fare,
                "Capacity": node.capacity,
                "Occupancy": node.occupancy,
            })
            node = node.next
        st.markdown(_as_text_table(rows), unsafe_allow_html=False)

    rq = st.text_input("Recursive search: bus number", key="rec_search")
    if rq:
        f = recursive_search(bus_list.head, rq.strip())
        if f:
            st.info(str(f))
        else:
            st.warning("[!] Bus not found.")
# --------------------------------------------------------------------------
# PHASE 1: Route score (Stack application: infix -> postfix)
# --------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Route score (infix to postfix using a stack)")
    nums = bus_numbers()
    if not nums:
        st.info("Add a bus first.")
    else:
        chosen = st.selectbox("Bus", nums, key="score_bus")
        bus = bus_list.find_bus(chosen)
        c1, c2, c3 = st.columns(3)
        fare_v = c1.number_input("fare", value=float(bus.fare) if str(bus.fare).replace('.', '', 1).isdigit() else 0.0)
        cap_v = c2.number_input("capacity", value=float(bus.capacity))
        occ_v = c3.number_input("occupancy", value=float(bus.occupancy))
        expr = st.text_input("Formula", value="fare + (capacity - occupancy) * 2",
                             help="Variables: fare, capacity, occupancy, stops")
        if st.button("Calculate"):
            try:
                postfix = infix_to_postfix(expr)
                score = evaluate_postfix(postfix, {
                    "fare": fare_v, "capacity": cap_v, "occupancy": occ_v,
                    "stops": float(len(bus.stops)),
                })
                st.success(f"Postfix: {postfix}")
                st.metric(f"Route score for Bus {chosen}", score)
            except (ValueError, ZeroDivisionError) as e:
                st.error(str(e))

# --------------------------------------------------------------------------
# PHASE 2: Binary Tree
# --------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Binary tree (level-order insertion)")
    tree = st.session_state.tree
    with st.form("tree_insert", clear_on_submit=True):
        val = st.text_input("Bus number to insert")
        if st.form_submit_button("Insert"):
            if val.strip():
                tree.insert(val.strip())
                st.success(f"[+] '{val.strip()}' inserted into binary tree.")
    if tree.root is None:
        st.info("Tree is empty.")
    else:
        traversal_mode = st.selectbox("Traversal view", ["Preorder", "Inorder", "Postorder"], index=0)
        traversal_map = {
            "Preorder": tree.preorder(),
            "Inorder": tree.inorder(),
            "Postorder": tree.postorder(),
        }
        order = traversal_map[traversal_mode]
        st.write(f"**{traversal_mode}:**", " -> ".join(order))
        if traversal_mode != "Inorder":
            st.write("**Inorder:**", " -> ".join(tree.inorder()))
        if traversal_mode != "Preorder":
            st.write("**Preorder:**", " -> ".join(tree.preorder()))
        if traversal_mode != "Postorder":
            st.write("**Postorder:**", " -> ".join(tree.postorder()))
        st.graphviz_chart(phase2.tree_dot(tree.root, mode="binary", highlight=order))

# --------------------------------------------------------------------------
# PHASE 2: BST
# --------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Binary search tree (search by bus number)")
    bst = st.session_state.bst
    nums = bus_numbers()
    c1, c2 = st.columns(2)
    with c1:
        if nums:
            pick = st.selectbox("Insert a bus from the records", nums, key="bst_pick")
            if st.button("Insert into BST"):
                _, out = call(bst.insert, pick, bus_list.find_bus(pick))
                show(out or f"[+] Bus {pick} inserted into BST.")
    with c2:
        sq = st.text_input("Search BST by bus number", key="bst_search")
        highlight = None
        if sq:
            cleaned = sq.strip()
            f = bst.search(cleaned)
            if f:
                st.info(f"Bus {cleaned} found: {f}")
                highlight = [cleaned]
            else:
                st.warning("[!] Bus not found in BST.")
    ordered_nums = bst.inorder_sorted()
    if ordered_nums:
        st.write("**Sorted (inorder):**", " -> ".join(ordered_nums))
        st.graphviz_chart(phase2.tree_dot(bst.root, mode="bst", highlight=highlight))
    else:
        st.info("BST is empty.")

# --------------------------------------------------------------------------
# PHASE 2: Graph
# --------------------------------------------------------------------------
with tabs[7]:
    st.subheader("Dynamic transport graph")
    graph = st.session_state.graph
    stops_list = list(graph.adjacency.keys())

    metric_cols = st.columns(3)
    metric_cols[0].metric("Stops", len(stops_list))
    metric_cols[1].metric("Routes", sum(len(v) for v in graph.adjacency.values()) // 2)
    metric_cols[2].metric("Connected groups", len(graph.connected_components()))

    c1, c2 = st.columns(2)
    with c1:
        with st.form("add_stop", clear_on_submit=True):
            new_stop = st.text_input("New bus stop")
            if st.form_submit_button("Add stop") and new_stop.strip():
                graph.add_stop(new_stop.strip())
                st.success(f"[+] Stop '{new_stop.strip()}' added.")
                st.rerun()
    with c2:
        with st.form("add_edge", clear_on_submit=True):
            ea = st.text_input("First stop")
            eb = st.text_input("Second stop")
            ed = st.number_input("Distance", min_value=1, value=1, step=1)
            if st.form_submit_button("Add route") and ea.strip() and eb.strip():
                graph.add_edge(ea.strip(), eb.strip(), int(ed))
                st.success(f"[+] Route added: {ea.strip()} <-> {eb.strip()} ({int(ed)})")
                st.rerun()

    stops_list = list(graph.adjacency.keys())
    result_path = None
    view_mode = st.selectbox(
        "Graph view",
        ["Transport network", "BFS shortest path", "Dijkstra route", "Connectivity map"],
        index=0,
    )

    if len(stops_list) >= 2:
        s1, s2 = st.columns(2)
        src = s1.selectbox("Source stop", stops_list, key="g_src")
        dst = s2.selectbox("Destination stop", stops_list, index=len(stops_list) - 1, key="g_dst")

        b1, b2, b3 = st.columns(3)
        if b1.button("Shortest route (BFS, fewest stops)"):
            p = graph.shortest_route_bfs(src, dst)
            if p:
                result_path = p
                st.success("BFS: " + " -> ".join(p))
            else:
                st.warning("[!] No route found.")
        if b2.button("Shortest route (Dijkstra, distance)"):
            p, total = graph.shortest_route_dijkstra(src, dst)
            if p:
                result_path = p
                st.success("Dijkstra: " + " -> ".join(p) + f"  (total distance {total})")
            else:
                st.warning("[!] No route found.")
        if b3.button("Route with backtracking (DFS)"):
            p = graph.find_route_dfs(src, dst)
            if p:
                result_path = p
                st.success("DFS: " + " -> ".join(p))
            else:
                st.warning("[!] No route found.")

    if stops_list:
        t1, t2 = st.columns(2)
        start = t1.selectbox("Traversal start", stops_list, key="g_start")
        if t1.button("BFS traversal"):
            st.info("BFS order: " + " -> ".join(graph.bfs(start)))
        if t1.button("DFS traversal"):
            st.info("DFS order: " + " -> ".join(graph.dfs(start)))

        if t2.button("Check connectivity"):
            comps = graph.connected_components()
            if len(comps) == 1:
                st.success("Network is fully connected.")
            else:
                st.warning(f"Network has {len(comps)} disconnected groups:")
                for i, g in enumerate(comps, start=1):
                    st.write(f"Group {i}: {', '.join(g)}")

        chosen_stop = t2.selectbox("Which buses serve this stop?", stops_list, key="g_stop")
        served = buses_serving_stop(bus_list, chosen_stop)
        t2.write(", ".join(served) if served else "No buses serve this stop.")

        if view_mode == "BFS shortest path" and result_path:
            graph_view = "network"
            highlight = result_path
        elif view_mode == "Dijkstra route" and result_path:
            graph_view = "network"
            highlight = result_path
        elif view_mode == "Connectivity map":
            graph_view = "connectivity"
            highlight = []
        else:
            graph_view = "network"
            highlight = result_path or []

        st.graphviz_chart(phase2.graph_dot(graph, highlight=highlight, mode=graph_view))

        with st.expander("Adjacency list"):
            for stop, nbrs in graph.adjacency.items():
                st.write(f"**{stop}** -> " + (", ".join(f"{n} ({d})" for n, d in nbrs) or "-"))
    else:
        st.info("Graph is empty.")

# --------------------------------------------------------------------------
# PHASE 3: Search & Sort dashboard
# --------------------------------------------------------------------------
with tabs[8]:
    phase3.render(bus_list, queue)

# --------------------------------------------------------------------------
# PHASE 4: Optimization dashboard
# --------------------------------------------------------------------------
with tabs[9]:
    phase4.render(bus_list, queue)