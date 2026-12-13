"""
Phase 1 module for the Student Transportation System.
This file keeps the linked list, priority queue, stack, recursion,
and infix-to-postfix logic isolated from the visual Phase 2 interface.
"""

import itertools


# ==========================================================================
# 1. LINKED LIST  ->  Bus Records
# ==========================================================================

class BusNode:
    """A single node in the Bus Linked List. Represents one bus."""

    def __init__(self, bus_number, route, stops, timing, fare, capacity):
        self.bus_number = bus_number
        self.route = route
        self.stops = stops
        self.timing = timing
        self.fare = fare
        self.capacity = capacity
        self.occupancy = 0
        self.next = None

    def __str__(self):
        return (
            f"Bus No: {self.bus_number} | Route: {self.route} | "
            f"Stops: {', '.join(self.stops)} | Timing: {self.timing} | "
            f"Fare: {self.fare} | Occupancy: {self.occupancy}/{self.capacity}"
        )


class BusLinkedList:
    """Singly Linked List that dynamically stores/manages bus records."""

    def __init__(self):
        self.head = None
        self.size = 0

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

    def find_bus(self, bus_number):
        current = self.head
        while current:
            if current.bus_number == bus_number:
                return current
            current = current.next
        return None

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

    def has_free_seat(self, bus_number):
        bus = self.find_bus(bus_number)
        return bus is not None and bus.occupancy < bus.capacity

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

    def __init__(self, student_id, source, destination, travel_distance, waiting_time, priority_level=None):
        self.student_id = student_id
        self.source = source
        self.destination = destination
        self.travel_distance = travel_distance
        self.waiting_time = waiting_time
        self.priority_level = priority_level

    def __str__(self):
        return (
            f"Student ID: {self.student_id} | {self.source} -> "
            f"{self.destination} | Distance: {self.travel_distance} km | "
            f"Waiting since: {self.waiting_time}"
        )


class PriorityQueueNode:
    """Internal node used by the array-based Priority Queue."""

    def __init__(self, student, arrival_order):
        self.student = student
        self.arrival_order = arrival_order


class StudentPriorityQueue:
    """Priority Queue implemented with a simple list (max-priority-first)."""

    def __init__(self):
        self.queue = []
        self._counter = itertools.count()

    def is_empty(self):
        return len(self.queue) == 0

    def enqueue(self, student):
        order = next(self._counter)
        node = PriorityQueueNode(student, order)
        self.queue.append(node)
        print(f"[+] Student {student.student_id} added to waiting queue (distance={student.travel_distance} km).")

    def dequeue(self):
        if self.is_empty():
            print("[!] No students waiting.")
            return None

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
        print(f"[>] Student {node.student.student_id} allotted a seat (distance={node.student.travel_distance} km).")
        return node.student

    def peek(self):
        if self.is_empty():
            return None
        best = max(self.queue, key=lambda n: (n.student.travel_distance, -n.arrival_order))
        return best.student

    def display_all(self):
        if self.is_empty():
            print("No students currently waiting.")
            return
        ordered = sorted(self.queue, key=lambda n: (-n.student.travel_distance, n.arrival_order))
        print("\n----- STUDENT WAITING QUEUE (priority order) -----")
        for rank, node in enumerate(ordered, start=1):
            print(f"{rank}. {node.student}")
        print("----------------------------------------------------\n")


# ==========================================================================
# 3. STACK  ->  Route Search / Selection History
# ==========================================================================

class RouteHistoryStack:
    """Stack (LIFO) used to store recently searched/selected routes."""

    def __init__(self):
        self.stack = []

    def is_empty(self):
        return len(self.stack) == 0

    def push_route(self, route):
        self.stack.append(route)
        print(f"[+] Route pushed to history: {route}")

    def pop_route(self):
        if self.is_empty():
            print("[!] Route history is empty.")
            return None
        route = self.stack.pop()
        print(f"[<] Backtracked from route: {route}")
        return route

    def peek_route(self):
        if self.is_empty():
            return None
        return self.stack[-1]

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
    """Recursively counts how many bus nodes exist from `node` onward."""
    if node is None:
        return 0
    return 1 + recursive_count_buses(node.next)


def recursive_display(node):
    """Recursively prints every bus record from `node` onward."""
    if node is None:
        return
    print(node)
    recursive_display(node.next)


def recursive_search(node, bus_number):
    """Recursively searches for a bus by bus_number starting at `node`."""
    if node is None:
        return None
    if node.bus_number == bus_number:
        return node
    return recursive_search(node.next, bus_number)


def recursive_total_occupancy(node):
    """Recursively sums the occupancy across all buses from `node` onward."""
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
    """Converts an infix expression string to postfix notation using a stack."""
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
            while (
                not operator_stack.is_empty()
                and operator_stack.peek() != "("
                and _precedence(operator_stack.peek()) >= _precedence(token)
            ):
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
# MENU INPUT HELPER (used by tests and CLI demos)
# ==========================================================================

def read_menu_choice(prompt="Enter your choice: "):
    while True:
        raw = input(prompt).strip()
        if raw == "":
            print("[!] Please enter a number.")
            continue
        try:
            return int(raw)
        except ValueError:
            print("[!] Invalid choice. Please enter a number.")
