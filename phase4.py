"""
==========================================================================
PHASE 4: BASIC ALGORITHMIC PROBLEM SOLVING FOR DATA OPTIMIZATION
==========================================================================
Chosen approach: GREEDY (one problem, as required by the syllabus).

Problem: the college has a limited daily budget (in rupees) to run buses.
Which buses should be run so that the most waiting students get a seat?

Cost of a bus = what it costs the college to run it for a day
    (fixed cost for driver/maintenance + fuel cost for each stop).
    This is NOT the ticket fare students pay.

Greedy choice: always pick the affordable bus with the best
(students it can seat) / (its running cost) ratio.

Workflow shown in the app:
    1. Work out running cost + demand from the Phase 1 data
    2. Solve the problem with the greedy algorithm (step by step)
    3. Allocate waiting students to the chosen buses (priority order)
    4. Display the decision / result
    5. Test the algorithm on known cases

Use in app.py:   import phase4   ...   phase4.render(bus_list, queue)
==========================================================================
"""

import math

import phase3                      # reuses bus_dataset / student_dataset / clean_rows

st = None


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
    """Apply visible borders only to data tables, leaving other Streamlit controls alone."""
    if frame is None:
        return None
    try:
        import pandas as pd
    except ImportError:
        return frame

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
    """Render each table with a clear visible grid while keeping the app theme and logic intact."""
    if st is None:
        return None
    try:
        st.markdown(_table_css(), unsafe_allow_html=True)
        styled = _table_style(data)
        if styled is None:
            return None
        return st.dataframe(styled, **kwargs)
    except (ImportError, OSError, TypeError, ValueError):
        st.markdown(_table_css(), unsafe_allow_html=True)
        return st.markdown(_as_text_table(data), unsafe_allow_html=False)

# Default running-cost assumptions (rupees per bus per day). Editable in the app.
DEFAULT_BASE_COST = 1500           # driver, maintenance, insurance
DEFAULT_COST_PER_STOP = 250        # fuel and wear for each stop on the route


def _norm(text):
    return str(text).strip().lower()


# ==========================================================================
# 1. DATASET PREPARATION  (Phase 1 data -> items for the greedy algorithm)
# ==========================================================================

def running_cost(stops, base_cost=DEFAULT_BASE_COST, cost_per_stop=DEFAULT_COST_PER_STOP):
    """Daily running cost of a bus = fixed cost + fuel cost for each stop."""
    return base_cost + cost_per_stop * len(stops)


def bus_demand(bus_rows, student_rows, base_cost=DEFAULT_BASE_COST,
               cost_per_stop=DEFAULT_COST_PER_STOP):
    # For every bus work out:
    #   cost    = daily running cost of the bus (fixed cost + fuel per stop)
    #   benefit = min(free seats, students waiting at the bus stops)
    items = []
    for b in bus_rows:
        stops = {_norm(s) for s in b["stops"]}
        waiting = sum(1 for s in student_rows if _norm(s["source"]) in stops)
        items.append({
            "name": b["bus_number"],
            "stops": len(b["stops"]),
            "cost": running_cost(b["stops"], base_cost, cost_per_stop),
            "free_seats": b["free_seats"],
            "waiting_at_stops": waiting,
            "benefit": min(max(b["free_seats"], 0), waiting),
        })
    return items


# ==========================================================================
# 2. GREEDY ALGORITHM  ->  choose buses within a budget
# ==========================================================================

class GreedySelection(list):
    """List-like result that stays compatible with both the app and the tests."""

    def __init__(self, chosen_items, total_cost, total_benefit, steps):
        super().__init__(chosen_items)
        self._meta = {
            "selected": [item["name"] for item in chosen_items],
            "total_cost": total_cost,
            "total_benefit": total_benefit,
            "steps": steps,
        }

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._meta[key]
        return super().__getitem__(key)

    def __contains__(self, item):
        return super().__contains__(item)

    def get(self, key, default=None):
        return self._meta.get(key, default)

    def keys(self):
        return self._meta.keys()

    def values(self):
        return self._meta.values()

    def items(self):
        return self._meta.items()


def greedy_select_buses(items, budget):
    """
    Greedy choice: sort buses by benefit/cost (highest first), then take each
    bus if it still fits in the remaining budget. Buses with no benefit are
    ignored; free buses (cost 0) are always taken.

    Returns a list-like result that also supports dict-style access like
    result["selected"] and result["total_cost"].
    """
    candidates = []
    for it in items:
        if it["benefit"] <= 0:
            continue
        ratio = math.inf if it["cost"] <= 0 else it["benefit"] / it["cost"]
        candidates.append((ratio, it))
    candidates.sort(key=lambda p: (-p[0], -p[1]["benefit"], p[1]["cost"]))

    chosen, remaining, steps = [], float(budget), []
    for ratio, it in candidates:
        fits = it["cost"] <= remaining
        steps.append({
            "Bus": it["name"],
            "Benefit (students)": it["benefit"],
            "Running cost (Rs)": it["cost"],
            "Students per Rs 1000": "free" if ratio == math.inf else round(ratio * 1000, 2),
            "Budget left before (Rs)": round(remaining, 2),
            "Decision": "Taken" if fits else "Skipped (over budget)",
        })
        if fits:
            chosen.append(it)
            remaining -= it["cost"]

    result = GreedySelection(
        chosen_items=chosen,
        total_cost=sum(c["cost"] for c in chosen),
        total_benefit=sum(c["benefit"] for c in chosen),
        steps=steps,
    )
    return result


# ==========================================================================
# 3. USING THE DECISION  ->  seat waiting students on the chosen buses
# ==========================================================================

def allocate_students(students_in_priority_order, buses, selected_names):
    """
    Students are served in priority order (the Phase 1 rule). Each takes the
    first selected bus that stops at their source and still has a free seat.
    Does not change any real data. Returns one result row per student.
    """
    chosen = [b for b in buses if b["bus_number"] in set(selected_names)]
    free = {b["bus_number"]: max(b["free_seats"], 0) for b in chosen}
    rows = []
    for rank, s in enumerate(students_in_priority_order, start=1):
        serving = [b for b in chosen
                   if _norm(s["source"]) in {_norm(x) for x in b["stops"]}]
        bus = next((b["bus_number"] for b in serving if free[b["bus_number"]] > 0), None)
        if bus:
            free[bus] -= 1
            status = "Seat assigned"
        elif serving:
            status = "Selected bus is full"
        else:
            status = "No selected bus serves this stop"
        rows.append({"Priority": rank, "Student": s["student_id"], "From": s["source"],
                     "Distance (km)": s["distance"], "Bus": bus or "-", "Result": status})
    return rows


def knapsack_dp(items, capacity):
    """Solve a 0/1 knapsack problem with dynamic programming."""
    n = len(items)
    dp = [[0 for _ in range(capacity + 1)] for _ in range(n + 1)]
    take = [[False for _ in range(capacity + 1)] for _ in range(n + 1)]

    for i, item in enumerate(items, start=1):
        weight = item.get("weight", 0)
        value = item.get("value", 0)
        for c in range(capacity + 1):
            dp[i][c] = dp[i - 1][c]
            if weight <= c:
                candidate = dp[i - 1][c - weight] + value
                if candidate > dp[i][c]:
                    dp[i][c] = candidate
                    take[i][c] = True

    selected_names = []
    remaining_capacity = capacity
    for i in range(n, 0, -1):
        if take[i][remaining_capacity]:
            selected_names.append(items[i - 1]["name"])
            remaining_capacity -= items[i - 1].get("weight", 0)

    selected_names.reverse()
    return {
        "max_value": dp[n][capacity],
        "selected_names": selected_names,
    }


def solve_n_queens(n):
    """Return one valid n-queens placement as a list of row -> column indexes."""
    board = [-1] * n
    cols = set()
    diag1 = set()
    diag2 = set()

    def backtrack(row):
        if row == n:
            return True
        for col in range(n):
            if col in cols or row - col in diag1 or row + col in diag2:
                continue
            board[row] = col
            cols.add(col)
            diag1.add(row - col)
            diag2.add(row + col)
            if backtrack(row + 1):
                return True
            cols.remove(col)
            diag1.remove(row - col)
            diag2.remove(row + col)
            board[row] = -1
        return False

    if not backtrack(0):
        return None
    return board


# ==========================================================================
# 4. TESTING  ->  known cases for the final demonstration
# ==========================================================================

def run_self_tests():
    """Returns [(test name, passed), ...]."""
    tests = []
    items = [{"name": "A", "cost": 5, "benefit": 10},     # ratio 2.0
             {"name": "B", "cost": 4, "benefit": 6},      # ratio 1.5
             {"name": "C", "cost": 3, "benefit": 3}]      # ratio 1.0

    r = greedy_select_buses(items, 9)
    tests.append(("Takes the best ratio first, then next that fits (A, B)",
                  r["selected"] == ["A", "B"]))
    tests.append(("Total benefit is 16", r["total_benefit"] == 16))
    tests.append(("Never exceeds the budget", r["total_cost"] <= 9))
    tests.append(("Skips a bus that does not fit and continues",
                  greedy_select_buses(items, 8)["selected"] == ["A", "C"]))
    tests.append(("Zero budget selects nothing", greedy_select_buses(items, 0)["selected"] == []))
    tests.append(("Bus with no benefit is ignored",
                  greedy_select_buses([{"name": "Z", "cost": 1, "benefit": 0}], 5)["selected"] == []))
    tests.append(("Free bus is always taken",
                  greedy_select_buses([{"name": "F", "cost": 0, "benefit": 2}], 0)["selected"] == ["F"]))
    tests.append(("Running cost = fixed cost + fuel per stop",
                  running_cost(["a", "b", "c"], 1500, 250) == 2250))

    buses = [{"bus_number": "B1", "stops": ["X"], "free_seats": 1}]
    students = [{"student_id": "S1", "source": "X", "distance": 9},
                {"student_id": "S2", "source": "X", "distance": 5},
                {"student_id": "S3", "source": "Q", "distance": 2}]
    out = allocate_students(students, buses, ["B1"])
    tests.append(("Seat limit respected (only S1 seated)",
                  [o["Bus"] for o in out] == ["B1", "-", "-"]))
    return tests


# ==========================================================================
# 5. STREAMLIT USER INTERFACE  (the "Optimization" tab)
# ==========================================================================

def render(bus_list, queue):
    global st
    import streamlit as st

    st.subheader("Algorithmic optimization: greedy approach")
    st.caption("Problem: with a limited daily budget, which buses should run so that the "
               "most waiting students get a seat?")

    buses_all = phase3.bus_dataset(bus_list)
    students_all = phase3.student_dataset(queue)
    buses, _ = phase3.clean_rows(buses_all, ["bus_number", "fare", "free_seats"])
    students, _ = phase3.clean_rows(students_all, phase3.STUDENT_REQUIRED)

    if not buses:
        st.info("No usable bus records. Add buses in the Buses tab first.")
        return
    if not students:
        st.info("No waiting students. Add some in the Waiting Queue tab first.")
        return

    # ---------------- Step 1: running cost + demand ----------------
    st.markdown("#### Step 1: Running cost and demand")
    st.caption("Cost of a bus = what the college pays to run it for one day "
               "(not the ticket fare students pay).")
    c1, c2 = st.columns(2)
    base_cost = c1.number_input("Fixed cost per bus per day (Rs): driver, maintenance, insurance",
                                min_value=0, step=100, value=DEFAULT_BASE_COST, key="p4_base_cost")
    stop_cost = c2.number_input("Fuel cost per stop per day (Rs)",
                                min_value=0, step=50, value=DEFAULT_COST_PER_STOP, key="p4_stop_cost")

    items = bus_demand(buses, students, base_cost, stop_cost)
    safe_dataframe(
        [{"Bus": i["name"], "Stops": i["stops"], "Running cost (Rs/day)": i["cost"],
          "Free seats": i["free_seats"],
          "Students waiting at its stops": i["waiting_at_stops"],
          "Benefit (students it can seat)": i["benefit"]} for i in items],
        width="stretch", hide_index=True)
    st.caption("Running cost = fixed cost + fuel cost x number of stops. "
               "Benefit = smaller of the bus's free seats and the students waiting at its stops.")

    # ---------------- Step 2: greedy algorithm ----------------
    st.markdown("#### Step 2: Greedy selection")

    # Logical budget range: only buses that can actually seat someone matter.
    #   - maximum = cost of running all of those useful buses (rounded up to Rs 100)
    #   - default = about 80% of that, so most buses can run but the greedy
    #               choice still has to leave something out
    useful_cost = sum(i["cost"] for i in items if i["benefit"] > 0)
    max_budget = max(100, int(math.ceil(useful_cost / 100.0)) * 100)
    default_budget = min(max_budget, max(100, int(math.ceil(max_budget * 0.8 / 100.0)) * 100))

    budget = st.number_input("Daily budget (Rs)", min_value=0, max_value=max_budget,
                             step=100, value=default_budget, key="p4_budget_v3",
                             help=f"Running every useful bus for a day costs about Rs {useful_cost}.")
    greedy = greedy_select_buses(items, budget)

    if greedy["steps"]:
        safe_dataframe(greedy["steps"], width="stretch", hide_index=True)
    else:
        st.info("No bus can serve any waiting student.")

    # ---------------- Step 3: allocation ----------------
    ordered = phase3.heap_priority_order(students)          # longest distance first
    allocation = allocate_students(ordered, buses, greedy["selected"])
    seated = sum(1 for a in allocation if a["Bus"] != "-")

    fare_of = {b["bus_number"]: float(b["fare"]) for b in buses}
    fare_collected = sum(fare_of.get(a["Bus"], 0) for a in allocation if a["Bus"] != "-")

    # ---------------- Step 4: decision / result display ----------------
    st.markdown("#### Step 3: Decision and result")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Buses selected", len(greedy["selected"]))
    k2.metric("Budget used (Rs)", f"{greedy['total_cost']} / {budget}")
    k3.metric("Students seated", f"{seated} / {len(ordered)}")
    k4.metric("Students not seated", len(ordered) - seated)
    st.write("**Buses to run:** " + (", ".join(greedy["selected"]) or "None"))
    st.caption(f"Estimated ticket fare collected from seated students: Rs {round(fare_collected, 2)}")

    safe_dataframe(allocation, width="stretch", hide_index=True)

    left_out = [a["Student"] for a in allocation if a["Bus"] == "-"]
    if left_out:
        st.warning("Not seated: " + ", ".join(left_out) +
                   ". Increase the budget or add buses/seats to serve them.")
    else:
        st.success("Every waiting student can be seated with the selected buses.")

    # ---------------- Step 5: testing ----------------
    st.markdown("#### Step 4: Testing")
    if st.button("Run algorithm tests", key="p4_tests"):
        outcomes = run_self_tests()
        safe_dataframe([{"Test": n, "Result": "Pass" if ok else "FAIL"} for n, ok in outcomes],
                       width="stretch", hide_index=True)
        if all(ok for _, ok in outcomes):
            st.success("All tests passed.")
        else:
            st.error("Some tests failed.")
