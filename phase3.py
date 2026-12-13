"""
==========================================================================
PHASE 3: DATA PROCESSING USING SEARCHING AND SORTING
==========================================================================
Single-file Phase 3. The algorithms (sections 0-5) are plain Python and work
without Streamlit; section 6 is the Streamlit tab, drawn by render().

    1. Searching   -> linear search, binary search (+ range search)
    2. Sorting     -> merge sort, insertion sort (both stable, both count
                      their comparisons so they can be compared)
    3. Analysis    -> clean -> sort -> search -> summarise workflow on the
                      bus and student records
    4. Heap        -> priority-based processing with heapq (basic usage)
    5. Benchmark   -> how the sorts and searches scale
    6. UI          -> render(bus_list, queue) draws the "Search & Sort" tab

Use in app.py:   import phase3   ...   phase3.render(bus_list, queue)

Every search / sort takes a `key` function that pulls the comparable value
out of a record (a dict row), so the same code works for any field.
==========================================================================
"""

import heapq
import random
import re
import time
from collections import Counter, namedtuple

try:                                   # only needed for the UI in section 6
    import streamlit as st
except ImportError:
    st = None

try:
    import pandas as pd
except ImportError:
    pd = None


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
    """Apply borders and separators only to each rendered table."""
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
    """Safely render tabular data with visible gridlines while preserving the existing dark UI."""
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


SearchResult = namedtuple("SearchResult", ["index", "comparisons", "trace"])
SortResult = namedtuple("SortResult", ["items", "comparisons", "seconds"])


# ==========================================================================
# 0. HELPERS: keys, time parsing, turning Phase 1 objects into datasets
# ==========================================================================

def natural_key(text):
    """Case-insensitive natural-sort key: 'B9' < 'B10' (plain strings say B10 < B9)."""
    parts = re.split(r"(\d+)", str(text).strip())
    return tuple(int(p) if i % 2 else p.lower() for i, p in enumerate(parts))


def parse_time(text):
    """'08:15 AM' / '8:15pm' / '14:05' -> minutes after midnight, or None."""
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*([AaPp][Mm])?\s*", str(text))
    if not m:
        return None
    hour, minute, meridiem = int(m[1]), int(m[2]), m[3]
    if minute > 59:
        return None
    if meridiem:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if meridiem.lower() == "pm" else 0)
    elif hour > 23:
        return None
    return hour * 60 + minute


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def bus_dataset(bus_list):
    """Linked list -> list of dict rows (one per bus), with derived columns."""
    rows = []
    node = bus_list.head
    while node:
        capacity = node.capacity
        rows.append({
            "bus_number": node.bus_number,
            "route": node.route,
            "stops": list(node.stops),
            "timing": node.timing,
            "departure_min": parse_time(node.timing),
            "fare": _to_float(node.fare),
            "capacity": capacity,
            "occupancy": node.occupancy,
            "free_seats": capacity - node.occupancy,
            "occupancy_pct": round(100 * node.occupancy / capacity, 1) if capacity else None,
            "n_stops": len(node.stops),
        })
        node = node.next
    return rows


def student_dataset(queue):
    """Priority queue -> list of dict rows (one per waiting student)."""
    rows = []
    for entry in queue.queue:
        s = entry.student
        rows.append({
            "student_id": s.student_id,
            "source": s.source,
            "destination": s.destination,
            "distance": _to_float(s.travel_distance),
            "waiting_since": s.waiting_time,
            "arrival_order": entry.arrival_order,
        })
    return rows


def clean_rows(rows, required):
    """Split rows into (usable, dropped): dropped = any required field missing."""
    usable, dropped = [], []
    for row in rows:
        bad = any(row.get(field) in (None, "") for field in required)
        (dropped if bad else usable).append(row)
    return usable, dropped


# ==========================================================================
# 1. SEARCHING
# ==========================================================================

def linear_search(rows, key, target):
    """Scan from the start. O(n). Returns the FIRST match (index -1 if none)."""
    comparisons = 0
    for i, row in enumerate(rows):
        comparisons += 1
        if key(row) == target:
            return SearchResult(i, comparisons, [])
    return SearchResult(-1, comparisons, [])


def linear_range(rows, key, low, high):
    """Every row with low <= key <= high by scanning all rows. Returns (rows, comparisons)."""
    return [r for r in rows if low <= key(r) <= high], len(rows)


def is_sorted(rows, key):
    return all(key(rows[i]) <= key(rows[i + 1]) for i in range(len(rows) - 1))


def _bound(rows, key, target, upper=False):
    """
    Binary search for an insertion point in rows (which must be sorted).
        upper=False -> first index whose key >= target   (lower bound)
        upper=True  -> first index whose key >  target   (upper bound)
    Returns (position, comparisons, trace).
    """
    lo, hi = 0, len(rows)
    comparisons = 0
    trace = []
    while lo < hi:
        mid = (lo + hi) // 2
        comparisons += 1
        k = key(rows[mid])
        go_right = k <= target if upper else k < target
        trace.append((lo, mid, hi - 1, "go right" if go_right else "go left"))
        if go_right:
            lo = mid + 1
        else:
            hi = mid
    return lo, comparisons, trace


def binary_search(rows, key, target):
    """
    Binary search on rows SORTED by key. O(log n).
    Returns the FIRST (leftmost) match, so duplicates are handled.
    trace = [(low, mid, high, decision), ...] (0-based indexes).
    """
    pos, comparisons, trace = _bound(rows, key, target)
    if pos < len(rows):
        comparisons += 1                      # the final equality check
        if key(rows[pos]) == target:
            return SearchResult(pos, comparisons, trace)
    return SearchResult(-1, comparisons, trace)


def range_search(rows, key, low, high, include_high=True):
    """
    Every row with low <= key <= high (or < high) from rows SORTED by key,
    using two binary searches instead of scanning. Returns (rows, comparisons).
    """
    start, c1, _ = _bound(rows, key, low)
    end, c2, _ = _bound(rows, key, high, upper=include_high)
    return rows[start:max(start, end)], c1 + c2


# ==========================================================================
# 2. SORTING  (both algorithms are stable and count their comparisons)
# ==========================================================================

def insertion_sort(rows, key=lambda r: r, reverse=False):
    """
    Insertion sort: grow a sorted prefix, inserting each row into place.
    O(n^2) worst/average, O(n) on already-sorted data. Stable.
    """
    started = time.perf_counter()
    items = list(rows)
    comparisons = 0
    for i in range(1, len(items)):
        current = items[i]
        current_key = key(current)
        j = i - 1
        while j >= 0:
            comparisons += 1
            other = key(items[j])
            should_shift = other < current_key if reverse else other > current_key
            if not should_shift:              # strict test keeps equal keys in order
                break
            items[j + 1] = items[j]
            j -= 1
        items[j + 1] = current
    return SortResult(items, comparisons, time.perf_counter() - started)


def merge_sort(rows, key=lambda r: r, reverse=False):
    """
    Merge sort: split in half, sort each half, merge. O(n log n) always.
    Stable (on ties the left half goes first).
    """
    started = time.perf_counter()
    comparisons = 0

    def merge(left, right):
        nonlocal comparisons
        merged, i, j = [], 0, 0
        while i < len(left) and j < len(right):
            comparisons += 1
            kl, kr = key(left[i]), key(right[j])
            take_left = kl >= kr if reverse else kl <= kr
            if take_left:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                j += 1
        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged

    def sort(items):
        if len(items) <= 1:
            return items
        mid = len(items) // 2
        return merge(sort(items[:mid]), sort(items[mid:]))

    result = sort(list(rows))
    return SortResult(result, comparisons, time.perf_counter() - started)


SORTERS = {"Merge sort": merge_sort, "Insertion sort": insertion_sort}


# ==========================================================================
# 3. DATA-ANALYSIS WORKFLOW  (collect -> clean -> sort -> search -> summarise)
# ==========================================================================

def _median(sorted_values):
    n = len(sorted_values)
    mid = n // 2
    return sorted_values[mid] if n % 2 else (sorted_values[mid - 1] + sorted_values[mid]) / 2


def distance_bands(rows_sorted_by_distance, width=5):
    """Count students per distance band using binary range search."""
    if not rows_sorted_by_distance:
        return []
    key = lambda r: r["distance"]
    top = int(rows_sorted_by_distance[-1]["distance"] // width) * width + width
    bands = []
    for low in range(0, top, width):
        matches, _ = range_search(rows_sorted_by_distance, key, low, low + width,
                                  include_high=False)
        bands.append((f"{low}-{low + width} km", len(matches)))
    return bands


def analyze_students(rows):
    """Summary of the (already cleaned) student dataset. Uses merge sort throughout."""
    if not rows:
        return {}
    by_distance = merge_sort(rows, key=lambda r: r["distance"]).items
    distances = [r["distance"] for r in by_distance]
    demand = Counter(r["source"] for r in rows)
    demand_sorted = merge_sort(list(demand.items()), key=lambda kv: (-kv[1], kv[0])).items
    return {
        "count": len(rows),
        "min": distances[0],
        "max": distances[-1],
        "mean": round(sum(distances) / len(distances), 2),
        "median": _median(distances),
        "farthest": by_distance[-1],
        "by_distance": by_distance,
        "demand": demand_sorted,                      # [(stop, students), ...]
        "bands": distance_bands(by_distance),
    }


def analyze_buses(rows):
    """Summary of the (already cleaned) bus dataset."""
    if not rows:
        return {}
    capacity = sum(r["capacity"] for r in rows)
    occupied = sum(r["occupancy"] for r in rows)
    return {
        "ranking": merge_sort(rows, key=lambda r: r["occupancy_pct"], reverse=True).items,
        "by_departure": merge_sort(rows, key=lambda r: r["departure_min"]).items,
        "total_capacity": capacity,
        "total_occupancy": occupied,
        "overall_pct": round(100 * occupied / capacity, 1) if capacity else 0.0,
        "full_buses": [r["bus_number"] for r in rows if r["free_seats"] <= 0],
    }


def buses_departing_between(rows, start_text, end_text):
    """Buses leaving between two clock times (inclusive) via sort + range search."""
    start, end = parse_time(start_text), parse_time(end_text)
    if start is None or end is None:
        raise ValueError("Times must look like 08:30 AM or 14:05.")
    key = lambda r: r["departure_min"]
    ordered = merge_sort(rows, key=key).items
    return range_search(ordered, key, start, end)


# ==========================================================================
# 4. HEAP / PRIORITY-BASED PROCESSING  (basic usage of heapq)
# ==========================================================================
# heapq is a MIN-heap, so the key is (-distance, arrival_order): the longest
# distance comes out first and ties leave in arrival (FIFO) order.

def _student_heap(rows):
    heap = [(-r["distance"], r["arrival_order"], i, r) for i, r in enumerate(rows)]
    heapq.heapify(heap)
    return heap


def heap_priority_order(rows):
    """All students in the order the priority queue would serve them."""
    heap = _student_heap(rows)
    return [heapq.heappop(heap)[3] for _ in range(len(heap))]


def heap_top_k(rows, k):
    """The k highest-priority students without sorting everyone."""
    heap = _student_heap(rows)
    return [heapq.heappop(heap)[3] for _ in range(min(k, len(heap)))]


def dispatch_plan(student_rows, bus_rows):
    """
    Preview who would get a seat if students were served in priority order:
    each student takes the first bus that stops at their source and still has
    a free seat. Does not change any real data.
    """
    free = {b["bus_number"]: b["free_seats"] for b in bus_rows}
    plan = []
    for rank, s in enumerate(heap_priority_order(student_rows), start=1):
        serving = [b for b in bus_rows if s["source"] in b["stops"]]
        chosen = next((b for b in serving if free[b["bus_number"]] > 0), None)
        if chosen:
            free[chosen["bus_number"]] -= 1
            bus, status = chosen["bus_number"], "Seat assigned"
        elif serving:
            bus, status = "-", "Bus full"
        else:
            bus, status = "-", "No bus serves this stop"
        plan.append({"order": rank, "student_id": s["student_id"], "source": s["source"],
                     "distance": s["distance"], "bus": bus, "status": status})
    return plan


# ==========================================================================
# 5. BENCHMARK  (for the lab report: how the algorithms scale)
# ==========================================================================

def benchmark(sizes, seed=7, searches=200):
    """Run both sorts and both searches on random data of each size."""
    rng = random.Random(seed)
    key = lambda r: r["value"]
    results = []
    for n in sizes:
        data = [{"value": rng.randint(0, n * 5)} for _ in range(n)]
        insertion = insertion_sort(data, key)
        merged = merge_sort(data, key)
        targets = [r["value"] for r in rng.sample(data, min(searches, n))]
        linear_total = sum(linear_search(data, key, t).comparisons for t in targets)
        binary_total = sum(binary_search(merged.items, key, t).comparisons for t in targets)
        results.append({
            "n": n,
            "insertion comparisons": insertion.comparisons,
            "merge comparisons": merged.comparisons,
            "insertion ms": round(insertion.seconds * 1000, 2),
            "merge ms": round(merged.seconds * 1000, 2),
            "linear search (avg comparisons)": round(linear_total / len(targets), 1),
            "binary search (avg comparisons)": round(binary_total / len(targets), 1),
        })
    return results


# ==========================================================================
# 6. STREAMLIT USER INTERFACE  (the "Search & Sort" tab)
# ==========================================================================


# --------------------------------------------------------------------------
# Field catalogue: label -> (key function, parse typed text, column, numeric?)
# --------------------------------------------------------------------------

def _float(text):
    return float(text.strip())


BUS_FIELDS = {
    "Bus number": (lambda r: natural_key(r["bus_number"]),
                   lambda t: natural_key(t), "bus_number", False),
    "Departure time": (lambda r: r["departure_min"], parse_time, "departure_min", True),
    "Fare": (lambda r: r["fare"], _float, "fare", True),
    "Occupancy %": (lambda r: r["occupancy_pct"], _float, "occupancy_pct", True),
}
STUDENT_FIELDS = {
    "Student ID": (lambda r: natural_key(r["student_id"]),
                   lambda t: natural_key(t), "student_id", False),
    "Distance (km)": (lambda r: r["distance"], _float, "distance", True),
    "Source stop": (lambda r: r["source"].strip().lower(),
                    lambda t: t.strip().lower(), "source", False),
}
BUS_REQUIRED = ["bus_number", "capacity", "departure_min", "occupancy_pct"]
STUDENT_REQUIRED = ["student_id", "source", "distance"]


def _display(rows):
    """Rows -> table-friendly dicts (lists joined, internal columns hidden)."""
    out = []
    for r in rows:
        out.append({k: (", ".join(v) if isinstance(v, list) else v)
                    for k, v in r.items() if k != "departure_min"})
    return out


def _table(rows):
    safe_dataframe(_display(rows), width="stretch", hide_index=True)


def _picker(prefix, buses, students):
    choice = st.radio("Dataset", ["Buses", "Students"], horizontal=True,
                      key=f"{prefix}_dataset")
    raw, fields, required = ((buses, BUS_FIELDS, BUS_REQUIRED) if choice == "Buses"
                             else (students, STUDENT_FIELDS, STUDENT_REQUIRED))
    if not raw:
        st.info(f"No {choice.lower()} yet. Add some in the Phase 1 tabs first.")
        return None
    return choice, raw, fields, required


def _parse(parse, text):
    try:
        return parse(text)
    except ValueError:
        return None


# --------------------------------------------------------------------------
# Sub-tab 1: searching
# --------------------------------------------------------------------------

def _searching(buses, students):
    st.subheader("Linear search vs binary search")
    st.caption("Linear search scans the records in stored order. Binary search "
               "needs sorted data, then halves the remaining range at every step.")
    picked = _picker("search", buses, students)
    if not picked:
        return
    name, raw, fields, _ = picked

    field = st.selectbox("Search by", list(fields), key=f"search_field_{name}")
    key, parse, column, numeric = fields[field]
    clean, dropped = clean_rows(raw, [column])
    if dropped:
        st.caption(f"{len(dropped)} record(s) skipped: no usable {field.lower()}.")
    if not clean:
        st.info("No usable records for this field.")
        return

    sorter = st.selectbox("Sort with (binary search needs sorted data)",
                          list(SORTERS), key=f"search_sorter_{name}")
    ordered_res = SORTERS[sorter](clean, key=key)
    ordered = ordered_res.items
    with st.expander("Sorted copy used by binary search"):
        _table(ordered)

    text = st.text_input("Value to find", key=f"search_text_{name}_{field}")
    if not text.strip():
        st.info("Type a value above to compare the two searches.")
    else:
        target = _parse(parse, text)
        if target is None:
            st.warning(f"Could not read '{text}' as a {field.lower()} value.")
        else:
            lin = linear_search(clean, key, target)
            binary = binary_search(ordered, key, target)
            c1, c2 = st.columns(2)
            c1.markdown("**Linear search**")
            c1.metric("Comparisons", lin.comparisons)
            c1.write(f"Found at position {lin.index + 1} of {len(clean)}"
                     if lin.index >= 0 else "Not found")
            c2.markdown("**Binary search**")
            c2.metric("Comparisons", binary.comparisons)
            c2.write(f"Found at position {binary.index + 1} of {len(ordered)}"
                     if binary.index >= 0 else "Not found")

            if binary.index >= 0:
                matches, _ = range_search(ordered, key, target, target)
                st.success(f"{len(matches)} matching record(s):")
                _table(matches)
            if binary.trace:
                st.markdown("**How binary search narrowed it down**")
                safe_dataframe(
                    [{"Step": i, "Low": lo + 1, "Middle": mid + 1, "High": hi + 1,
                      "Record in the middle": ordered[mid][column], "Decision": decision}
                     for i, (lo, mid, hi, decision) in enumerate(binary.trace, start=1)],
                    width="stretch", hide_index=True)
            st.caption(f"Sorting the data first cost {ordered_res.comparisons} comparisons "
                       f"({sorter.lower()}). That cost is paid once; every later binary "
                       f"search is only about log2(n) comparisons.")

    if numeric:
        with st.expander("Range search (two binary searches)"):
            r1, r2 = st.columns(2)
            lo_text = r1.text_input("From (inclusive)", key=f"range_lo_{name}_{field}")
            hi_text = r2.text_input("To (inclusive)", key=f"range_hi_{name}_{field}")
            if lo_text.strip() and hi_text.strip():
                low, high = _parse(parse, lo_text), _parse(parse, hi_text)
                if low is None or high is None:
                    st.warning("Could not read one of the range values.")
                else:
                    found, comps = range_search(ordered, key, low, high)
                    _, lin_comps = linear_range(clean, key, low, high)
                    st.write(f"{len(found)} record(s) in range. Binary range search used "
                             f"{comps} comparisons; filtering with a scan needs {lin_comps}.")
                    if found:
                        _table(found)


# --------------------------------------------------------------------------
# Sub-tab 2: sorting
# --------------------------------------------------------------------------

def _sorting(buses, students):
    st.subheader("Sorting the records")
    st.caption("Merge sort: O(n log n), always. Insertion sort: O(n^2), but very "
               "fast on nearly-sorted data. Both are stable (equal keys keep their order).")
    picked = _picker("sort", buses, students)
    if not picked:
        return
    name, raw, fields, _ = picked

    field = st.selectbox("Sort by", list(fields), key=f"sort_field_{name}")
    key, _, column, _ = fields[field]
    clean, dropped = clean_rows(raw, [column])
    if dropped:
        st.caption(f"{len(dropped)} record(s) skipped: no usable {field.lower()}.")
    if not clean:
        st.info("No usable records for this field.")
        return

    c1, c2 = st.columns(2)
    descending = c1.radio("Order", ["Ascending", "Descending"], horizontal=True,
                          key=f"sort_order_{name}") == "Descending"
    choice = c2.radio("Algorithm", [*SORTERS, "Both"], horizontal=True,
                      key=f"sort_algo_{name}")

    names = list(SORTERS) if choice == "Both" else [choice]
    results = {n: SORTERS[n](clean, key=key, reverse=descending) for n in names}

    cols = st.columns(len(names))
    for col, n in zip(cols, names):
        col.markdown(f"**{n}**")
        col.metric("Comparisons", results[n].comparisons)
        col.caption(f"{results[n].seconds * 1000:.3f} ms")
    if len(names) == 2:
        same = results[names[0]].items == results[names[1]].items
        st.write("Both algorithms produced the " + ("same order." if same else "DIFFERENT order."))

    _table(results[names[0]].items)


# --------------------------------------------------------------------------
# Sub-tab 3: analysis workflow
# --------------------------------------------------------------------------

def _analysis(buses, students):
    st.subheader("Data-analysis workflow")
    st.markdown("**1. Collect** the records  →  **2. Clean** them  →  **3. Sort**  →  "
                "**4. Search**  →  **5. Summarise**")

    bus_clean, bus_dropped = clean_rows(buses, BUS_REQUIRED)
    stu_clean, stu_dropped = clean_rows(students, STUDENT_REQUIRED)

    st.markdown("#### Steps 1-2: collect and clean")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Buses collected", len(buses))
    m2.metric("Buses usable", len(bus_clean))
    m3.metric("Students collected", len(students))
    m4.metric("Students usable", len(stu_clean))
    if bus_dropped or stu_dropped:
        with st.expander("Records removed during cleaning"):
            st.caption("A record is removed when a field the analysis needs is missing "
                       "or unreadable (for example a departure time that is not a clock time).")
            if bus_dropped:
                _table(bus_dropped)
            if stu_dropped:
                _table(stu_dropped)

    st.markdown("#### Steps 3-5: buses")
    if not bus_clean:
        st.info("No usable bus records.")
    else:
        a = analyze_buses(bus_clean)
        k1, k2, k3 = st.columns(3)
        k1.metric("Seats taken", f"{a['total_occupancy']} / {a['total_capacity']}")
        k2.metric("Overall occupancy", f"{a['overall_pct']}%")
        k3.metric("Full buses", len(a["full_buses"]))
        st.markdown("**Buses ranked by occupancy** (merge sort, fullest first)")
        _table([{k: r[k] for k in ("bus_number", "route", "timing", "occupancy",
                                   "capacity", "occupancy_pct", "free_seats")}
                for r in a["ranking"]])
        st.markdown("**Which buses leave in a time window?** (sort by departure, then range search)")
        t1, t2 = st.columns(2)
        start = t1.text_input("From", value="08:00 AM", key="win_from")
        end = t2.text_input("To", value="08:30 AM", key="win_to")
        try:
            found, comps = buses_departing_between(bus_clean, start, end)
            st.write(f"{len(found)} bus(es) between {start} and {end} "
                     f"(range search used {comps} comparisons).")
            if found:
                _table(found)
        except ValueError as exc:
            st.warning(str(exc))

    st.markdown("#### Steps 3-5: waiting students")
    if not stu_clean:
        st.info("No usable student records.")
        return
    s = analyze_students(stu_clean)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Students waiting", s["count"])
    k2.metric("Median distance", f"{s['median']} km")
    k3.metric("Mean distance", f"{s['mean']} km")
    k4.metric("Longest trip", f"{s['max']} km")
    st.caption(f"Median needs sorted data, so the distances are merge-sorted first. "
               f"Longest trip: {s['farthest']['student_id']} ({s['farthest']['source']}).")

    left, right = st.columns(2)
    with left:
        st.markdown("**Demand per source stop** (sorted, busiest first)")
        if pd is not None:
            demand = pd.DataFrame(s["demand"], columns=["Stop", "Students"]).set_index("Stop")
            st.bar_chart(demand)
        else:
            st.markdown(_as_text_table(s["demand"]))
    with right:
        st.markdown("**Students per distance band** (binary range search)")
        if pd is not None:
            bands = pd.DataFrame(s["bands"], columns=["Band", "Students"]).set_index("Band")
            st.bar_chart(bands)
        else:
            st.markdown(_as_text_table(s["bands"]))


# --------------------------------------------------------------------------
# Sub-tab 4: heap / priority processing
# --------------------------------------------------------------------------

def _heap(buses, students):
    st.subheader("Priority-based processing with a heap")
    st.caption("Python's heapq keeps the highest-priority student at the top. Pushing and "
               "popping costs O(log n), where scanning a list for the best student "
               "costs O(n). Priority = longer distance first, ties by arrival.")
    stu_clean, _ = clean_rows(students, STUDENT_REQUIRED)
    if not stu_clean:
        st.info("No waiting students. Add some in the Waiting Queue tab.")
        return

    order = heap_priority_order(stu_clean)
    st.markdown("**Service order (popped from the heap)**")
    safe_dataframe(
        [{"Order": i, "Student": r["student_id"], "Source": r["source"],
          "Distance (km)": r["distance"], "Arrival #": r["arrival_order"]}
         for i, r in enumerate(order, start=1)],
        width="stretch", hide_index=True)

    # a slider needs min < max, so with a single student there is nothing to choose
    k = (st.slider("Top-k highest priority", 1, len(stu_clean), min(3, len(stu_clean)),
                   key="heap_k") if len(stu_clean) > 1 else 1)
    st.write(", ".join(r["student_id"] for r in heap_top_k(stu_clean, k)))

    st.markdown("**Seat-assignment preview** (no data is changed)")
    bus_clean, _ = clean_rows(buses, BUS_REQUIRED)
    if not bus_clean:
        st.info("No usable bus records to assign seats on.")
        return
    safe_dataframe(
        [{"Order": p["order"], "Student": p["student_id"], "From": p["source"],
          "Distance (km)": p["distance"], "Bus": p["bus"], "Result": p["status"]}
         for p in dispatch_plan(stu_clean, bus_clean)],
        width="stretch", hide_index=True)


# --------------------------------------------------------------------------
# Sub-tab 5: benchmark
# --------------------------------------------------------------------------

def _benchmark():
    st.subheader("How the algorithms scale")
    st.caption("Random data of each size. Comparison counts are exact, so they do not "
               "depend on how fast your computer is. Search figures are the average "
               "over up to 200 lookups.")
    sizes = st.multiselect("Dataset sizes", [50, 100, 250, 500, 1000, 2000],
                           default=[100, 500, 1000], key="bench_sizes")
    if st.button("Run benchmark", key="bench_go"):
        if not sizes:
            st.warning("Pick at least one size.")
            return
        results = benchmark(sorted(sizes))
        safe_dataframe(results, width="stretch", hide_index=True)
        if pd is not None:
            frame = pd.DataFrame(results).set_index("n")
            c1, c2 = st.columns(2)
            c1.markdown("**Sorting: comparisons**")
            c1.line_chart(frame[["insertion comparisons", "merge comparisons"]])
            c2.markdown("**Searching: average comparisons**")
            c2.line_chart(frame[["linear search (avg comparisons)",
                                 "binary search (avg comparisons)"]])
        else:
            st.caption("Pandas is unavailable, so the benchmark output is shown as text instead of charts.")


# --------------------------------------------------------------------------
# Entry point used by app.py
# --------------------------------------------------------------------------

def render(bus_list, queue):
    if st is None:
        return
    buses = bus_dataset(bus_list)
    students = student_dataset(queue)
    tabs = st.tabs(["Searching", "Sorting", "Analysis workflow",
                    "Heap processing", "Benchmark"])
    with tabs[0]:
        _searching(buses, students)
    with tabs[1]:
        _sorting(buses, students)
    with tabs[2]:
        _analysis(buses, students)
    with tabs[3]:
        _heap(buses, students)
    with tabs[4]:
        _benchmark()