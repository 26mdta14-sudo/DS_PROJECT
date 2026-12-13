import phase3
import phase4


def test_phase3_render_returns_cleanly_without_streamlit(monkeypatch):
    monkeypatch.setattr(phase3, "st", None)
    phase3.render(type("BusList", (), {"head": None})(), type("Queue", (), {"queue": []})())


def test_greedy_select_buses_prefers_best_value():
    items = [
        {"name": "Bus A", "cost": 5, "benefit": 8},
        {"name": "Bus B", "cost": 4, "benefit": 6},
        {"name": "Bus C", "cost": 3, "benefit": 5},
    ]
    chosen = phase4.greedy_select_buses(items, budget=9)
    ids = [item["name"] for item in chosen]
    assert ids == ["Bus C", "Bus A"]


def test_knapsack_dp_maximizes_value_under_capacity():
    items = [
        {"name": "A", "weight": 2, "value": 3},
        {"name": "B", "weight": 3, "value": 4},
        {"name": "C", "weight": 4, "value": 5},
        {"name": "D", "weight": 5, "value": 8},
    ]
    result = phase4.knapsack_dp(items, capacity=8)
    assert result["max_value"] == 12
    assert result["selected_names"] == ["B", "D"]


def test_backtracking_n_queens_finds_valid_solution_for_4():
    result = phase4.solve_n_queens(4)
    assert result is not None
    assert len(result) == 4
    assert len(set(result)) == 4


def test_safe_dataframe_falls_back_to_markdown_table_when_pyarrow_is_blocked(monkeypatch):
    calls = {}

    class DummyStreamlit:
        def dataframe(self, data, **kwargs):
            calls["dataframe"] = data
            raise ImportError("DLL load failed")

        def markdown(self, data, **kwargs):
            calls["markdown"] = data
            return {"fallback": "markdown", "data": data}

    monkeypatch.setattr(phase4, "st", DummyStreamlit(), raising=False)
    result = phase4.safe_dataframe([{"name": "Bus A"}])

    assert result == {"fallback": "markdown", "data": "| name |\n| --- |\n| Bus A |"}
    assert calls["markdown"] == "| name |\n| --- |\n| Bus A |"
