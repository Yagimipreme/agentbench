"""TUI wiring. Headless, no model calls.

Textual's run_test() is async; these drive it through asyncio.run so the suite
needs no async plugin.
"""

from __future__ import annotations

import asyncio

from textual.widgets import DataTable, RadioSet, Select, SelectionList

from agentbench import capabilities as caps
from agentbench.tui import AgentBenchTUI


def _task_values(app) -> list[str]:
    return [o[1] for o in app.query_one("#task", Select)._options if o[1] is not None]


def test_boots_and_modes_repopulate_tasks():
    async def scenario():
        app = AgentBenchTUI()
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause()
            # Capability mode must offer implemented capabilities only — a stub
            # here is a dead end the user finds only after pressing Run.
            assert _task_values(app) == caps.implemented()
            assert all(caps.get(t).implemented for t in _task_values(app))

            rs = app.query_one("#mode", RadioSet)
            rs.children[1].toggle()
            await pilot.pause()
            assert any(t.startswith("read_file:") for t in _task_values(app))

            rs.children[2].toggle()
            await pilot.pause()
            assert _task_values(app) == ["prompt"]

    asyncio.run(scenario())


def test_run_without_a_model_selected_is_refused_not_crashed():
    async def scenario():
        app = AgentBenchTUI()
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause()
            app.query_one("#models", SelectionList).deselect_all()
            await pilot.pause()
            await pilot.press("r")  # capability mode, nothing selected
            await pilot.pause()
            assert app.query_one("#results", DataTable).row_count == 0
            assert not app.query_one("#run").disabled  # re-enabled, not wedged

    asyncio.run(scenario())


def test_workload_run_populates_metrics():
    """The full press-to-metrics path, using the model-free workload mode."""

    async def scenario():
        app = AgentBenchTUI()
        async with app.run_test(size=(110, 40)) as pilot:
            await pilot.pause()
            app.query_one("#mode", RadioSet).children[1].toggle()
            await pilot.pause()
            app.query_one("#task", Select).value = "read_file:tiny"
            await pilot.pause()
            await pilot.press("r")
            table = app.query_one("#results", DataTable)
            for _ in range(80):
                await pilot.pause()
                await asyncio.sleep(0.1)
                if table.row_count:
                    break
            assert table.row_count >= 2
            metrics = {table.get_row(rk)[1] for rk in table.rows}
            assert "median ms" in metrics

    asyncio.run(scenario())
