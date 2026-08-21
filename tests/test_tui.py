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
            # Task selector shows all 10 capabilities with status badges.
            # Implemented capabilities show just the name; stubs show "(stub)" badges.
            task_widget = app.query_one("#task", Select)
            options = task_widget._options
            # Should have 10 options (all capabilities)
            assert len(options) == 10, f"Expected 10 options, got {len(options)}"
            # Check that implemented capabilities are among the options
            impl = caps.implemented()
            for name in impl:
                assert any(name in opt[0] for opt in options), f"Implemented {name} not in options"
            # Check that stubs have "(stub)" in their labels
            stubs = [n for n in caps.REGISTRY if not caps.REGISTRY[n].implemented]
            for name in stubs:
                assert any("stub" in opt[0].lower() for opt in options), f"Stub {name} should have (stub) badge"
            # Pause and check mode switching
            rs = app.query_one("#mode", RadioSet)
            rs.children[1].toggle()
            await pilot.pause()
            # After switching to runtime mode, task values should be ["prompt"]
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
