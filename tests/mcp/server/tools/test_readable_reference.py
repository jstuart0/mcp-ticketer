"""Tests that every tool-response serializer path surfaces `Task.reference`.

AIMR-150 Phase 7: a demo caught AI personas speaking a raw Plane issue UUID
aloud (e.g. "86989492-f019-4163-...") because the tool response only
surfaced the opaque platform id. `Task`/`Epic` (via `BaseTicket`) now carry
an optional `reference` field (e.g. "AIMR-146") populated by adapters that
have a human-readable short reference distinct from their `id` (Plane
composes one from the project identifier + sequence_id; adapters without
such a concept simply leave it None).

These tests exercise the response-shaping layer (`ticket_tools.py`,
`hierarchy_tools.py`, `bulk_tools.py`) with a plain mocked adapter -- they do
not depend on the Plane adapter itself (that is covered by
`tests/adapters/test_plane.py`). The point here is: given a Task/Epic that
*has* a reference, does every serializer path (create/get/list/search/
hierarchy/bulk) actually surface it, prominently, while keeping the UUID
available?
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from mcp_ticketer.core.models import Epic, Priority, Task, TicketState, TicketType
from mcp_ticketer.mcp.server.tools.bulk_tools import ticket_bulk
from mcp_ticketer.mcp.server.tools.hierarchy_tools import ticket_hierarchy
from mcp_ticketer.mcp.server.tools.ticket_tools import ticket

UUID_ID = "86989492-f019-4163-0000-000000000000"
READABLE_REF = "AIMR-146"


def _adapter_with_reference(**overrides: object) -> AsyncMock:
    mock_adapter = AsyncMock()
    mock_adapter.adapter_type = "plane"
    mock_adapter.adapter_display_name = "Plane"
    for name, value in overrides.items():
        setattr(mock_adapter, name, value)
    return mock_adapter


@pytest.mark.asyncio
class TestTicketCreateSurfacesReference:
    async def test_create_leads_with_reference_at_top_level(self) -> None:
        created = Task(
            id=UUID_ID,
            title="Fix login bug",
            ticket_type=TicketType.ISSUE,
            reference=READABLE_REF,
        )
        mock_adapter = _adapter_with_reference()
        mock_adapter.create.return_value = created

        with patch(
            "mcp_ticketer.mcp.server.tools.ticket_tools.get_adapter",
            return_value=mock_adapter,
        ):
            result = await ticket(
                action="create", title="Fix login bug", parent_epic=None
            )

        assert result["status"] == "completed"
        # Surfaced at the top level (alongside adapter/ticket_id metadata) --
        # this is what a caller narrating the result reads first.
        assert result["reference"] == READABLE_REF
        # The UUID remains present -- demoted, not removed.
        assert result["ticket_id"] == UUID_ID
        # And it is also present on the full nested ticket object.
        assert result["ticket"]["reference"] == READABLE_REF
        assert result["ticket"]["id"] == UUID_ID

    async def test_create_reference_absent_when_adapter_has_none(self) -> None:
        """Adapters without a readable-reference concept degrade gracefully."""
        created = Task(id="LIN-42", title="Linear ticket", ticket_type=TicketType.ISSUE)
        mock_adapter = _adapter_with_reference(
            adapter_type="linear", adapter_display_name="Linear"
        )
        mock_adapter.create.return_value = created

        with patch(
            "mcp_ticketer.mcp.server.tools.ticket_tools.get_adapter",
            return_value=mock_adapter,
        ):
            result = await ticket(
                action="create", title="Linear ticket", parent_epic=None
            )

        assert result["status"] == "completed"
        assert "reference" not in result  # not surfaced when unset
        assert result["ticket_id"] == "LIN-42"
        assert result["ticket"]["reference"] is None


@pytest.mark.asyncio
class TestTicketGetSurfacesReference:
    async def test_get_leads_with_reference_at_top_level(self) -> None:
        found = Task(id=UUID_ID, title="Fix login bug", reference=READABLE_REF)
        mock_adapter = _adapter_with_reference()
        mock_adapter.read.return_value = found

        with patch(
            "mcp_ticketer.mcp.server.tools.ticket_tools.get_adapter",
            return_value=mock_adapter,
        ):
            result = await ticket(action="get", ticket_id=UUID_ID)

        assert result["status"] == "completed"
        assert result["reference"] == READABLE_REF
        assert result["ticket_id"] == UUID_ID
        assert result["ticket"]["reference"] == READABLE_REF

    async def test_get_summary_action_leads_with_reference(self) -> None:
        found = Task(
            id=UUID_ID,
            title="Fix login bug",
            state=TicketState.OPEN,
            priority=Priority.HIGH,
            reference=READABLE_REF,
        )
        mock_adapter = _adapter_with_reference()
        mock_adapter.read.return_value = found

        with patch(
            "mcp_ticketer.mcp.server.tools.ticket_tools.get_adapter",
            return_value=mock_adapter,
        ):
            result = await ticket(action="summary", ticket_id=UUID_ID)

        assert result["status"] == "completed"
        assert result["reference"] == READABLE_REF
        summary = result["summary"]
        assert summary["reference"] == READABLE_REF
        assert list(summary.keys())[0] == "reference"
        assert summary["id"] == UUID_ID


@pytest.mark.asyncio
class TestTicketUpdateSurfacesReference:
    async def test_update_leads_with_reference_at_top_level(self) -> None:
        updated = Task(id=UUID_ID, title="Renamed", reference=READABLE_REF)
        mock_adapter = _adapter_with_reference()
        mock_adapter.update.return_value = updated

        with patch(
            "mcp_ticketer.mcp.server.tools.ticket_tools.get_adapter",
            return_value=mock_adapter,
        ):
            result = await ticket(action="update", ticket_id=UUID_ID, title="Renamed")

        assert result["status"] == "completed"
        assert result["reference"] == READABLE_REF
        assert result["ticket"]["reference"] == READABLE_REF


@pytest.mark.asyncio
class TestTicketListSurfacesReference:
    async def test_list_compact_leads_each_row_with_reference(self) -> None:
        tickets = [
            Task(id=UUID_ID, title="Fix login bug", reference=READABLE_REF),
            Task(id="other-uuid", title="No reference ticket"),
        ]
        mock_adapter = _adapter_with_reference()
        mock_adapter.list.return_value = tickets

        with patch(
            "mcp_ticketer.mcp.server.tools.ticket_tools.get_adapter",
            return_value=mock_adapter,
        ):
            result = await ticket(action="list", limit=10)

        assert result["status"] == "completed"
        rows = result["tickets"]
        assert rows[0]["reference"] == READABLE_REF
        assert list(rows[0].keys())[0] == "reference"
        # Graceful degradation: a row without a reference stays None, no crash.
        assert rows[1]["reference"] is None


@pytest.mark.asyncio
class TestTicketHierarchySurfacesReference:
    async def test_epic_create_surfaces_reference(self) -> None:
        created = Epic(id="proj-1", title="AI Meeting Room", reference="AIMR")
        mock_adapter = _adapter_with_reference()
        mock_adapter.create.return_value = created

        with patch(
            "mcp_ticketer.mcp.server.tools.hierarchy_tools.get_adapter",
            return_value=mock_adapter,
        ):
            result = await ticket_hierarchy(
                entity_type="epic", action="create", title="AI Meeting Room"
            )

        assert result["status"] == "completed"
        assert result["reference"] == "AIMR"
        assert result["epic"]["reference"] == "AIMR"
        assert result["epic"]["id"] == "proj-1"

    async def test_issue_create_surfaces_reference(self) -> None:
        created = Task(
            id=UUID_ID,
            title="User auth",
            ticket_type=TicketType.ISSUE,
            reference=READABLE_REF,
        )
        mock_adapter = _adapter_with_reference()
        mock_adapter.create.return_value = created

        with patch(
            "mcp_ticketer.mcp.server.tools.hierarchy_tools.get_adapter",
            return_value=mock_adapter,
        ):
            result = await ticket_hierarchy(
                entity_type="issue", action="create", title="User auth"
            )

        assert result["status"] == "completed"
        assert result["reference"] == READABLE_REF
        assert result["issue"]["reference"] == READABLE_REF

    async def test_task_create_surfaces_reference(self) -> None:
        created = Task(
            id=UUID_ID,
            title="Write tests",
            ticket_type=TicketType.TASK,
            parent_issue="issue-1",
            reference="AIMR-147",
        )
        mock_adapter = _adapter_with_reference()
        mock_adapter.create.return_value = created

        with patch(
            "mcp_ticketer.mcp.server.tools.hierarchy_tools.get_adapter",
            return_value=mock_adapter,
        ):
            result = await ticket_hierarchy(
                entity_type="task",
                action="create",
                title="Write tests",
                issue_id="issue-1",
            )

        assert result["status"] == "completed"
        assert result["reference"] == "AIMR-147"
        assert result["task"]["reference"] == "AIMR-147"


@pytest.mark.asyncio
class TestTicketBulkSurfacesReference:
    async def test_bulk_create_results_carry_reference(self) -> None:
        mock_adapter = _adapter_with_reference()
        mock_adapter.create.side_effect = [
            Task(id=UUID_ID, title="Bug 1", reference="AIMR-1"),
            Task(id="other-uuid", title="Bug 2"),
        ]

        with patch(
            "mcp_ticketer.mcp.server.tools.bulk_tools.get_adapter",
            return_value=mock_adapter,
        ):
            result = await ticket_bulk(
                action="create",
                tickets=[{"title": "Bug 1"}, {"title": "Bug 2"}],
            )

        assert result["status"] == "completed"
        created_rows = result["results"]["created"]
        assert created_rows[0]["ticket"]["reference"] == "AIMR-1"
        # No reference resolved for the second -- stays None, no crash.
        assert created_rows[1]["ticket"]["reference"] is None

    async def test_bulk_update_results_carry_reference(self) -> None:
        mock_adapter = _adapter_with_reference()
        mock_adapter.update.return_value = Task(
            id=UUID_ID, title="Renamed", reference=READABLE_REF
        )

        with patch(
            "mcp_ticketer.mcp.server.tools.bulk_tools.get_adapter",
            return_value=mock_adapter,
        ):
            result = await ticket_bulk(
                action="update",
                updates=[{"ticket_id": UUID_ID, "title": "Renamed"}],
            )

        assert result["status"] == "completed"
        updated_rows = result["results"]["updated"]
        assert updated_rows[0]["ticket"]["reference"] == READABLE_REF
