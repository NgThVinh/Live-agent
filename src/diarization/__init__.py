"""Diarization + role mapping re-exports."""

from src.diarization.mock_mapper import MockRoleMapper
from src.diarization.service import RoleMapper

__all__ = ["RoleMapper", "MockRoleMapper"]


def build_role_mapper() -> RoleMapper:
    """The POC uses a heuristic mapper. Production swaps in DeepgramRoleMapper etc."""
    return MockRoleMapper()
