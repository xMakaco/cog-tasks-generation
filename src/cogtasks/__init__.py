"""Map-based task generator for construct specialists (planning, world-state and agent-state tracking).

Pipeline: generate a GridMap -> a Task turns it into a framing-neutral TaskInstance (facts, query, gold)
-> Renderers turn the same instance into prompts for each framing.
"""

from cogtasks.core.directions import Direction
from cogtasks.core.generation import MapConfig, generate_map
from cogtasks.core.world import GridMap, Room

__all__ = ["Direction", "GridMap", "MapConfig", "Room", "generate_map"]
