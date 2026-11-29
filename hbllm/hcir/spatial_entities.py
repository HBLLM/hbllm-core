"""Spatial entity vocabulary — domain-agnostic entity roles, action intents, and
the typed ``SpatialEntity`` record shared between HCIR and spatial drivers.

The planner itself lives in ``hbllm/drivers/spatial_planner.py``; this module
holds only the data vocabulary so ``hbllm.hcir`` stays free of driver logic.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class EntityRole(StrEnum):
    """Functional role of an extracted spatial entity in cognitive space."""

    AGENT = "agent"  # Controllable agent / avatar
    OBSTACLE = "obstacle"  # Static impassable barrier
    MANIPULABLE = "manipulable"  # Movable / portable item
    RECEPTACLE = "receptacle"  # Container, deposit slot, or drop zone
    PORTAL = "portal"  # Bottleneck transit point, doorway, or partition gate
    ACTUATOR = "actuator"  # Switch, lever, trigger
    RESOURCE = "resource"  # Energy refill, key, consumable
    GOAL = "goal"  # Terminal target / exit
    DYNAMIC_HAZARD = "dynamic_hazard"  # Moving hostile / obstacle
    COMPANION = "companion"  # Autonomous cooperative agent / companion
    UNKNOWN = "unknown"


class SpatialActionIntent(StrEnum):
    """Semantic action intents for spatial planning subgoals."""

    NAVIGATE = "NAVIGATE"
    NAVIGATE_TO = "NAVIGATE"
    INTERACT = "INTERACT"
    ACTUATE = "ACTIVATE"
    PICKUP = "PICKUP"
    DROP = "DROP"
    MANIPULATE = "MANIPULATE"
    ALIGN = "ALIGN"


# ── Backward Compatibility Aliases (deprecated, use canonical names above) ──
AVATAR = EntityRole.AGENT
BARRIER = EntityRole.OBSTACLE
MOVABLE_ITEM = EntityRole.MANIPULABLE
DOORWAY = EntityRole.PORTAL
SWITCH = EntityRole.ACTUATOR
REFILL = EntityRole.RESOURCE
EXIT = EntityRole.GOAL


@dataclass
class SpatialEntity:
    """A lifted entity in the cognitive spatial graph.

    Supports arbitrary N-dimensional coordinate representations (discrete 2D/3D grids
    or continuous metric/joint spaces) with reference frame attachment and Euclidean distance metrics.
    """

    id: str = ""
    role: EntityRole = EntityRole.UNKNOWN
    centroid: Any = (0.0, 0.0)
    grid_pos: Any = (0, 0)
    area: int = 1
    bounding_box: tuple[int, int, int, int] = (0, 0, 0, 0)  # (min_r, max_r, min_c, max_c)
    component_id: int = -1
    is_deliverable: bool = False
    is_delivered: bool = False
    shape_archetype: Any = None
    properties: dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        id: str = "",
        role: EntityRole = EntityRole.UNKNOWN,
        centroid: tuple[float, ...] | Sequence[float] | None = None,
        grid_pos: tuple[int, ...] | Sequence[int] = (0, 0),
        area: int = 1,
        bounding_box: tuple[int, int, int, int] | None = None,
        feature_id: Any | None = None,
        color: int | None = None,
        component_id: int = -1,
        is_deliverable: bool = False,
        is_delivered: bool = False,
        shape_archetype: Any = None,
        properties: dict[str, Any] | None = None,
        position: tuple[float, ...] | Sequence[float] | None = None,
        coordinates: tuple[float, ...] | Sequence[float] | None = None,
        bounds_nd: tuple[tuple[float, float], ...] | Sequence[tuple[float, float]] | None = None,
        reference_frame: Any | None = None,
        **kwargs: Any,
    ) -> None:
        effective_grid_pos = tuple(int(round(p)) for p in grid_pos)

        if centroid is not None:
            eff_centroid = tuple(float(x) for x in centroid)
        elif position is not None:
            eff_centroid = tuple(float(x) for x in position)
        elif coordinates is not None:
            eff_centroid = tuple(float(x) for x in coordinates)
        elif effective_grid_pos:
            eff_centroid = tuple(float(p) for p in effective_grid_pos)
        else:
            eff_centroid = (0.0, 0.0)

        # If position/centroid was supplied with higher dimension than default grid_pos (0, 0)
        if (
            (position is not None or coordinates is not None or centroid is not None)
            and effective_grid_pos == (0, 0)
            and len(eff_centroid) != 2
        ):
            effective_grid_pos = tuple(int(round(x)) for x in eff_centroid)

        if id:
            self.id = id
        elif len(effective_grid_pos) == 2:
            self.id = f"ent_{effective_grid_pos[0]}_{effective_grid_pos[1]}"
        elif effective_grid_pos:
            self.id = f"ent_{'_'.join(str(p) for p in effective_grid_pos)}"
        else:
            self.id = f"ent_{uuid.uuid4().hex[:6]}"

        self.role = role
        self.grid_pos = effective_grid_pos
        self.centroid = eff_centroid
        self.area = area
        if bounding_box is not None:
            self.bounding_box = bounding_box
        elif len(self.grid_pos) == 2:
            self.bounding_box = (
                self.grid_pos[0],
                self.grid_pos[0],
                self.grid_pos[1],
                self.grid_pos[1],
            )
        else:
            self.bounding_box = (0, 0, 0, 0)

        self.component_id = component_id
        self.is_deliverable = is_deliverable
        self.is_delivered = is_delivered
        self.shape_archetype = shape_archetype
        self.properties = dict(properties or {})
        feat = feature_id if feature_id is not None else color
        if feat is not None:
            self.properties["feature_id"] = feat
            self.properties["visual_id"] = feat
        if shape_archetype is not None:
            self.properties["shape_archetype"] = shape_archetype
        if bounds_nd is not None:
            self.properties["bounds_nd"] = tuple(bounds_nd)
        if reference_frame is not None:
            self.properties["reference_frame"] = reference_frame
        self.properties.update(kwargs)

    def __copy__(self) -> SpatialEntity:
        """Fast shallow copy avoiding redundant coordinate coercion in __init__."""
        clone = object.__new__(type(self))
        clone.id = self.id
        clone.role = self.role
        clone.grid_pos = self.grid_pos
        clone.centroid = self.centroid
        clone.area = self.area
        clone.bounding_box = self.bounding_box
        clone.component_id = self.component_id
        clone.is_deliverable = self.is_deliverable
        clone.is_delivered = self.is_delivered
        clone.shape_archetype = self.shape_archetype
        clone.properties = dict(self.properties)
        return clone

    @property
    def dimensionality(self) -> int:
        """Dimensionality of the entity's spatial coordinates."""
        if self.centroid:
            return len(self.centroid)
        if self.grid_pos:
            return len(self.grid_pos)
        return 2

    @property
    def position(self) -> tuple[float, ...]:
        """Continuous or discrete coordinates as a float tuple."""
        return self.centroid

    @position.setter
    def position(self, val: tuple[float, ...] | Sequence[float]) -> None:
        self.centroid = tuple(float(x) for x in val)

    @property
    def coordinates(self) -> tuple[float, ...]:
        """Alias for position."""
        return self.centroid

    @coordinates.setter
    def coordinates(self, val: tuple[float, ...] | Sequence[float]) -> None:
        self.centroid = tuple(float(x) for x in val)

    @property
    def reference_frame(self) -> Any:
        """ReferenceFrame defining the entity's coordinate space."""
        return self.properties.get("reference_frame")

    @reference_frame.setter
    def reference_frame(self, val: Any) -> None:
        self.properties["reference_frame"] = val

    @property
    def bounds_nd(self) -> tuple[tuple[float, float], ...]:
        """N-dimensional extents ((min_0, max_0), (min_1, max_1), ...)."""
        if "bounds_nd" in self.properties:
            return tuple(self.properties["bounds_nd"])
        if len(self.bounding_box) == 4 and self.bounding_box != (0, 0, 0, 0):
            return (
                (float(self.bounding_box[0]), float(self.bounding_box[1])),
                (float(self.bounding_box[2]), float(self.bounding_box[3])),
            )
        return tuple((float(c), float(c)) for c in self.centroid)

    @bounds_nd.setter
    def bounds_nd(
        self, val: tuple[tuple[float, float], ...] | Sequence[tuple[float, float]]
    ) -> None:
        self.properties["bounds_nd"] = tuple(val)

    def distance_to(self, other: SpatialEntity | tuple[float, ...] | Sequence[float]) -> float:
        """Compute Euclidean distance to another entity or coordinate point across N dimensions."""
        if isinstance(other, SpatialEntity):
            other_pt = other.centroid
        else:
            other_pt = tuple(float(x) for x in other)

        if len(self.centroid) != len(other_pt):
            raise ValueError(
                f"Dimension mismatch in distance_to: {len(self.centroid)}D entity vs {len(other_pt)}D point"
            )

        return math.sqrt(sum((a - b) ** 2 for a, b in zip(self.centroid, other_pt)))

    @property
    def feature_id(self) -> Any:
        """Generic perceptual feature identifier."""
        props = self.properties
        if "feature_id" in props:
            return props["feature_id"]
        return props.get("visual_id", 0)

    @feature_id.setter
    def feature_id(self, val: Any) -> None:
        self.properties["feature_id"] = val
        self.properties["visual_id"] = val

    @property
    def color(self) -> int:
        """Backward-compatible access to visual property."""
        return self.properties.get("visual_id", 0)

    @color.setter
    def color(self, val: int) -> None:
        self.properties["visual_id"] = val
        self.properties["feature_id"] = val

    def get_compound_signature(self) -> dict[str, Any]:
        """Position-invariant compound geometric and perceptual signature.

        Captures:
        - feature_id: visual token, color, or feature ID
        - shape_category: 'point', 'line_h', 'line_v', 'rect', 'complex', or 'irregular'
        - size_bucket: 'point' (1), 'small' (2-4), 'medium' (5-16), 'large' (17-64), 'xlarge' (>64)
        - aspect: 'square', 'wide', or 'tall'
        - area: exact area
        - height: bounding box height
        - width: bounding box width
        """
        bb = self.bounding_box
        h = max(1, bb[1] - bb[0] + 1) if bb else 1
        w = max(1, bb[3] - bb[2] + 1) if bb else 1
        if self.shape_archetype is not None:
            h = getattr(self.shape_archetype, "height", h)
            w = getattr(self.shape_archetype, "width", w)

        area = self.area if self.area > 0 else (h * w)

        if area <= 1:
            shape_cat = "point"
            size_bucket = "point"
        else:
            if h == 1 and w > 1:
                shape_cat = "line_h"
            elif w == 1 and h > 1:
                shape_cat = "line_v"
            elif area == h * w:
                shape_cat = "rect"
            elif self.shape_archetype is not None and getattr(
                self.shape_archetype, "canonical_id", None
            ):
                shape_cat = "complex"
            else:
                shape_cat = "irregular"

            if area <= 4:
                size_bucket = "small"
            elif area <= 16:
                size_bucket = "medium"
            elif area <= 64:
                size_bucket = "large"
            else:
                size_bucket = "xlarge"

        aspect_val = w / max(1, h)
        if aspect_val >= 1.5:
            aspect = "wide"
        elif aspect_val <= 0.67:
            aspect = "tall"
        else:
            aspect = "square"

        return {
            "feature_id": self.feature_id,
            "shape_category": shape_cat,
            "size_bucket": size_bucket,
            "aspect": aspect,
            "area": area,
            "height": h,
            "width": w,
        }

    def get_signature_key(self) -> str:
        """Compact canonical string key representing the compound signature.

        Format: 'f{feature_id}_s{shape_category}_z{size_bucket}'
        Example: 'f3_srect_zsmall', 'f2_sline_v_zlarge', 'f0_spoint_zpoint'
        """
        if "signature_key" in self.properties:
            return str(self.properties["signature_key"])
        sig = self.get_compound_signature()
        key = f"f{sig['feature_id']}_s{sig['shape_category']}_z{sig['size_bucket']}"
        self.properties["signature_key"] = key
        return key
