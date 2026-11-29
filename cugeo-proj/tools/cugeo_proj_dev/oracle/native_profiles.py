# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent PROJ selection for native-profile qualification."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable


@dataclasses.dataclass(frozen=True)
class ExplicitPipelineOracle:
    """A literal PROJ pipeline with CRS metadata retained for error metrics."""

    transformer: Any
    source_crs: Any
    target_crs: Any
    description: str

    @property
    def definition(self) -> str:
        return str(self.transformer.definition)

    def transform(self, *args: Any, **kwargs: Any) -> Any:
        return self.transformer.transform(*args, **kwargs)


def oracle_transforms(
    pair: Any,
    pyproj: Any,
    *,
    error_type: Callable[[str], Exception] = ValueError,
) -> tuple[Any, Any, Any]:
    """Return directional, forward, and inverse independent PROJ oracles."""
    selection = pair.profile.get("setup_validity", {}).get("oracle_selection", {})
    if selection.get("kind") == "explicit-PROJ-pipeline":
        source = pair.profile.get("source")
        target = pair.profile.get("target")
        if not isinstance(source, str) or not isinstance(target, str):
            raise error_type(
                f"{pair.profile_id}: explicit pipeline requires scalar source/target CRS"
            )
        projection_tokens = [token for token in target.split() if token != "+type=crs"]
        if not projection_tokens or not all(
            token.startswith("+") for token in projection_tokens
        ):
            raise error_type(
                f"{pair.profile_id}: target is not an explicit PROJ projection"
            )
        projection = " ".join(projection_tokens)
        forward_pipeline = (
            "+proj=pipeline "
            "+step +proj=unitconvert +xy_in=deg +xy_out=rad "
            f"+step {projection}"
        )
        inverse_pipeline = (
            "+proj=pipeline "
            f"+step +inv {projection} "
            "+step +proj=unitconvert +xy_in=rad +xy_out=deg"
        )
        source_crs = pyproj.CRS.from_user_input(source)
        target_crs = pyproj.CRS.from_user_input(target)
        forward = ExplicitPipelineOracle(
            pyproj.Transformer.from_pipeline(forward_pipeline),
            source_crs,
            target_crs,
            "explicit registry PROJ pipeline (forward)",
        )
        inverse = ExplicitPipelineOracle(
            pyproj.Transformer.from_pipeline(inverse_pipeline),
            target_crs,
            source_crs,
            "explicit registry PROJ pipeline (inverse)",
        )
        directional = forward if pair.direction == "forward" else inverse
        return directional, forward, inverse

    if selection.get("kind") is not None:
        raise error_type(
            f"{pair.profile_id}: unsupported oracle selection {selection.get('kind')!r}"
        )

    directional = pyproj.Transformer.from_crs(
        pair.source,
        pair.target,
        always_xy=True,
        allow_ballpark=False,
    )
    if pair.direction == "forward":
        forward = directional
        inverse = pyproj.Transformer.from_crs(
            pair.target,
            pair.source,
            always_xy=True,
            allow_ballpark=False,
        )
    else:
        inverse = directional
        forward = pyproj.Transformer.from_crs(
            pair.target,
            pair.source,
            always_xy=True,
            allow_ballpark=False,
        )
    return directional, forward, inverse
