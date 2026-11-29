# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordered complete-field selection and declared per-product resource inventories."""

from pathlib import Path


def configurations(configuration):
    """Partition declared identities by product, retaining shared terrain in each.

    Extra declarations remain in an inventory so native inventory checks reject
    them. Product discovery and missing identity generation belong to the caller.
    """
    neighbors = configuration.get("l1c_neighbors", ())
    if not isinstance(neighbors, (list, tuple)) or any(
        not isinstance(p, (str, Path)) for p in neighbors
    ):
        raise TypeError("l1c_neighbors must be an ordered list or tuple of product paths")
    products = [configuration["l1c"], *neighbors]
    roots = [Path(p).resolve() for p in products]
    result = []
    for product, root in zip(products, roots, strict=True):
        child = dict(configuration, l1c=product)
        child.pop("l1c_neighbors", None)
        child["geometry"] = dict(configuration["geometry"])
        child["geometry"]["resource_sha256"] = {
            path: digest
            for path, digest in configuration["geometry"]["resource_sha256"].items()
            if root in Path(path).resolve().parents
            or not any(other in Path(path).resolve().parents for other in roots)
        }
        result.append(child)
    return result


def take_complete(missing, required, *, array_module):
    """Select still-missing samples with every required field finite, in place.

    Arrays broadcast to the missing mask. NumPy and CuPy share this selection
    contract; device callers must enter their stream before calling.
    """
    if not required:
        raise ValueError("Selection requires at least one geometry field")
    take = missing.copy()
    for value in required:
        take &= array_module.isfinite(value)
    missing &= ~take
    return take


def native_selection_invariant(reference_means, band_means):
    """Sufficient host-only bound for immutable native-plan selection reuse.

    Each product supplies (viewing zenith, viewing azimuth) in degrees. Within
    native bounds, Float32 zenith and relative azimuth stay finite wherever the
    shared solar azimuth is finite. Missing or unproven means require complete
    selection. This does not establish validity of arbitrary relative arrays.
    """
    return (
        bool(reference_means)
        and len(reference_means) == len(band_means)
        and all(
            0 <= zenith <= 90 and 0 <= azimuth <= 360
            for zenith, azimuth in (*reference_means, *band_means)
        )
    )


def compose_selected_fields(common, selection, relative_azimuths, viewing_zeniths, *, array_module):
    """Reuse proven product masks and five immutable invariant field arrays.

    The caller proves complete selection is unchanged; no validity checks or
    device reductions run here. Masks are disjoint; samples outside every mask
    remain NaN. Relative inputs may reuse storage between yields. Returned arrays
    retain invariant owners and copy band-dependent values on the caller stream.
    """
    xp = array_module
    if xp.__name__ == "cupy":
        from cugeo.raster.extensions.sentinel2._surface_geometry import _SurfaceGeometryComposition
        relative = xp.empty(common[0].shape, xp.float32)
        viewing = xp.empty(common[0].shape, xp.float32)
        with _SurfaceGeometryComposition(xp.cuda.get_current_stream()) as composition:
            for index, (azimuth, zenith) in enumerate(zip(relative_azimuths, viewing_zeniths, strict=True)):
                z = zenith if hasattr(zenith, "shape") else xp.full((1, 1), zenith, xp.float32)
                composition.compose((azimuth, z), out=(relative, viewing), selection=selection,
                                    product_index=index, reuse=True)
        return (common[0], relative, *common[2:]), viewing
    relative = xp.full(common[0].shape, xp.nan, xp.float32)
    viewing = xp.full(common[0].shape, xp.nan, xp.float32)
    for index, (azimuth, zenith) in enumerate(zip(relative_azimuths, viewing_zeniths, strict=True)):
        take = selection == index
        xp.copyto(relative, azimuth, where=take)
        xp.copyto(viewing, xp.float32(zenith), where=take)
    return (common[0], relative, *common[2:]), viewing


def compose_fields(fields, relative_azimuths, viewing_zeniths, *, array_module, reference=None):
    """Compose six geometry fields, viewing zenith and selected product indexes.

    Only relative azimuth and viewing zenith vary by band. Other input fields
    must be invariant for each product. All required fields select together;
    uncovered samples are NaN with product index -1. Relative input arrays may
    reuse storage between iterator yields. Inputs are never modified.

    The NumPy analytic model aliases a reference's five invariant arrays when
    selection agrees. CUDA callers use compose_selected_fields only after a
    host proof; complete CUDA composition owns separate outputs. Returned
    arrays retain their owners.
    """
    if not fields:
        raise ValueError("Composition requires at least one product")
    xp = array_module
    if xp.__name__ == "cupy":
        from cugeo.raster.extensions.sentinel2._surface_geometry import _SurfaceGeometryComposition
        shape = fields[0][0].shape
        output = tuple(xp.empty(shape, xp.float32) for _ in range(7))
        selected = xp.empty(shape, xp.int32)
        with _SurfaceGeometryComposition(xp.cuda.get_current_stream()) as composition:
            for index, (common, azimuth, zenith) in enumerate(zip(fields, relative_azimuths, viewing_zeniths, strict=True)):
                z = zenith if hasattr(zenith, "shape") else xp.full((1, 1), zenith, xp.float32)
                composition.compose((common[0], azimuth, *common[2:], z), out=output,
                                    selection=selected, product_index=index)
        return output[:6], output[6], selected
    shape = fields[0][0].shape
    relative = xp.full(shape, xp.nan, xp.float32)
    viewing = xp.full(shape, xp.nan, xp.float32)
    selected = xp.full(shape, -1, xp.int32)
    missing = xp.ones(shape, dtype=bool)
    for index, (common, azimuth, zenith) in enumerate(
        zip(fields, relative_azimuths, viewing_zeniths, strict=True)
    ):
        zenith = xp.asarray(zenith, dtype=xp.float32)
        take = take_complete(missing, (common[0], azimuth, *common[2:], zenith), array_module=xp)
        xp.copyto(relative, azimuth, where=take)
        xp.copyto(viewing, zenith, where=take)
        xp.copyto(selected, xp.int32(index), where=take)
    if reference is not None and bool(xp.array_equal(selected, reference[1])):
        common = reference[0]
        output = (common[0], relative, *common[2:])
    else:
        output = (
            xp.full(shape, xp.nan, xp.float32),
            relative,
            *(xp.full(shape, xp.nan, xp.float32) for _ in range(4)),
        )
        for index, common in enumerate(fields):
            take = selected == index
            for channel in (0, 2, 3, 4, 5):
                xp.copyto(output[channel], common[channel], where=take)
    return output, viewing, selected
