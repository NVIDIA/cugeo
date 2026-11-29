# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate validated packets into one operation-by-approach scorecard."""

from __future__ import annotations

import html
import pathlib
from collections import defaultdict
from typing import Any

from .common import atomic_write_json, validate_named


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds >= 1:
        return f"{seconds:.3f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.3f} ms"
    return f"{seconds * 1e6:.1f} µs"


def _throughput_value(packet: dict[str, Any]) -> tuple[float | None, str]:
    median = packet["timing"]["summary_seconds"]["median"]
    byte_fields = packet.get("bytes", {})
    if byte_fields.get("decoded") is not None:
        byte_count, basis = byte_fields["decoded"], "decoded"
    else:
        byte_count, basis = byte_fields.get("logical"), "logical"
    if packet["status"] != "passed" or not byte_count or not median:
        return None, basis
    return byte_count / median / 2**30, basis


def _throughput(packet: dict[str, Any]) -> str:
    value, basis = _throughput_value(packet)
    return "—" if value is None else f"{value:.3f} GiB/s {basis}"


def _memory(packet: dict[str, Any]) -> str:
    memory = packet.get("memory", {})
    planned = memory.get("planned_live_bytes")
    peak = memory.get("peak_rss_bytes")
    transferred = packet.get("bytes", {}).get("transferred")
    parts = []
    if planned is not None:
        parts.append(f"planned {planned / 2**20:.1f} MiB")
    if peak is not None:
        parts.append(f"RSS {peak / 2**20:.1f} MiB")
    if transferred is not None:
        parts.append(f"transfer {transferred / 2**20:.1f} MiB")
    return "; ".join(parts) or "memory unmeasured"


def _factor(cugeo_raster_seconds: float, reference_seconds: float) -> str:
    if cugeo_raster_seconds == reference_seconds == 0:
        return "equal within clock resolution"
    if cugeo_raster_seconds == 0:
        return "cugeo-raster faster; factor undefined at zero"
    if reference_seconds == 0:
        return "cugeo-raster slower; factor undefined at zero"
    if cugeo_raster_seconds <= reference_seconds:
        return f"cugeo-raster {reference_seconds / cugeo_raster_seconds:.2f}× faster"
    return f"cugeo-raster {cugeo_raster_seconds / reference_seconds:.2f}× slower"


def _valid_measured_packet(packet: dict[str, Any]) -> bool:
    return (
        packet["status"] == "passed"
        and packet["correctness"]["status"] == "passed"
        and not packet["routes"].get("fallback", False)
        and packet["timing"]["summary_seconds"]["median"] is not None
    )


def _reportable_packets(
    ledger: dict[str, Any], packets: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    visible_ids = {
        row["id"] for row in ledger["rows"] if row["maturity"] != "unsupported"
    }
    return [
        packet
        for packet in packets
        if packet["row_id"] in visible_ids and _valid_measured_packet(packet)
    ]


def build_comparisons(packets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair exact contracts and timing boundaries; never infer a comparator."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for packet in packets:
        group = packet.get("workload", {}).get("comparison_group")
        if group and _valid_measured_packet(packet):
            groups[
                (
                    packet["row_id"],
                    group,
                    packet["workload"]["timing_boundary"],
                )
            ].append(packet)

    comparisons = []
    for (row_id, group, boundary), candidates in sorted(groups.items()):
        cugeo_raster = [
            item
            for item in candidates
            if item["workload"]["implementation"].startswith("cugeo-raster")
        ]
        references = [item for item in candidates if item not in cugeo_raster]
        for subject in cugeo_raster:
            for reference in references:
                subject_median = subject["timing"]["summary_seconds"]["median"]
                reference_median = reference["timing"]["summary_seconds"]["median"]
                subject_cold = subject["timing"].get("cold_wall_seconds")
                reference_cold = reference["timing"].get("cold_wall_seconds")
                subject_rate, subject_basis = _throughput_value(subject)
                reference_rate, reference_basis = _throughput_value(reference)
                comparisons.append(
                    {
                        "row_id": row_id,
                        "comparison_group": group,
                        "timing_boundary": boundary,
                        "cugeo_raster_implementation": subject["workload"]["implementation"],
                        "reference_implementation": reference["workload"]["implementation"],
                        "cugeo_raster_cold_seconds": subject_cold,
                        "reference_cold_seconds": reference_cold,
                        "cold_comparison": (
                            _factor(subject_cold, reference_cold)
                            if subject_cold is not None and reference_cold is not None
                            else None
                        ),
                        "cugeo_raster_warm_median_seconds": subject_median,
                        "reference_warm_median_seconds": reference_median,
                        "warm_comparison": _factor(subject_median, reference_median),
                        "cugeo_raster_throughput_gib_s": subject_rate,
                        "reference_throughput_gib_s": reference_rate,
                        "throughput_basis": (
                            subject_basis if subject_basis == reference_basis else "unlike"
                        ),
                        "throughput_ratio": (
                            subject_rate / reference_rate
                            if subject_rate is not None
                            and reference_rate is not None
                            and subject_basis == reference_basis
                            else None
                        ),
                    }
                )
    return comparisons


def _operation_label(packet: dict[str, Any]) -> str:
    workload = packet["workload"]
    return workload.get("comparison_group") or (
        f"{workload['operation']} · {workload['semantic_variant']}"
    )


def build_operation_matrix(
    ledger: dict[str, Any], packets: list[dict[str, Any]]
) -> tuple[list[str], list[dict[str, Any]]]:
    """Pivot measured supported operations into implementation columns."""
    rows_by_id = {row["id"]: row for row in ledger["rows"]}
    matrix: dict[tuple[str, str, str], dict[str, Any]] = {}
    implementations = set()
    for packet in _reportable_packets(ledger, packets):
        workload = packet["workload"]
        operation = _operation_label(packet)
        key = (packet["row_id"], operation, workload["timing_boundary"])
        row = matrix.setdefault(
            key,
            {
                "row_id": packet["row_id"],
                "maturity": rows_by_id[packet["row_id"]]["maturity"],
                "operation": operation,
                "timing_boundary": workload["timing_boundary"],
                "approaches": {},
            },
        )
        implementation = workload["implementation"]
        if implementation in row["approaches"]:
            raise ValueError(
                f"operation matrix has duplicate {implementation} packet for {key}"
            )
        row["approaches"][implementation] = packet
        implementations.add(implementation)
    columns = sorted(
        implementations,
        key=lambda value: (0 if value.startswith("cugeo-raster") else 1, value),
    )
    return columns, [matrix[key] for key in sorted(matrix)]


def _comparison_notes(
    row: dict[str, Any], implementation: str, comparisons: list[dict[str, Any]]
) -> list[str]:
    if not implementation.startswith("cugeo-raster"):
        return []
    notes = []
    for comparison in comparisons:
        if (
            comparison["row_id"] != row["row_id"]
            or comparison["comparison_group"] != row["operation"]
            or comparison["timing_boundary"] != row["timing_boundary"]
            or comparison["cugeo_raster_implementation"] != implementation
        ):
            continue
        cold = comparison["cold_comparison"]
        warm = comparison["warm_comparison"]
        rate = comparison["throughput_ratio"]
        parts = []
        if cold:
            parts.append(f"cold {cold.removeprefix('cugeo-raster ')}")
        parts.append(f"warm {warm.removeprefix('cugeo-raster ')}")
        if rate is not None:
            parts.append(f"throughput {rate:.2f}×")
        notes.append(
            f"vs {comparison['reference_implementation']}: " + "; ".join(parts)
        )
    return notes


def _markdown_cell(
    packet: dict[str, Any], comparison_notes: list[str]
) -> str:
    timing = packet["timing"]
    summary = timing["summary_seconds"]
    lines = [
        f"cold {_duration(timing.get('cold_wall_seconds'))}",
        (
            f"warm {_duration(summary['median'])} "
            f"({_duration(summary['p10'])}–{_duration(summary['p90'])}, n={summary['count']})"
        ),
        _throughput(packet),
        _memory(packet),
    ]
    lines.extend(comparison_notes)
    raw_path = packet.get("evidence", {}).get("raw_result")
    if raw_path:
        lines.append(f"[raw](<{raw_path}>)")
    return "<br>".join(lines).replace("|", "/")


def _html_cell(packet: dict[str, Any], comparison_notes: list[str]) -> str:
    timing = packet["timing"]
    summary = timing["summary_seconds"]
    lines = [
        f"cold {_duration(timing.get('cold_wall_seconds'))}",
        (
            f"warm {_duration(summary['median'])} "
            f"({_duration(summary['p10'])}–{_duration(summary['p90'])}, n={summary['count']})"
        ),
        _throughput(packet),
        _memory(packet),
    ]
    lines.extend(comparison_notes)
    raw_path = packet.get("evidence", {}).get("raw_result")
    rendered = "".join(f"<div>{html.escape(line)}</div>" for line in lines)
    if raw_path:
        rendered += f'<div><a href="{html.escape(raw_path, quote=True)}">raw</a></div>'
    return rendered


def _validate_inputs(ledger: dict[str, Any], packets: list[dict[str, Any]]) -> None:
    for packet in packets:
        validate_named(packet, "performance-packet.schema.json")
    known_ids = {row["id"] for row in ledger["rows"]}
    unknown = sorted({packet["row_id"] for packet in packets} - known_ids)
    if unknown:
        raise ValueError(f"scorecard packets reference unknown ledger rows: {unknown}")

    boundary_groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    for packet in packets:
        if packet["status"] == "passed":
            boundary_groups[
                (packet["row_id"], packet["workload"]["semantic_variant"])
            ].add(packet["workload"]["timing_boundary"])
    conflicts = [
        {
            "row_id": key[0],
            "semantic_variant": key[1],
            "boundaries": sorted(boundaries),
        }
        for key, boundaries in boundary_groups.items()
        if len(boundaries) > 1
    ]
    if conflicts:
        raise ValueError(f"unlike timing boundaries cannot be aggregated: {conflicts}")


def aggregate(
    ledger: dict[str, Any], packets: list[dict[str, Any]]
) -> tuple[str, str, list[dict[str, Any]]]:
    _validate_inputs(ledger, packets)
    reportable = _reportable_packets(ledger, packets)
    comparisons = build_comparisons(reportable)
    approaches, rows = build_operation_matrix(ledger, packets)
    smoke_only = any(packet.get("evidence", {}).get("profile_note") for packet in reportable)

    lines = [
        "# cugeo-raster characterization matrix",
        "",
        f"Revision: `{ledger['identity'].get('revision')}`; dirty: `{ledger['identity'].get('dirty')}`.",
        "",
        "One measured operation contract appears per row and one implementation per column. Unsupported and unmeasured entries are omitted.",
        "",
        "Cold wall is the first execution after construction/open; warm wall is the steady-state median with p10–p90 and sample count. Comparisons require the same contract and exact timing boundary.",
        "",
    ]
    if smoke_only:
        lines.extend(["Smoke profile: all timing and ratios are descriptive only.", ""])

    headers = ["Capability", "Operation", *approaches]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    if not rows:
        empty_cells = ["—", "No measured correctness-passing supported operations"]
        empty_cells.extend("—" for _ in approaches)
        lines.append("| " + " | ".join(empty_cells) + " |")
    for row in rows:
        cells = [f"`{row['row_id']}` ({row['maturity']})", f"`{row['operation']}`"]
        for implementation in approaches:
            packet = row["approaches"].get(implementation)
            if packet is None:
                cells.append("—")
            else:
                cells.append(
                    _markdown_cell(
                        packet,
                        _comparison_notes(row, implementation, comparisons),
                    )
                )
        lines.append("| " + " | ".join(cells) + " |")
    markdown = "\n".join(lines) + "\n"

    header_html = "".join(f"<th>{html.escape(value)}</th>" for value in headers)
    body_rows = []
    for row in rows:
        cells = [
            f"<td><code>{html.escape(row['row_id'])}</code><div class=meta>{html.escape(row['maturity'])}</div></td>",
            f"<td><code>{html.escape(row['operation'])}</code><details><summary>timing boundary</summary>{html.escape(row['timing_boundary'])}</details></td>",
        ]
        for implementation in approaches:
            packet = row["approaches"].get(implementation)
            if packet is None:
                cells.append('<td class="empty">—</td>')
            else:
                content = _html_cell(
                    packet,
                    _comparison_notes(row, implementation, comparisons),
                )
                cells.append(f"<td>{content}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    if not body_rows:
        body_rows.append(
            f'<tr><td colspan="{len(headers)}">No measured correctness-passing supported operations.</td></tr>'
        )
    smoke_html = (
        "<p><strong>Smoke profile:</strong> all timing and ratios are descriptive only.</p>"
        if smoke_only
        else ""
    )
    html_document = (
        '<!doctype html><meta charset="utf-8"><title>cugeo-raster characterization matrix</title>'
        "<style>body{font:14px system-ui;margin:2rem}.table-wrap{overflow-x:auto}"
        "table{border-collapse:collapse;min-width:100%}th,td{border:1px solid #bbb;"
        "padding:.45rem;vertical-align:top}th{background:#f4f4f4;position:sticky;top:0}"
        "td:not(:nth-child(-n+2)){white-space:nowrap}.meta,details{color:rgb(102,102,102);font-size:.85em;"
        "margin-top:.25rem}.empty{text-align:center;color:rgb(136,136,136)}</style>"
        "<h1>cugeo-raster characterization matrix</h1>"
        f"<p>Revision: <code>{html.escape(str(ledger['identity'].get('revision')))}</code>; "
        f"dirty: <code>{ledger['identity'].get('dirty')}</code>.</p>"
        "<p>One measured operation contract appears per row and one implementation per column. "
        "Unsupported and unmeasured entries are omitted.</p>"
        "<p>Cold wall is the first execution after construction/open; warm wall is the "
        "steady-state median. Comparisons require the same contract and timing boundary.</p>"
        f"{smoke_html}<div class=table-wrap><table><thead><tr>{header_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table></div>"
    )
    return markdown, html_document, rows


def write_reports(
    ledger: dict[str, Any],
    packets: list[dict[str, Any]],
    markdown_path: pathlib.Path,
    html_path: pathlib.Path,
    comparisons_path: pathlib.Path,
) -> None:
    markdown, html_document, _ = aggregate(ledger, packets)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown)
    html_path.write_text(html_document + "\n")
    reportable = _reportable_packets(ledger, packets)
    atomic_write_json(
        comparisons_path,
        {
            "schema_version": 1,
            "role": "matched-standard-pipeline-comparisons",
            "policy": (
                "supported or experimental capability, same comparison_group, exact "
                "timing boundary, passing correctness, and no fallback"
            ),
            "comparisons": build_comparisons(reportable),
        },
    )
