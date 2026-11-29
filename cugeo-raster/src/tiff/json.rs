// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn json_u16_array(values: &[u16]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(u16::to_string)
            .collect::<Vec<_>>()
            .join(",")
    )
}

fn read_plan_json(plan: &ReadPlan) -> String {
    let reason = plan.unsupported_reason().map_or_else(
        || "null".into(),
        |value| format!("\"{}\"", json_escape(value)),
    );
    let decoded_bytes = plan
        .decoded_bytes()
        .map_or_else(|| "null".into(), |value| value.to_string());
    let amplification = plan
        .read_amplification()
        .map_or_else(|| "null".into(), json_f64);
    let output_residency = match plan.output_residency() {
        Residency::Host => "host",
        Residency::PinnedHost => "pinned-host",
        Residency::CudaDevice => "cuda-device",
    };
    let destination_layout = match plan.destination_layout_detail() {
        Layout::TightlyPackedBip => "packed-interleaved",
        Layout::PitchedBip => "pitched-bip",
        Layout::TightlyPackedBil => "bil",
        Layout::PitchedBil => "pitched-bil",
        Layout::TightlyPackedBsq => "bsq",
        Layout::PitchedBsq => "pitched-bsq",
        Layout::SingleBandPacked => "single-band-packed",
        Layout::GeneralStrided => "strided",
    };
    let conversions = format!(
        "[{}]",
        plan.conversions()
            .iter()
            .map(|conversion| format!("\"{}\"", conversion.name()))
            .collect::<Vec<_>>()
            .join(",")
    );
    let destination_layout_class = plan.destination_layout().as_str();
    let window = plan.window();
    format!(
        concat!(
            "{{\"schema_version\":1,\"operation\":\"read\",",
            "\"parser\":\"native-tiff\",\"backend\":\"{}\",",
            "\"output_residency\":\"{}\",\"executable\":{},",
            "\"unsupported_reason\":{},\"image_index\":{},",
            "\"window\":[{},{},{},{}],\"sample_type\":\"{}\",",
            "\"storage_layout\":\"{}\",",
            "\"compression\":\"{}\",\"block_width\":{},",
            "\"block_height\":{},\"selected_chunks\":{},",
            "\"selected_bytes\":{},\"decoded_bytes\":{},",
            "\"read_amplification\":{},\"io_strategy\":\"{}\",",
            "\"destination_layout\":\"{}\",",
            "\"destination_layout_assumption\":\"{}\",",
            "\"conversions\":{},",
            "\"temporary_bytes\":{},\"cached_selected_chunks\":{},",
            "\"chunk_cache_capacity_bytes\":{},",
            "\"chunk_cache_resident_bytes\":{},",
            "\"chunk_cache_high_water_bytes\":{},",
            "\"working_memory_high_water_bytes\":{}}}"
        ),
        plan.backend().name(),
        output_residency,
        plan.is_executable(),
        reason,
        plan.image_index(),
        window.x(),
        window.y(),
        window.width(),
        window.height(),
        plan.sample_type_name(),
        plan.storage_layout().name(),
        plan.compression().name(),
        plan.block_width(),
        plan.block_height(),
        plan.selected_chunks(),
        plan.selected_bytes(),
        decoded_bytes,
        amplification,
        plan.io_strategy().name(),
        destination_layout_class,
        destination_layout,
        conversions,
        plan.temporary_bytes(),
        plan.cached_selected_chunks(),
        plan.chunk_cache_capacity_bytes(),
        plan.chunk_cache_resident_bytes(),
        plan.chunk_cache_high_water_bytes(),
        plan.working_memory_high_water_bytes(),
    )
}

fn json_f64_array(values: &[f64]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(|value| json_f64(*value))
            .collect::<Vec<_>>()
            .join(",")
    )
}

fn rpc_json(model: &RpcMetadata) -> String {
    let Some(value) = model.geotiff_tag() else {
        let domain = model.text_domain().expect("RPC text domain");
        let items: std::collections::BTreeMap<_, _> = domain
            .items
            .iter()
            .filter_map(|item| item.key.as_ref().map(|key| (key, &item.value)))
            .collect();
        return format!(
            "{{\"domain\":{}}}",
            serde_json::to_string(&items).expect("RPC strings")
        );
    };
    format!(
        concat!(
            "{{\"convention\":\"RPC00B\",\"pixel_reference\":\"center\",",
            "\"err_bias\":{},\"err_random\":{},\"line_offset\":{},",
            "\"sample_offset\":{},\"latitude_offset\":{},",
            "\"longitude_offset\":{},\"height_offset\":{},",
            "\"line_scale\":{},\"sample_scale\":{},\"latitude_scale\":{},",
            "\"longitude_scale\":{},\"height_scale\":{},",
            "\"line_numerator\":{},\"line_denominator\":{},",
            "\"sample_numerator\":{},\"sample_denominator\":{}}}"
        ),
        json_f64(value[0]),
        json_f64(value[1]),
        json_f64(value[2]),
        json_f64(value[3]),
        json_f64(value[4]),
        json_f64(value[5]),
        json_f64(value[6]),
        json_f64(value[7]),
        json_f64(value[8]),
        json_f64(value[9]),
        json_f64(value[10]),
        json_f64(value[11]),
        json_f64_array(&value[12..32]),
        json_f64_array(&value[32..52]),
        json_f64_array(&value[52..72]),
        json_f64_array(&value[72..92]),
    )
}

fn json_f64(value: f64) -> String {
    if value.is_nan() {
        "\"NaN\"".into()
    } else if value == f64::INFINITY {
        "\"Infinity\"".into()
    } else if value == f64::NEG_INFINITY {
        "\"-Infinity\"".into()
    } else {
        value.to_string()
    }
}
