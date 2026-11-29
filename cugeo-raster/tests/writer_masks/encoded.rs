// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn model_pack(values: &[u8], width: usize) -> Vec<u8> {
    values
        .chunks(width)
        .flat_map(|row| {
            row.chunks(8)
                .map(|part| {
                    let mut text: String = part
                        .iter()
                        .map(|v| if *v == 0 { '0' } else { '1' })
                        .collect();
                    text.extend(std::iter::repeat_n('0', 8 - part.len()));
                    u8::from_str_radix(&text, 2).unwrap()
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

fn model_replace(model: &mut [u8], width: usize, window: Window, values: &[u8]) {
    for (index, &value) in values.iter().enumerate() {
        model
            [(window.y() + index / window.width()) * width + window.x() + index % window.width()] =
            u8::from(value != 0);
    }
}

fn encoded_snapshot(mask: &mut MaskStaging, width: usize, height: usize) -> Vec<u8> {
    let mut bytes = vec![93; width.div_ceil(8) * height];
    mask.copy_block(
        Window::new(0, 0, width, height).unwrap(),
        [height, width],
        &mut [0; 3],
        &mut bytes,
    )
    .unwrap();
    bytes
}

#[test]
fn encoded_state_mixed_replacements_match_independent_binary_rows_and_blocks() {
    for width in [1, 7, 8, 9, 37, 129] {
        let height = 19;
        let dir = Directory::new();
        let admission = MemoryAdmission::try_new(1 << 20, 32).unwrap();
        let mut mask = MaskStaging::new(
            dir.private_file(),
            width,
            &profile(width.div_ceil(8), height),
            8,
            &admission,
        )
        .unwrap();
        assert_eq!(
            mask.disk_usage().unwrap().logical_bytes,
            (width.div_ceil(8) * height) as u64
        );
        let mut model = vec![0; width * height];
        assert_eq!(
            encoded_snapshot(&mut mask, width, height),
            model_pack(&model, width)
        );
        for step in 0..18 {
            let x = step % width;
            let y = step % 5;
            let w = (1 + step * 7).min(width - x);
            let h = 1 + step % (height - y);
            let window = Window::new(x, y, w, h).unwrap();
            let values: Vec<_> = (0..w * h)
                .map(|i| [0, 1, 128, 255][(i + step) % 4])
                .collect();
            if step % 2 == 0 {
                let row_stride = w * 2 + 3;
                let mut backing = vec![93; row_stride * h + 3];
                for row in 0..h {
                    for col in 0..w {
                        backing[row * row_stride + col * 2 + 1] = values[row * w + col];
                    }
                }
                let canaries = backing.clone();
                let source = view(&backing[1..], w, h, row_stride, 2);
                mask.write_host(window, &source, &mut [0; 31]).unwrap();
                assert_eq!(backing, canaries);
            } else {
                let mut packed = model_pack(&values, w);
                if w % 8 != 0 {
                    for byte in packed
                        .iter_mut()
                        .skip(w.div_ceil(8) - 1)
                        .step_by(w.div_ceil(8))
                    {
                        *byte |= (1 << (8 - w % 8)) - 1;
                    }
                }
                let canaries = packed.clone();
                mask.write_packed(window, &packed, &mut [0; 3]).unwrap();
                assert_eq!(packed, canaries);
            }
            model_replace(&mut model, width, window, &values);
            assert_eq!(
                encoded_snapshot(&mut mask, width, height),
                model_pack(&model, width)
            );
        }
        let full = Window::new(0, 0, width, height).unwrap();
        let values: Vec<_> = (0..width * height).map(|i| u8::from(i % 3 != 0)).collect();
        mask.write_packed(full, &model_pack(&values, width), &mut [0; 7])
            .unwrap();
        model_replace(&mut model, width, full, &values);
        for y in (0..height).step_by(7) {
            for x in (0..width).step_by(13) {
                let w = 13.min(width - x);
                let h = 7.min(height - y);
                let mut bytes = vec![93; 17_usize.div_ceil(8) * 11];
                mask.copy_block(
                    Window::new(x, y, w, h).unwrap(),
                    [11, 17],
                    &mut [0; 2],
                    &mut bytes,
                )
                .unwrap();
                let padded: Vec<_> = (0..11)
                    .flat_map(|r| (0..17).map(move |c| (r, c)))
                    .map(|(r, c)| {
                        if r < h && c < w {
                            model[(y + r) * width + x + c]
                        } else {
                            0
                        }
                    })
                    .collect();
                assert_eq!(bytes, model_pack(&padded, 17));
            }
        }
        drop(mask);
        assert_eq!(admission.info().unwrap().current_bytes, 0);
    }
}

#[test]
fn encoded_state_preflight_refusals_preserve_rows_and_real_faults_are_terminal() {
    let dir = Directory::new();
    let (width, height) = (37, 19);
    let admission = MemoryAdmission::try_new(1 << 20, 32).unwrap();
    let file = dir.private_file();
    let fault = file.try_clone().unwrap();
    let mut mask = MaskStaging::new(
        file,
        width,
        &profile(width.div_ceil(8), height),
        8,
        &admission,
    )
    .unwrap();
    let full = Window::new(0, 0, width, height).unwrap();
    let values = vec![255; width * height];
    mask.write_host(full, &view(&values, width, height, width, 1), &mut [0; 41])
        .unwrap();
    let before = encoded_snapshot(&mut mask, width, height);
    assert!(matches!(
        mask.write_packed(full, &[0; 1], &mut [0; 8]),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        mask.write_packed(Window::new(width, 0, 1, 1).unwrap(), &[0], &mut [0; 8]),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        mask.write_packed(full, &before, &mut [0; 1]),
        Err(Error::Buffer(_))
    ));
    assert!(matches!(
        mask.write_host(full, &view(&values, width, height, width, 1), &mut [0; 10]),
        Err(Error::Buffer(_))
    ));
    assert_eq!(encoded_snapshot(&mut mask, width, height), before);
    fault.set_len(0).unwrap();
    assert!(matches!(
        mask.write_packed(full, &before, &mut [0; 4]),
        Err(Error::Io(_))
    ));
    fault.set_len(before.len() as u64).unwrap();
    assert!(matches!(
        mask.write_packed(full, &before, &mut [0; 4]),
        Err(Error::Io(_))
    ));
    assert!(matches!(
        mask.copy_block(
            full,
            [height, width],
            &mut [0; 4],
            &mut vec![0; before.len()]
        ),
        Err(Error::Io(_))
    ));
    drop(mask);
    assert_eq!(admission.info().unwrap().current_bytes, 0);
    let tiny = MemoryAdmission::try_new(1, 1).unwrap();
    assert!(matches!(
        MaskStaging::new(
            dir.private_file(),
            width,
            &profile(width.div_ceil(8), height),
            8,
            &tiny
        ),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(tiny.info().unwrap().current_bytes, 0);
}

#[test]
fn encoded_state_real_record_and_buffer_budget_boundary_releases_on_failure() {
    // dataset-writer-contract.md: managed native resident records and bounded
    // buffers are admitted; the independently sized disk payload is separate.
    let dir = Directory::new();
    let (width, height) = (109_usize, 63);
    let minimum = std::mem::size_of::<MaskStaging>() + 8;
    let below = MemoryAdmission::try_new(minimum - 1, 2).unwrap();
    assert!(matches!(
        MaskStaging::new(
            dir.private_file(),
            width,
            &profile(width.div_ceil(8), height),
            8,
            &below
        ),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(below.info().unwrap().current_bytes, 0);
    let exact = MemoryAdmission::try_new(minimum, 2).unwrap();
    let mask = MaskStaging::new(
        dir.private_file(),
        width,
        &profile(width.div_ceil(8), height),
        8,
        &exact,
    )
    .unwrap();
    assert_eq!(
        mask.disk_usage().unwrap().logical_bytes,
        (width.div_ceil(8) * height) as u64
    );
    drop(mask);
    assert_eq!(exact.info().unwrap().current_bytes, 0);
}
