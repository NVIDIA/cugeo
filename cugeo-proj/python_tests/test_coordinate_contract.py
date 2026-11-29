# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier rejection of ambiguous computational-domain authority."""
import copy
import json
import tempfile
from pathlib import Path

from tools import generate
from tools.cugeo_proj_dev.generation import registry_validation
from tools.cugeo_proj_dev.registry.operations import RegistryError, load_operations
import pytest


def canonical():
    return json.loads((generate.ROOT / "registry/operations.json").read_text())


def wgs84_utm_profile():
    profile = next((profile for operation in canonical()["operations"]
                    for profile in operation["profiles"] if profile["id"] == "wgs84-utm"), None)
    assert profile is not None
    return profile


def rejected(candidate):
    assert registry_validation.validate_registry(candidate)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "registry.json"
        path.write_text(json.dumps(candidate))
        with pytest.raises(RegistryError):
            load_operations(path)


def test_canonical_registry_satisfies_coordinate_contract():
    source = canonical()
    assert not registry_validation.validate_registry(source)
    assert load_operations(generate.ROOT / "registry/operations.json") == source


def test_reference_successful_offzone_refusal_is_a_capability_gap():
    import numpy as np
    import pyproj
    from tools.cugeo_proj_dev.qualification.native_profiles import evaluate, pairs

    corpus = pairs.Corpus()
    for x, y in [(199980., 3100020.), (500000., 3100020.)]:
        corpus.append(x, y, valid=True, status=0, category="reference-acceptance")
    oracle = pyproj.Transformer.from_crs(32617, 4326, always_xy=True)
    statuses = np.array([3, 0])
    np.testing.assert_array_equal(evaluate.reference_success_refusals(corpus, oracle, statuses), [0])
    statuses[0] = 0
    assert evaluate.reference_success_refusals(corpus, oracle, statuses).size == 0


def test_reference_refusal_filter_excludes_invalid_masked_and_reference_rejected_rows():
    import numpy as np
    import pyproj
    from tools.cugeo_proj_dev.qualification.native_profiles import evaluate, pairs

    corpus = pairs.Corpus()
    for x, y, valid in [(np.nan, 0., True), (199980., 3100020., False), (1e300, 0., True)]:
        corpus.append(x, y, valid=valid, status=0, category="reference-filtering")
    oracle = pyproj.Transformer.from_crs(32617, 4326, always_xy=True)
    reference_x, reference_y = oracle.transform(corpus.x, corpus.y, errcheck=False)
    finite_reference = np.isfinite(reference_x) & np.isfinite(reference_y)
    np.testing.assert_array_equal(finite_reference, [False, True, False])
    assert np.isfinite(corpus.x[2])
    assert evaluate.reference_success_refusals(corpus, oracle, np.array([2, 1, 3])).size == 0


def test_reference_runtime_must_match_the_selected_algorithm_runtime():
    from tools.cugeo_proj_dev.qualification.identity import QualificationError
    from tools.cugeo_proj_dev.qualification.native_profiles import evaluate

    evaluate.validate_reference_runtime({"proj_version": "9.9.0"}, "9.9.0")
    for identity, version in [({}, "9.9.0"), ({"proj_version": "9.9.0"}, ""),
                              ({"proj_version": "9.9.0"}, "9.8.1")]:
        with pytest.raises(QualificationError):
            evaluate.validate_reference_runtime(identity, version)


def shared_candidate(case):
    candidate = canonical()
    parts = case["path"].split("/")[1:]
    owner = candidate
    for part in parts[:-1]:
        owner = owner[int(part)] if isinstance(owner, list) else owner[part]
    key = int(parts[-1]) if isinstance(owner, list) else parts[-1]
    if case.get("remove"):
        del owner[key]
    else:
        owner[key] = "__RAW_NUMBER__" if "raw_number" in case else case["value"]
    return json.loads(json.dumps(candidate).replace('"__RAW_NUMBER__"', case.get("raw_number", "null")))


CONTROLS = json.loads((generate.ROOT / "tests/fixtures/coordinate-contract-controls.json").read_text())


@pytest.mark.parametrize("case", CONTROLS, ids=lambda case: case["id"])
def test_shared_malformed_contract(case, tmp_path):
    candidate = shared_candidate(case)
    if case.get("valid"):
        assert not registry_validation.validate_registry(candidate)
        path = tmp_path / "registry.json"
        path.write_text(json.dumps(candidate))
        assert load_operations(path) == candidate
    else:
        rejected(candidate)


def test_evaluator_fails_a_proj_successful_refusal_despite_matching_legacy_status():
    import contextlib
    import numpy as np
    import pyproj
    from tools.cugeo_proj_dev.qualification.native_profiles import evaluate, pairs

    pair = next(p for p in pairs.concrete_pairs("tmerc", wgs84_utm_profile(), "inverse")
                if p.source == "EPSG:32617")
    oracle = pyproj.Transformer.from_crs(32617, 4326, always_xy=True)
    forward = pyproj.Transformer.from_crs(4326, 32617, always_xy=True)
    x, y = [199980., 500000.], [3100020., 3100020.]
    expected_x, expected_y = oracle.transform(x, y, errcheck=True)
    corpus = pairs.Corpus()
    for i, status in enumerate([3, 0]):
        corpus.append(x[i], y[i], valid=True, status=status, category="offzone-refusal" if i == 0 else "compared-success",
                      expected=(expected_x[i], expected_y[i]))

    class Execution:
        def wait(self):
            return np.array([np.nan, expected_x[1]]), np.array([np.nan, expected_y[1]]), np.array([3, 0])
        def close(self):
            pass

    class Transformer:
        def enqueue_device(self, *args, **kwargs):
            return Execution()

    class Arrays:
        float64, bool_ = np.float64, np.bool_
        asarray, asnumpy = staticmethod(np.asarray), staticmethod(np.asarray)

    result = evaluate.evaluate_corpus(pair, corpus, Transformer(), oracle, forward, Arrays(), contextlib.nullcontext(), 1e-6)
    assert result["comparison_rows"] == 1
    assert result["status_mismatch_count"] == 0
    assert result["maximum_horizontal_error_metres"] == 0
    assert result["result"] == "fail"
    assert result["reference_success_refused_count"] == 1


@pytest.mark.parametrize("runtime", [None, "", "different-runtime", "matching"],
                         ids=["missing", "empty", "mismatched", "matching"])
def test_qualify_pair_requires_matching_reference_runtime(runtime, monkeypatch):
    import contextlib
    from types import SimpleNamespace
    import numpy as np
    import pyproj
    from tools.cugeo_proj_dev.qualification.native_profiles import evaluate, pairs

    pair = next(p for p in pairs.concrete_pairs("tmerc", wgs84_utm_profile(), "inverse")
                if p.source == "EPSG:32617")
    oracle = pyproj.Transformer.from_crs(32617, 4326, always_xy=True)
    expected_x, expected_y = oracle.transform([500000.], [3100020.], errcheck=True)
    corpus = pairs.Corpus()
    corpus.append(500000., 3100020., valid=True, status=0, category="compared-success",
                  expected=(expected_x[0], expected_y[0]))
    identity = {} if runtime is None else {"proj_version": pyproj.proj_version_str if runtime == "matching" else runtime}

    class Execution:
        def wait(self):
            return np.array(expected_x), np.array(expected_y), np.array([0])
        def close(self):
            pass

    class Transformer:
        @classmethod
        def from_crs(cls, *args):
            return cls()
        def explain(self):
            return identity
        def prepared_explain(self):
            return {}
        def enqueue_device(self, *args, **kwargs):
            return Execution()
        def close(self):
            pass

    class Arrays:
        float64, bool_ = np.float64, np.bool_
        asarray, asnumpy = staticmethod(np.asarray), staticmethod(np.asarray)

    monkeypatch.setattr(evaluate, "inverse_corpus", lambda *args: corpus)
    native = SimpleNamespace(Transformer=Transformer, UnsupportedError=RuntimeError)
    result = evaluate.qualify_pair(pair, 1, 1, 1e-6, native, pyproj, Arrays(), contextlib.nullcontext())
    if runtime == "matching":
        assert result["result"] == "pass"
        assert result["comparison_rows"] == 1
        assert result["maximum_horizontal_error_metres"] == 0
        assert result["status_mismatch_count"] == 0
    else:
        assert result["result"] == "fail"
        assert result["comparison_rows"] == 0
        assert result["errors"][0]["kind"] == "execution-error"
