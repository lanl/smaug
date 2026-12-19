"""Edge-path tests for reporting, toolpack loading and agent schema helpers.

Covers ``smaug.reporting.csv_export`` (empty / sparse / legacy registries),
``smaug.reporting.bo_health`` (text rendering, parameter encoding, prior
lookup, severity ranking, best-so-far trace), ``smaug.toolpack`` (reference
parsing and every ``load_toolpack`` validation error) and
``smaug.agents.utils`` (tool validation and JSON-schema type rendering).
"""

import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import toolpack_dict, write_yaml
from pydantic import BaseModel

from smaug.agents.utils import (
    _ensure_decorated,
    _ensure_tool_has_required_args,
    _field_list_from_args_schema,
)
from smaug.reporting.bo_health import (
    BoHealthReport,
    DiagnosticResult,
    Recommendation,
    _best_so_far_trace,
    _effective_prior_median,
    _fmt,
    _load_json,
    _normalize_params,
    build_bo_health_report,
    load_bo_diagnostics,
    render_report_text,
)
from smaug.reporting.csv_export import export_params_metrics_csv
from smaug.tools.toy import branin
from smaug.toolpack import _import_ref, _split_ref, load_toolpack


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _read_csv(path: str) -> list[list[str]]:
    """Read a CSV file into a list of rows."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


def _write_json(path: Path, payload: object) -> Path:
    """Write ``payload`` as JSON to ``path`` and return the path."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return path


# ---------------------------------------------------------------------------
# csv_export
# ---------------------------------------------------------------------------
def test_csv_export_missing_registry_raises(tmp_path: Path) -> None:
    """A run dir without job_registry.json raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="job_registry.json"):
        export_params_metrics_csv(str(tmp_path))
    assert not (tmp_path / "metrics.csv").exists()


def test_csv_export_non_mapping_registry_raises(tmp_path: Path) -> None:
    """A top-level JSON list is rejected with ValueError."""
    _write_json(tmp_path / "job_registry.json", [1, 2])
    with pytest.raises(ValueError, match="must be a mapping"):
        export_params_metrics_csv(str(tmp_path))


@pytest.mark.parametrize(
    "registry",
    [{}, {"completed_jobs": {}}, {"completed_jobs": "weird"}, {"completed_jobs": 5}],
    ids=["no-key", "empty-dict", "string", "number"],
)
def test_csv_export_no_completed_jobs_writes_header_only(
    tmp_path: Path, registry: dict[str, object]
) -> None:
    """With nothing completed the CSV holds just ``job_id,metric``."""
    _write_json(tmp_path / "job_registry.json", registry)
    out = export_params_metrics_csv(str(tmp_path))
    assert out == str(tmp_path / "metrics.csv")
    assert _read_csv(out) == [["job_id", "metric"]]


def test_csv_export_unions_params_and_handles_missing_metrics(tmp_path: Path) -> None:
    """Param columns are the sorted union; absent values/metrics are blank."""
    completed = {
        "1": {"job_id": " 1 ", "params": {"b": 2, "a": 1.5}, "metric_value": 0.25},
        "2": {"job_id": "2", "params": {"c": [1, 2], "a": 3}},
        "3": {"job_id": "3", "params": {"d": {"k": "v"}}, "metric_value": None},
        "4": "not-a-dict",
        "5": {"job_id": "5", "params": "oops", "metric_value": 9},
    }
    _write_json(tmp_path / "job_registry.json", {"completed_jobs": completed})
    target = tmp_path / "custom"
    target.mkdir()
    written = export_params_metrics_csv(str(tmp_path), str(target / "x.csv"))
    assert written == str(target / "x.csv")
    assert _read_csv(written) == [
        ["job_id", "a", "b", "c", "d", "metric"],
        ["1", "1.5", "2", "", "", "0.25"],
        ["2", "3", "", "[1,2]", "", ""],
        ["3", "", "", "", '{"k":"v"}', ""],
        ["5", "", "", "", "", "9"],
    ]


def test_csv_export_accepts_legacy_list_registry(tmp_path: Path) -> None:
    """A legacy list of completed jobs is exported like the dict form."""
    legacy = [{"job_id": "x", "params": {"p": 1}, "metric_value": 2}, 7]
    _write_json(tmp_path / "job_registry.json", {"completed_jobs": legacy})
    out = export_params_metrics_csv(str(tmp_path))
    assert _read_csv(out) == [["job_id", "p", "metric"], ["x", "1", "2"]]


# ---------------------------------------------------------------------------
# bo_health: loading, encoding, prior lookup, severity, rendering
# ---------------------------------------------------------------------------
def test_load_bo_diagnostics_rejects_corrupt_and_non_dict(tmp_path: Path) -> None:
    """Unreadable or non-mapping diagnostics files degrade to None."""
    path = tmp_path / "bo_diagnostics.json"
    path.write_text("{oops", encoding="utf-8")
    assert load_bo_diagnostics(str(tmp_path)) is None
    _write_json(path, [1])
    assert load_bo_diagnostics(str(tmp_path)) is None
    _write_json(path, {"ticks": []})
    assert load_bo_diagnostics(str(tmp_path)) == {"ticks": []}


def test_load_json_helper_edge_cases(tmp_path: Path) -> None:
    """_load_json returns None for missing, corrupt and non-dict payloads."""
    assert _load_json(str(tmp_path / "missing.json")) is None
    bad = tmp_path / "bad.json"
    bad.write_text("nope", encoding="utf-8")
    assert _load_json(str(bad)) is None
    assert _load_json(str(_write_json(tmp_path / "list.json", [1]))) is None
    assert _load_json(str(_write_json(tmp_path / "ok.json", {"a": 1}))) == {"a": 1}


_SPACE = {
    "x": {"type": "real", "low": 0.0, "high": 10.0},
    "n": {"type": "INT", "low": 1, "high": 5},
    "c": {"type": "cat", "choices": ["lo", "mid", "hi"]},
}


def test_normalize_params_encodes_each_type() -> None:
    """Real/int params are scaled and clamped; categoricals use index/(n-1)."""
    params = {"x": 15.0, "n": 3, "c": "mid"}
    assert _normalize_params(params, _SPACE, ["x", "n", "c"]) == [1.0, 0.5, 0.5]
    assert _normalize_params({"x": -4, "n": 1, "c": "hi"}, _SPACE, ["x", "n", "c"]) == [
        0.0,
        0.0,
        1.0,
    ]


def test_normalize_params_degenerate_ranges() -> None:
    """Equal bounds encode to 0 and a single-choice categorical to 0."""
    space = {
        "x": {"type": "real", "low": 2.0, "high": 2.0},
        "c": {"type": "cat", "choices": ["only"]},
    }
    assert _normalize_params({"x": 2.0, "c": "only"}, space, ["x", "c"]) == [0.0, 0.0]


@pytest.mark.parametrize(
    ("params", "space"),
    [
        ({"x": 1.0}, {}),  # parameter absent from the space
        ({}, {"x": {"type": "real", "low": 0, "high": 1}}),  # value missing
        ({"x": 1.0}, {"x": "not-a-dict"}),  # malformed spec
        ({"x": 1.0}, {"x": {"type": "weird"}}),  # unknown type
        ({"x": 1.0}, {"x": {"type": "real", "low": 0}}),  # no upper bound
        ({"x": "str"}, {"x": {"type": "real", "low": 0, "high": 1}}),  # bad value
        ({"x": "zzz"}, {"x": {"type": "cat", "choices": ["a", "b"]}}),  # bad choice
    ],
    ids=["no-spec", "no-value", "spec-not-dict", "bad-type", "no-high", "nan", "choice"],
)
def test_normalize_params_returns_none_when_unencodable(
    params: dict[str, object], space: dict[str, object]
) -> None:
    """Any missing or malformed piece makes the whole encoding None."""
    assert _normalize_params(params, space, ["x"]) is None


def test_effective_prior_median_precedence() -> None:
    """Median beats loc; bad values fall through to the baseline default."""
    default = 1.25
    assert (
        _effective_prior_median(
            {"model": {"lengthscale_prior": {"median": 0.3}}}, default
        )
        == 0.3
    )
    loc = {"model": {"lengthscale_prior": {"loc": 0.0}}}
    assert _effective_prior_median(loc, default) == 1.0
    both = {"model": {"lengthscale_prior": {"median": "x", "loc": math.log(2.0)}}}
    assert _effective_prior_median(both, default) == pytest.approx(2.0)
    bad = {"model": {"lengthscale_prior": {"median": "x", "loc": "y"}}}
    assert _effective_prior_median(bad, default) == default
    for optimizer in ({}, {"model": "str"}, {"model": {"lengthscale_prior": 3}}):
        assert _effective_prior_median(optimizer, default) == default
    assert _effective_prior_median({}, None) is None


def _diag(severity: str, ident: str = "A") -> DiagnosticResult:
    """Build a bare diagnostic with the given severity."""
    return DiagnosticResult(id=ident, title=f"title {ident}", severity=severity)


def _report(**kwargs: object) -> BoHealthReport:
    """Build a small report, overriding fields with ``kwargs``."""
    base: dict[str, object] = {
        "run_id": "opt-1",
        "goal": "min",
        "dim": 2,
        "param_names": ["a", "b"],
        "degraded": False,
        "headline": "all fine",
    }
    base.update(kwargs)
    return BoHealthReport(**base)  # type: ignore[arg-type]


def test_worst_severity_ranking() -> None:
    """The highest-ranked severity wins; unknown labels never outrank ok."""
    assert _report().worst_severity() == "ok"
    assert (
        _report(diagnostics=[_diag("info"), _diag("warn", "B")]).worst_severity()
        == "warn"
    )
    mixed = _report(diagnostics=[_diag("critical"), _diag("warn", "B")])
    assert mixed.worst_severity() == "critical"
    assert _report(diagnostics=[_diag("bogus")]).worst_severity() == "ok"


def test_fmt_renders_nested_values() -> None:
    """_fmt shortens floats and recurses through lists and dicts."""
    assert _fmt(0.123456789) == "0.1235"
    assert _fmt(3) == "3"
    assert _fmt([1.5, [2.0, "s"]]) == "[1.5, [2, s]]"
    assert _fmt({"k": 1e-5, "v": [0.5]}) == "{k: 1e-05, v: [0.5]}"


def test_render_report_text_degraded_stops_after_notes() -> None:
    """A degraded report prints the notes and no diagnostics section."""
    report = _report(run_id="", degraded=True, notes=["no file", "resume it"])
    text = render_report_text(report)
    assert "BO Health Report — run (unknown)" in text
    assert text.endswith("[DEGRADED] no file resume it")
    assert "Diagnostics" not in text


def test_render_report_text_full_report() -> None:
    """Diagnostics, evidence, fixes and the ranked list are all rendered."""
    rec = Recommendation(
        knob="optimizer.model.lengthscale_prior.median",
        direction="decrease",
        suggested_value=0.2,
        operation="resume",
        note="shorter lengthscales",
    )
    bare = Recommendation(knob="optimizer.x", direction="set")
    diags = [
        DiagnosticResult(
            id="A",
            title="Oversmoothing",
            severity="warn",
            evidence={"ratio": 0.5, "skip": None, "ls": [0.1, 0.25], "d": {"k": 1.0}},
            intuition="too smooth",
            recommendation=rec,
        ),
        DiagnosticResult(
            id="B",
            title="Fine",
            severity="ok",
            evidence={"only_none": None},
            recommendation=bare,
        ),
    ]
    text = render_report_text(_report(diagnostics=diags, recommendations=[rec, bare]))
    lines = text.splitlines()
    assert "goal=min  dim=2  params=['a', 'b']" in lines
    assert "HEADLINE: all fine" in lines
    assert "[WARN    ] A. Oversmoothing" in lines
    assert "    why: too smooth" in lines
    assert "    evidence: ratio=0.5, ls=[0.1, 0.25], d={k: 1}" in lines
    assert (
        "    fix: decrease optimizer.model.lengthscale_prior.median -> 0.2 (via resume)"
    ) in lines
    assert "         shorter lengthscales" in lines
    # Diagnostic B has only None evidence, so no evidence line, and no value/note.
    assert "[OK      ] B. Fine" in lines
    assert "    fix: set optimizer.x (via resume)" in lines
    assert "Prioritized recommendations" in lines
    assert (
        "  1. decrease optimizer.model.lengthscale_prior.median -> 0.2 (via resume)"
    ) in lines
    assert "     shorter lengthscales" in lines
    assert "  2. set optimizer.x (via resume)" in lines
    assert "No changes recommended." not in text


def test_render_report_text_without_recommendations() -> None:
    """A clean report ends with the no-changes message."""
    text = render_report_text(_report(diagnostics=[_diag("ok")]))
    assert text.endswith("No changes recommended.")


def test_best_so_far_trace_goal_aware_and_filtered() -> None:
    """Only finite COMPLETED metrics count, ordered by submit_time."""
    registry = {
        "active_jobs": {
            "a": {"status": "COMPLETED", "metric_value": 1.0, "submit_time": 3},
            "bad": "not-a-dict",
        },
        "completed_jobs": {
            "b": {"status": "completed", "metric_value": 3.0, "submit_time": 1},
            "c": {"status": "COMPLETED", "metric_value": 2.0},  # no submit_time -> 0
            "d": {"status": "FAILED", "metric_value": 0.1, "submit_time": 2},
            "e": {"status": "COMPLETED", "metric_value": float("nan")},
            "f": {"status": "COMPLETED", "metric_value": "x"},
        },
    }
    # Time order of the survivors: c(2.0), b(3.0), a(1.0).
    assert _best_so_far_trace(registry, "max") == ([2.0, 3.0, 3.0], [3.0, 2.0, 1.0])
    # For minimization the trace is sign-flipped; the sorted list is best first.
    assert _best_so_far_trace(registry, "min") == ([-2.0, -2.0, -1.0], [1.0, 2.0, 3.0])
    assert _best_so_far_trace(None, "max") == ([], [])
    assert _best_so_far_trace({"completed_jobs": {}}, "max") == ([], [])


def test_build_report_degraded_uses_status_and_space(tmp_path: Path) -> None:
    """Without diagnostics, identity/dim come from status.json and run_spec."""
    _write_json(
        tmp_path / "run_spec.json",
        {
            "goal": "max",
            "space": {
                "z": {"type": "real", "low": 0, "high": 1},
                "a": {"type": "real", "low": 0, "high": 1},
            },
        },
    )
    _write_json(tmp_path / "status.json", {"run_id": "opt-9", "goal": "min"})
    report = build_bo_health_report(str(tmp_path))
    assert report.degraded is True
    assert (report.run_id, report.goal, report.dim) == ("opt-9", "min", 2)
    assert report.param_names == ["a", "z"]
    assert report.headline.startswith("BO diagnostics unavailable")


def test_build_report_goal_falls_back_to_run_spec(tmp_path: Path) -> None:
    """With no status goal the run-spec goal is used, and dim defaults to 0."""
    _write_json(tmp_path / "run_spec.json", {"goal": "min"})
    report = build_bo_health_report(str(tmp_path))
    assert (report.goal, report.dim, report.param_names) == ("min", 0, [])
    assert report.run_id == ""


# ---------------------------------------------------------------------------
# toolpack: references
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("pkg.mod:func", ("pkg.mod", "func")),
        ("pkg.mod.func", ("pkg.mod", "func")),
        ("  pkg.mod : func  ", ("pkg.mod", "func")),
        ("a:b:c", ("a", "b:c")),
    ],
)
def test_split_ref_accepts_both_styles(ref: str, expected: tuple[str, str]) -> None:
    """Colon and dotted references split into stripped (module, attr)."""
    assert _split_ref(ref) == expected


@pytest.mark.parametrize(
    ("ref", "message"),
    [
        ("nodots", "expected module:attr or module.attr"),
        ("", "expected module:attr or module.attr"),
        (":func", "empty module or attribute"),
        ("pkg.mod:", "empty module or attribute"),
        (" : ", "empty module or attribute"),
        (".func", "empty module or attribute"),
    ],
)
def test_split_ref_rejects_malformed(ref: str, message: str) -> None:
    """Malformed references raise ValueError naming the bad reference."""
    with pytest.raises(ValueError, match=message) as info:
        _split_ref(ref)
    assert f"'{ref}'" in str(info.value)


def test_import_ref_resolves_and_reports_missing_attribute() -> None:
    """_import_ref returns the attribute or raises ImportError."""
    assert _import_ref("smaug.tools.toy.branin:setup_branin") is branin.setup_branin
    with pytest.raises(ImportError, match="Attribute 'nope' not found in module"):
        _import_ref("smaug.tools.toy.branin:nope")
    with pytest.raises(ModuleNotFoundError):
        _import_ref("smaug_no_such_module:thing")


# ---------------------------------------------------------------------------
# toolpack: load_toolpack
# ---------------------------------------------------------------------------
def _load(tmp_path: Path, data: object) -> object:
    """Write ``data`` as a toolpack YAML under ``tmp_path`` and load it."""
    return load_toolpack(str(write_yaml(tmp_path / "tp.yaml", data)))


def test_load_toolpack_success_and_agent_factory(tmp_path: Path) -> None:
    """A valid toolpack resolves tools and builds an agent honoring limits."""
    data = toolpack_dict(tmp_path / "ws")
    data["sim_agent"]["max_concurrent_jobs"] = "4"  # type: ignore[index]
    data["slurm_orchestrator"] = {"partition": "p"}
    pack = _load(tmp_path, data)
    assert pack.setup_tool is branin.setup_branin  # type: ignore[attr-defined]
    assert pack.cancel_tool is branin.cancel_branin_local  # type: ignore[attr-defined]
    assert pack.sim_agent.max_concurrent_jobs == 4  # type: ignore[attr-defined]
    assert pack.slurm_orchestrator == {"partition": "p"}  # type: ignore[attr-defined]
    agent = pack.create_async_simagent()  # type: ignore[attr-defined]
    assert agent.max_concurrent_jobs == 4
    assert agent.workspace == str(tmp_path / "ws")
    assert agent.poll_interval == 0


def test_load_toolpack_defaults_and_optional_tools(tmp_path: Path) -> None:
    """Omitted optional sections fall back to defaults and None tools."""
    data = toolpack_dict(tmp_path / "ws")
    del data["sim_agent"]
    tools = data["tools"]
    del tools["postprocess"]  # type: ignore[arg-type]
    del tools["cancel"]  # type: ignore[arg-type]
    pack = _load(tmp_path, data)
    assert pack.postprocess_tool is None  # type: ignore[attr-defined]
    assert pack.cancel_tool is None  # type: ignore[attr-defined]
    assert pack.slurm_orchestrator == {}  # type: ignore[attr-defined]
    defaults = pack.sim_agent  # type: ignore[attr-defined]
    assert (defaults.workspace_subdir, defaults.poll_interval) == ("sim_agent", 60)
    assert defaults.default_deck_filename == "input.in"
    assert defaults.default_output_filename == "sim.output"
    assert defaults.max_concurrent_jobs is None


def test_load_toolpack_dotted_reference_style(tmp_path: Path) -> None:
    """The ``module.attr`` form is accepted for tool references."""
    data = toolpack_dict(tmp_path / "ws")
    data["tools"]["setup"] = "smaug.tools.toy.branin.setup_branin"  # type: ignore[index]
    pack = _load(tmp_path, data)
    assert pack.setup_tool is branin.setup_branin  # type: ignore[attr-defined]


def test_load_toolpack_missing_file(tmp_path: Path) -> None:
    """A nonexistent path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_toolpack(str(tmp_path / "absent.yaml"))


def test_load_toolpack_top_level_list_and_empty(tmp_path: Path) -> None:
    """Non-mapping YAML is rejected; an empty file lacks a workspace."""
    with pytest.raises(ValueError, match="must be a mapping at the top level"):
        _load(tmp_path, ["a"])
    (tmp_path / "empty.yaml").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="'workspace' must be provided"):
        load_toolpack(str(tmp_path / "empty.yaml"))


def _mutated(tmp_path: Path, mutate: str, value: object) -> dict[str, object]:
    """Return a valid toolpack dict with one top-level key replaced."""
    data = toolpack_dict(tmp_path / "ws")
    data[mutate] = value
    return data


def test_load_toolpack_unsupported_version(tmp_path: Path) -> None:
    """Only version 1 is supported."""
    with pytest.raises(ValueError, match="Unsupported toolpack version: 2"):
        _load(tmp_path, _mutated(tmp_path, "version", 2))


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("workspace", "", "'workspace' must be provided"),
        ("sim_agent", ["x"], "'sim_agent' must be a mapping"),
        ("tools", ["x"], "'tools' section is required"),
        ("tools", {"setup": "a:b", "submit": "a:b"}, "must contain 'setup', 'submit'"),
        ("slurm_orchestrator", "str", "'slurm_orchestrator' must be a mapping"),
    ],
)
def test_load_toolpack_structural_errors(
    tmp_path: Path, key: str, value: object, message: str
) -> None:
    """Structural problems raise ValueError with a specific message."""
    with pytest.raises(ValueError, match=message):
        _load(tmp_path, _mutated(tmp_path, key, value))


@pytest.mark.parametrize("role", ["setup", "postprocess", "cancel"])
def test_load_toolpack_rejects_list_refs(tmp_path: Path, role: str) -> None:
    """Single-tool roles refuse list references."""
    data = toolpack_dict(tmp_path / "ws")
    data["tools"][role] = ["smaug.tools.toy.branin:setup_branin"]  # type: ignore[index]
    with pytest.raises(ValueError, match=f"'tools.{role}' must be a single tool"):
        _load(tmp_path, data)


def test_load_toolpack_bad_reference_and_missing_attribute(tmp_path: Path) -> None:
    """Malformed refs raise ValueError; missing attributes raise ImportError."""
    data = toolpack_dict(tmp_path / "ws")
    data["tools"]["submit"] = "nodots"  # type: ignore[index]
    with pytest.raises(ValueError, match="Invalid reference 'nodots'"):
        _load(tmp_path, data)
    data["tools"]["submit"] = "smaug.tools.toy.branin:missing"  # type: ignore[index]
    with pytest.raises(ImportError, match="Attribute 'missing' not found"):
        _load(tmp_path, data)


def test_load_toolpack_validates_tool_shapes(tmp_path: Path) -> None:
    """Plain callables and wrongly-shaped tools fail validation."""
    data = toolpack_dict(tmp_path / "ws")
    data["tools"]["setup"] = "smaug.tools.toy.branin:branin"  # type: ignore[index]
    with pytest.raises(TypeError, match="setup must be a decorated LangChain tool"):
        _load(tmp_path, data)
    data = toolpack_dict(tmp_path / "ws")
    tools = data["tools"]
    tools["submit"] = "smaug.tools.toy.branin:branin_metric"  # type: ignore[index]
    with pytest.raises(ValueError, match="submit is missing required arguments"):
        _load(tmp_path, data)


# ---------------------------------------------------------------------------
# agents.utils
# ---------------------------------------------------------------------------
def test_ensure_decorated() -> None:
    """None is allowed, tools pass, and plain callables raise TypeError."""
    assert _ensure_decorated("x", None) is None
    assert _ensure_decorated("x", branin.setup_branin) is None
    with pytest.raises(TypeError, match="x must be a decorated LangChain tool"):
        _ensure_decorated("x", branin.branin)


class _Schema:
    """Stand-in args_schema whose JSON schema is a fixed dict."""

    def __init__(self, payload: dict[str, object]) -> None:
        """Store the schema payload."""
        self._payload = payload

    def model_json_schema(self) -> dict[str, object]:
        """Return the stored JSON schema."""
        return self._payload


class _ExplodingSchema:
    """Stand-in args_schema whose schema generation fails."""

    def model_json_schema(self) -> dict[str, object]:
        """Always raise."""
        raise RuntimeError("no schema")


def test_ensure_required_args_error_paths() -> None:
    """Missing/None schemas, extraction failures and absent args all raise."""
    assert _ensure_tool_has_required_args("t", None, ["a"]) is None
    with pytest.raises(ValueError, match="t must have an args_schema with a, b"):
        _ensure_tool_has_required_args("t", SimpleNamespace(), ["a", "b"])
    with pytest.raises(ValueError, match="t must have an args_schema"):
        _ensure_tool_has_required_args("t", SimpleNamespace(args_schema=None), ["a"])
    with pytest.raises(ValueError, match="Failed to extract schema from t: "):
        _ensure_tool_has_required_args(
            "t", SimpleNamespace(args_schema=_ExplodingSchema()), ["a"]
        )
    schema = _Schema({"properties": {"a": {"type": "string"}}})
    tool_obj = SimpleNamespace(args_schema=schema)
    assert _ensure_tool_has_required_args("t", tool_obj, ["a"]) is None
    with pytest.raises(ValueError, match="t is missing required arguments: b, c"):
        _ensure_tool_has_required_args("t", tool_obj, ["a", "b", "c"])


def test_field_list_rejects_non_pydantic_schemas() -> None:
    """Objects without model_json_schema raise TypeError naming the object."""
    with pytest.raises(TypeError, match="Received 'dict' without model_json_schema"):
        _field_list_from_args_schema({"a": 1})
    with pytest.raises(TypeError, match="Received 'int' without model_json_schema"):
        _field_list_from_args_schema(5)
    with pytest.raises(TypeError, match="Failed to obtain model_json_schema") as info:
        _field_list_from_args_schema(_ExplodingSchema())
    assert isinstance(info.value.__cause__, RuntimeError)


def test_field_list_type_strings_from_json_schema() -> None:
    """Every JSON-schema construct renders to a concise type string."""
    schema = _Schema(
        {
            "properties": {
                "arr": {"type": "array", "items": {"type": "integer"}},
                "arr_plain": {"type": "array"},
                "nested": {"type": "array", "items": {"type": "array", "items": {}}},
                "union": {"anyOf": [{"type": "string"}, {"type": "null"}, "junk"]},
                "one": {"oneOf": [{"type": "integer"}, {"type": "number"}]},
                "both": {"allOf": [{"$ref": "#/$defs/A"}, {"$ref": "#/$defs/B"}]},
                "empty_union": {"anyOf": [], "title": "Empty Union"},
                "ref": {"$ref": "#/$defs/Inner"},
                "titled": {"title": "Just A Title"},
                "mystery": {},
                "not_a_dict": "oops",
                "req": {"type": "string"},
                "req_default": {"type": "string", "default": "x"},
                "opt_none": {"type": "string", "default": None},
            },
            "required": ["req", "req_default", "opt_none"],
        }
    )
    fields = {f[0]: f[1:] for f in _field_list_from_args_schema(schema)}
    assert fields["arr"] == ("array[integer]", False, None)
    assert fields["arr_plain"][0] == "array"
    assert fields["nested"][0] == "array[array[unknown]]"
    assert fields["union"][0] == "string | null"
    assert fields["one"][0] == "integer | number"
    assert fields["both"][0] == "A & B"
    assert fields["empty_union"][0] == "Empty Union"
    assert fields["ref"][0] == "Inner"
    assert fields["titled"][0] == "Just A Title"
    assert fields["mystery"][0] == "unknown"
    assert fields["not_a_dict"] == ("unknown", False, None)
    # A default key (even None) makes a field optional despite being "required".
    assert fields["req"] == ("string", True, None)
    assert fields["req_default"] == ("string", False, "x")
    assert fields["opt_none"] == ("string", False, None)


def test_field_list_from_real_pydantic_model() -> None:
    """A real Pydantic v2 model yields the expected metadata."""

    class Inner(BaseModel):
        """Nested model."""

        v: int

    class Args(BaseModel):
        """Arguments with a nested model, optional list and default."""

        inner: Inner
        items: list[int] | None = None
        count: int = 3

    fields = {f[0]: f[1:] for f in _field_list_from_args_schema(Args)}
    assert fields["inner"] == ("Inner", True, None)
    assert fields["items"] == ("array[integer] | null", False, None)
    assert fields["count"] == ("integer", False, 3)
    assert _field_list_from_args_schema(_Schema({})) == []
