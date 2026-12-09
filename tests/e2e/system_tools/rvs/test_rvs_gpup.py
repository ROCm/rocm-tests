# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""RVS GPUP -- GPU properties query cross-verified against the KFD topology in sysfs.

Unlike PEQT, GPUP runs unprivileged and emits *no* ``true``/``false`` verdict of
its own -- it only prints the property values it read:

    [RESULT] [356229.476743] [RVS-GPUP-TC1] gpup 9354 simd_count 416
    [RESULT] [356229.476744] [RVS-GPUP-TC1] gpup 9354 0 type 2

The first form is a node property, the second an io_link property where the
leading ``0`` is the link index. The verdict therefore has to be produced by
cross-checking every reported ``<key> <value>`` against the kernel's own
KFD topology under ``/sys/.../kfd/topology/nodes/<node>/``, which is what makes
this a test rather than a dump.

Two details of the comparison are load-bearing:

* The node for a GPU is taken from ``rvs -g``, which reports
  ``GPU[ <node> - <gpu_id> ]``. Listing order cannot be assumed to match
  sequential node indices: on an 8x MI210 host ``rvs -g`` is ordered by PCI
  address and maps to nodes 4,5,3,2,8,9,7,6, so deriving a node from its
  position in the listing pairs properties with the wrong GPU.
* Properties are compared per node and per io_link. Accumulating every node's
  properties into one list shared by all GPUs would weaken the check to
  "appears on *some* GPU" and would mask a mapping error of the kind above.

Verified on 8x MI210: 1720 property lines, all matching their own node/link.

``test_rvs_gpup_json`` runs the same config with ``-j``: once with no path, where
RVS picks the file and names it in ``Json log file created at <path>``, and once
with a path in a directory the test created, which RVS must report back. The
``pass`` field of a JSON record covers only GPUP's io_links read, so each record
must have ``pass`` true and is also checked against the topology. Every action must hold a record for
each GPU ``rvs -g`` lists. A record's node comes from each node's ``gpu_id``
file, because GPUP writes a record for every GPU in the topology, including GPUs
``rvs -g`` does not list under the job's GPU visibility. Its io_link ids must be
that node's ``io_links`` entries, an action that asks for ``all`` must hold every
property and io_link property name sysfs has, and every value must match.
"""

from __future__ import annotations

import collections
import json
import logging
import pathlib
import re
import shlex

import pytest
import yaml

from framework.reporting.allure_reporter import report_metric, step
from tests.e2e.system_tools.rvs._rvs_log import (
    assert_log_sane,
    declared_actions,
    gpu_node_map,
    run_rvs,
)

logger = logging.getLogger(__name__)

_CONF_NAME = "gpup_single.conf"
_LABEL = "GPUP"
_RVS_TIMEOUT = 600.0

_KFD_NODES = "/sys/devices/virtual/kfd/kfd/topology/nodes"

# ``[RESULT] [ ts ] [<action>] gpup <gpu_id> <rest>``. Action names are of the
# form ``RVS-GPUP-TC1``, so hyphens must be allowed -- hence [^\]]+ rather than
# the \w+_\d+ used for PEQT's pcie_act_N.
_RESULT_RE = re.compile(r"\[\s*RESULT\s*\]\s*\[\s*[\d.]+\s*\]\s*\[([^\]]+)\]\s+gpup\s+(\d+)\s+(.*)")

# One round trip to collect the whole KFD topology; reading each file separately
# would be hundreds of executor calls against a remote node.
_SYSFS_DUMP_CMD = (
    f"for n in {_KFD_NODES}/*; do "
    'if [ -f "$n/properties" ]; then '
    'echo "##NODE ${n##*/}"; cat "$n/properties"; '
    'for l in "$n"/io_links/*; do '
    'if [ -f "$l/properties" ]; then echo "##LINK ${n##*/} ${l##*/}"; cat "$l/properties"; fi; '
    "done; fi; done"
)
# ``<node> <gpu_id>`` per KFD node; CPU nodes have gpu_id 0.
_GPU_ID_CMD = f'for n in {_KFD_NODES}/*; do echo "${{n##*/}} $(cat "$n/gpu_id" 2>/dev/null)"; done'

_JSON_ARCHS = frozenset({"gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201"})
_JSON_LOG_RE = re.compile(r"Json log file created at (\S+)")
# Fields RVS's docs/schemas/gpup.schema requires on every record.
_JSON_RECORD_FIELDS = ("gpu_id", "properties", "io_links-properties", "pass")


def _parse_sysfs_dump(text: str) -> dict[tuple, set[str]]:
    """Index the topology dump as ``{("node", n): {...}, ("link", n, l): {...}}``.

    Values are the raw ``"<key> <value>"`` lines, which is the exact form RVS
    echoes back, so verification is a set membership test with no reformatting.
    """
    index: dict[tuple, set[str]] = {}
    key: tuple | None = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("##NODE "):
            key = ("node", int(line.split()[1]))
            index.setdefault(key, set())
        elif line.startswith("##LINK "):
            _, node, link = line.split()
            key = ("link", int(node), int(link))
            index.setdefault(key, set())
        elif key is not None:
            index[key].add(line)
    return index


def _parse_gpup_log(text: str) -> list[tuple]:
    """Return ``(action, gpu_id, sysfs_key_suffix, "<key> <value>")`` per property line."""
    entries: list[tuple] = []
    for line in text.splitlines():
        match = _RESULT_RE.search(line)
        if not match:
            continue
        action, gpu_id, rest = match.group(1), match.group(2), match.group(3).strip()
        tokens = rest.split()
        # io_link rows carry the link index ahead of the key; node properties
        # never begin with a digit, so this is unambiguous.
        if len(tokens) >= 3 and tokens[0].isdigit():
            entries.append((action, gpu_id, ("link", int(tokens[0])), " ".join(tokens[1:])))
        else:
            entries.append((action, gpu_id, ("node",), rest))
    return entries


def _verify_entries(entries: list[tuple], gpu_nodes: dict[str, int], sysfs: dict[tuple, set[str]]) -> tuple:
    """Return ``(mismatches, per_action_counts)`` for every reported property.

    A property is correct only when it appears in the sysfs file belonging to
    *that* GPU's node (and that io_link), not merely somewhere in the topology.
    """
    mismatches: list[str] = []
    per_action: collections.Counter = collections.Counter()
    for action, gpu_id, suffix, key_value in entries:
        per_action[action] += 1
        node = gpu_nodes.get(gpu_id)
        if node is None:
            mismatches.append(f"[{action}] gpu {gpu_id}: not listed by 'rvs -g', cannot verify")
            continue
        sysfs_key = ("node", node) if suffix == ("node",) else ("link", node, suffix[1])
        if key_value not in sysfs.get(sysfs_key, set()):
            mismatches.append(f"[{action}] gpu {gpu_id} node {node} {sysfs_key[0]}: {key_value!r} not in sysfs")
    return mismatches, per_action


def _read_sysfs_index(executor) -> dict[tuple, set[str]]:
    """Collect and index the KFD topology in a single executor round trip."""
    dump = executor.run(_SYSFS_DUMP_CMD, timeout=_RVS_TIMEOUT)
    sysfs = _parse_sysfs_dump(dump.stdout or "")
    assert sysfs, f"No KFD topology found under {_KFD_NODES}; is amdgpu/kfd loaded?"
    return sysfs


def _report_gpup_metrics(entries: list[tuple], per_action: collections.Counter) -> None:
    """Publish property/GPU coverage so a shrinking check surfaces in reports."""
    covered = len({gpu_id for _, gpu_id, _, _ in entries})
    report_metric("RVS_GPUP_PROPERTIES_CHECKED", float(len(entries)))
    report_metric("RVS_GPUP_GPUS_COVERED", float(covered))
    logger.info("GPUP verified %d properties across %d GPUs; actions: %s", len(entries), covered, dict(per_action))


def _assert_actions_covered(executor, conf_path: str, conf: str, seen: collections.Counter) -> None:
    """Every action the config declares must have produced properties.

    Without this an action that silently ran nothing would pass by reporting no
    contradicting values.
    """
    missing = sorted(declared_actions(executor, conf_path) - set(seen))
    assert not missing, f"GPUP action(s) declared in {conf} produced no properties: {', '.join(missing)}"


@pytest.mark.gpu_count("ALL")
@pytest.mark.runtime.fast
def test_rvs_gpup(target_executor, rvs_binary, rvs_find_conf, gpu_conf_dir, rvs_env):
    """Every property GPUP reports must match the KFD topology for that GPU's own node."""
    conf = rvs_find_conf(_CONF_NAME, gpu_conf_dir=gpu_conf_dir)
    binary = shlex.quote(str(pathlib.Path(rvs_binary).resolve()))
    conf_path = shlex.quote(str(pathlib.Path(conf).resolve()))

    with step("Map GPU ids to KFD topology nodes"):
        gpu_nodes = gpu_node_map(target_executor, rvs_env, binary, timeout=_RVS_TIMEOUT)
        logger.info("GPU id -> KFD node: %s", gpu_nodes)

    with step("Read the KFD topology from sysfs"):
        sysfs = _read_sysfs_index(target_executor)

    with step(f"Run RVS GPUP ({_CONF_NAME})"):
        output, exit_code = run_rvs(target_executor, rvs_env, binary, conf_path, _RVS_TIMEOUT, _LABEL)

    with step("Cross-verify reported properties against sysfs"):
        assert_log_sane(output, exit_code, _LABEL)
        entries = _parse_gpup_log(output)
        # Without this an empty or unparseable log would assert vacuously.
        assert entries, (
            f"No GPUP property lines found; expected '[<action>] gpup <gpu_id> <key> <value>' "
            f"from {conf} (exit={exit_code}):\n{output[-2000:]}"
        )

        mismatches, per_action = _verify_entries(entries, gpu_nodes, sysfs)
        _report_gpup_metrics(entries, per_action)

    _assert_actions_covered(target_executor, conf_path, conf, per_action)

    assert not mismatches, "{} of {} GPUP properties disagree with the KFD topology:\n{}".format(
        len(mismatches), len(entries), "\n".join(mismatches[:20])
    )


def _kfd_gpu_nodes(executor) -> dict[str, int]:
    """Map ``gpu_id -> KFD node index`` from each node's ``gpu_id`` file."""
    output = executor.run(_GPU_ID_CMD, timeout=_RVS_TIMEOUT).stdout or ""
    nodes: dict[str, int] = {}
    for line in output.splitlines():
        node, _, gpu_id = line.strip().partition(" ")
        if node.isdigit() and gpu_id not in ("", "0"):
            nodes[gpu_id] = int(node)
    assert nodes, f"No KFD node under {_KFD_NODES} has a non-zero gpu_id:\n{output[:500]}"
    return nodes


def _read_file(executor, path: str) -> str:
    """Return the contents of ``path`` on the node under test.

    ``path`` arrives already shell-quoted, the same contract as ``run_rvs``.
    """
    result = executor.run(f"cat {path}", timeout=60.0)
    assert result.ok, f"Cannot read {path} (exit={result.exit_code}):\n{(result.stderr or '')[:500]}"
    return result.stdout or ""


def _asks_all(conf_text: str) -> dict[str, tuple[bool, bool]]:
    """Map each action to whether it asks for ``all`` properties and ``all`` io_link properties."""
    actions = (yaml.safe_load(conf_text) or {}).get("actions") or []
    return {
        str(action["name"]): (
            "all" in (action.get("properties") or {}),
            "all" in (action.get("io_links-properties") or {}),
        )
        for action in actions
    }


def _json_records(text: str, actions: set[str], path: str) -> list[tuple[str, dict]]:
    """Return every ``(action, record)`` after checking the document layout and each record's fields."""
    assert text.strip(), f"RVS JSON {path} is empty"
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"RVS JSON {path} is not a complete JSON document: {exc}") from exc
    assert isinstance(doc, dict), f"RVS JSON {path} is not a JSON object: {text[:300]}"
    assert isinstance(doc.get("version"), str), f"RVS JSON {path} has no 'version' header: {text[:300]}"
    section = doc.get("gpup")
    assert isinstance(section, dict), f"RVS JSON {path} has no 'gpup' section; top-level keys: {sorted(doc)}"
    missing = sorted(actions - set(section))
    assert not missing, f"RVS JSON {path} has no records for action(s) {', '.join(missing)}; it has {sorted(section)}"

    records: list[tuple[str, dict]] = []
    for action in sorted(actions):
        entries = section[action]
        assert isinstance(entries, list), f"RVS JSON {path}: action {action} is not a record list: {entries!r}"
        assert entries, f"RVS JSON {path}: action {action} has no records"
        for index, record in enumerate(entries):
            where = f"RVS JSON {path}: {action}[{index}]"
            assert isinstance(record, dict), f"{where} is not an object: {record!r}"
            absent = [field for field in _JSON_RECORD_FIELDS if field not in record]
            assert not absent, f"{where} lacks {', '.join(absent)}: {str(record)[:300]}"
            assert str(record["pass"]).lower() == "true", f"{where} has pass={record['pass']!r}"
            assert isinstance(record["properties"], dict), f"{where} has properties={record['properties']!r}"
            assert record["properties"], f"{where} has no properties"
            links = record["io_links-properties"]
            assert isinstance(links, dict), f"{where} has io_links-properties={links!r}"
            records.append((action, record))
    return records


def _as_dict(lines: set[str]) -> dict[str, str]:
    """Split raw ``"<key> <value>"`` topology lines into ``{key: value}``."""
    return {key: value for key, _, value in (line.partition(" ") for line in lines)}


def _compare(where: str, written: dict, kernel: dict[str, str], every: bool) -> list[str]:
    """Return each value in ``written`` that sysfs disagrees with and, when ``every``, each sysfs name it lacks."""
    problems = [
        f"{where}: {name}={value!r}, sysfs has {kernel.get(name)!r}"
        for name, value in written.items()
        if kernel.get(name) != str(value)
    ]
    if every and (missing := sorted(set(kernel) - set(written))):
        problems.append(f"{where}: lacks {', '.join(missing)}, which sysfs has")
    return problems


def _missing_gpus(records: list[tuple[str, dict]], actions: set[str], visible: set[str]) -> list[str]:
    """Return each action that has no record for a GPU ``rvs -g`` lists."""
    problems = []
    for action in sorted(actions):
        written = {str(record["gpu_id"]) for name, record in records if name == action}
        if missing := sorted(visible - written):
            problems.append(f"[{action}] has no record for GPU(s) {', '.join(missing)}, which rvs -g lists")
    return problems


def _json_mismatches(
    records: list[tuple[str, dict]],
    asks_all: dict[str, tuple[bool, bool]],
    gpu_nodes: dict[str, int],
    sysfs: dict[tuple, set[str]],
) -> list[str]:
    """Return every way a record differs from its GPU's KFD node and that node's io_links."""
    problems: list[str] = []
    for action, record in records:
        gpu_id = str(record["gpu_id"])
        node = gpu_nodes.get(gpu_id)
        if node is None:
            problems.append(f"[{action}] gpu {gpu_id}: no KFD node has this gpu_id (gpu_ids {sorted(gpu_nodes)})")
            continue
        all_props, all_link_props = asks_all[action]
        where = f"[{action}] gpu {gpu_id} node {node}"
        problems += _compare(where, record["properties"], _as_dict(sysfs.get(("node", node), set())), all_props)

        node_links = {str(key[2]): lines for key, lines in sysfs.items() if key[:2] == ("link", node)}
        links = record["io_links-properties"]
        if set(links) != set(node_links):
            problems.append(f"{where}: io_links {sorted(links)}, sysfs has {sorted(node_links)}")
        for link, props in links.items():
            if not isinstance(props, dict):
                problems.append(f"{where} link {link}: {props!r} is not an object")
                continue
            problems += _compare(f"{where} link {link}", props, _as_dict(node_links.get(link, set())), all_link_props)
    return problems


@pytest.fixture(scope="module")
def gpup_json_conf(gpu_arch: str | None, request: pytest.FixtureRequest) -> str:
    """Return the ``gpup_single.conf`` path for the JSON cases; a GPU outside ``_JSON_ARCHS`` skips.

    The arch check comes before ``rvs_find_conf``, which fails on a GPU the RVS
    config mapping has no row for.
    """
    # --gpu-arch may carry target features, e.g. gfx90a:xnack-.
    arch = (gpu_arch or "").split(":", 1)[0]
    if arch and arch not in _JSON_ARCHS:
        pytest.skip(f"RVS gpup JSON cases run on {', '.join(sorted(_JSON_ARCHS))}, not {arch}")
    return request.getfixturevalue("rvs_find_conf")(_CONF_NAME)


@pytest.mark.gpu_count("ALL")
@pytest.mark.runtime.fast
@pytest.mark.parametrize(
    "user_defined",
    [
        pytest.param(False, id="gpup_single_json_default"),
        pytest.param(True, id="gpup_single_json_user_defined"),
    ],
)
def test_rvs_gpup_json(target_executor, rvs_binary, rvs_env, gpup_json_conf, user_defined):
    """Every record ``rvs -j`` writes must match the KFD topology of that GPU's own node."""
    binary = shlex.quote(str(pathlib.Path(rvs_binary).resolve()))
    conf_path = shlex.quote(str(pathlib.Path(gpup_json_conf).resolve()))
    label = f"{_LABEL} JSON"
    tmp_dir = requested = json_path = ""
    try:
        if user_defined:
            made = target_executor.run("mktemp -d /tmp/rvs_gpup_json.XXXXXX", timeout=60.0)
            assert made.ok, f"Cannot create a directory for the JSON log (exit={made.exit_code}):\n{made.stderr}"
            tmp_dir = (made.stdout or "").strip()
            assert tmp_dir, f"mktemp printed no directory:\n{made.stderr}"
            requested = f"{tmp_dir}/gpup_single.json"

        with step(f"Run RVS GPUP ({_CONF_NAME}) with -j"):
            json_arg = f"-j {shlex.quote(requested)}" if requested else "-j"
            output, exit_code = run_rvs(
                target_executor, rvs_env, binary, conf_path, _RVS_TIMEOUT, label, extra_args=json_arg
            )
            reported = _JSON_LOG_RE.findall(output)
            json_path = reported[-1] if reported else ""

        with step("Locate the JSON log"):
            assert_log_sane(output, exit_code, label)
            assert exit_code == 0, f"RVS {label} exited {exit_code}:\n{output[-2000:]}"
            assert json_path, f"RVS {label} did not report its JSON log file:\n{output[-2000:]}"
            if requested:
                assert json_path == requested, f"RVS {label} wrote {json_path}, not {requested}:\n{output[-2000:]}"

        with step("Cross-verify the JSON records against sysfs"):
            asks_all = _asks_all(_read_file(target_executor, conf_path))
            assert asks_all, f"{conf_path} declares no GPUP actions"
            records = _json_records(_read_file(target_executor, shlex.quote(json_path)), set(asks_all), json_path)
            logger.info("GPUP JSON %s: %d records across %d actions", json_path, len(records), len(asks_all))
            visible = gpu_node_map(target_executor, rvs_env, binary, timeout=_RVS_TIMEOUT)
            problems = _missing_gpus(records, set(asks_all), set(visible))
            problems += _json_mismatches(
                records, asks_all, _kfd_gpu_nodes(target_executor), _read_sysfs_index(target_executor)
            )

        assert not problems, "RVS JSON {} disagrees with the KFD topology in {} place(s):\n{}".format(
            json_path, len(problems), "\n".join(problems[:20])
        )
    finally:
        if tmp_dir:
            target_executor.run(f"rm -rf {shlex.quote(tmp_dir)}", timeout=60.0)
        if json_path and json_path != requested:
            target_executor.run(f"rm -f {shlex.quote(json_path)}", timeout=60.0)
