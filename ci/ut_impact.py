#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
#
# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/license/mit
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Select CTest binaries using compiler dependencies and object symbol references.

No source-to-test naming convention or per-feature rule table is required.
CMake File API supplies target membership, GCC/Clang depfiles supply headers,
and GNU nm supplies references between translation units (including vtables and
global data). This deliberately over-approximates function reachability.
Dynamic operators, unknown files, incomplete analysis and deleted/renamed code
without a matching baseline graph run the full suite. Only tooling/docs changes
known not to alter the runtime may bypass building and executing NPU tests.

Usage: python3 ci/ut_impact.py --root . --build build --diff code.diff
       --phase preflight|select --plan build/ut-plan.json [--base SHA]
       [--base-graph baseline-graph.json] [--force-all]
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import html
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys


SCHEMA = 2
SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".C", ".s", ".S"}
RUNTIME_BUILD = re.compile(
    r"(?im)(?:CMAKE_(?:C|CXX|EXE|SHARED|MODULE).*FLAGS|"
    r"target_(?:compile|link)_(?:options|definitions|libraries)|"
    r"add_(?:compile_options|definitions|link_options)|"
    r"FAISS_ENABLE_|BUILD_SHARED_LIBS|\b(?:CANN|ASCEND)(?:_[A-Z0-9]+)*\b|COMPUTE_UNIT|"
    r"LD_LIBRARY_PATH|LD_PRELOAD|IMAGE_FLAG|runs-on|runs_on_arch|"
    r"^\s*image\s*:|apt-get.*install|pip\d*.*install|"
    r"(?:^|\s)-(?:(?-i:[DUI])|f(?:no-)?[A-Za-z]|m(?:arch|cpu)))"
)
INTENT_SIGNALS = {
    # Ordinary destructors are already covered by object-symbol dependencies.
    "resource_lifecycle": re.compile(r"aclrt(?:Destroy|Reset)|aclFinalize"),
    "device_switch": re.compile(r"aclrtSetDevice|aclrtSetCurrentContext"),
}


class AnalysisError(RuntimeError):
    """The selector cannot establish a complete dependency relation."""


def run(command, cwd=None):
    """Never use a shell: diff contents and filenames are untrusted input."""
    result = subprocess.run(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=180,
    )
    if result.returncode:
        raise AnalysisError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def repo_path(path):
    value = PurePosixPath(path)
    if value.is_absolute() or ".." in value.parts or not value.parts or re.match(r"^[A-Za-z]:", path) or "\\" in path:
        raise AnalysisError(f"invalid repository path: {path!r}")
    return value.as_posix()


@dataclass
class ChangeSet:
    paths: list
    structural: bool
    patch: str
    file_patches: dict = field(default_factory=dict)


def read_changes(root, diff_file, base):
    """Let Git validate and decode patch paths, including quoted UTF-8 paths."""
    if diff_file:
        patch = Path(diff_file).read_bytes()
    elif base:
        patch = run(
            [
                "git",
                "diff",
                "--binary",
                "--no-ext-diff",
                "--no-textconv",
                base,
                "HEAD",
                "--",
            ],
            root,
        )
    else:
        raise AnalysisError("no code.diff or explicit UT_DIFF_BASE was provided")
    if not patch.strip():
        return ChangeSet([], False, "")
    if not patch.startswith(b"diff --git "):
        raise AnalysisError("expected a Git unified diff")
    # --numstat is read-only; unlike --apply it never changes the working tree.
    git_path = shutil.which("git")
    if git_path is None:
        raise AnalysisError("git executable was not found")
    result = subprocess.run(
        [str(Path(git_path).resolve()), "apply", "--numstat", "-z", "-"],
        input=patch,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=30,
    )
    if result.returncode:
        raise AnalysisError("invalid diff: " + result.stderr.decode(errors="replace"))
    paths = []
    for record in result.stdout.split(b"\0"):
        if record:
            fields = record.split(b"\t", 2)
            if len(fields) != 3 or not fields[2]:
                raise AnalysisError("unsupported diff path record")
            paths.append(repo_path(os.fsdecode(fields[2])))
    if not paths:
        raise AnalysisError("nonempty diff has no file changes")
    sections = [section for section in re.split(rb"(?m)(?=^diff --git )", patch) if section]
    if len(sections) != len(paths):
        raise AnalysisError("diff sections do not match Git's file inventory")
    file_patches = defaultdict(str)
    for path, section in zip(paths, sections):
        file_patches[path] += section.decode("utf-8", errors="replace")
    text = patch.decode("utf-8", errors="replace")
    structural = bool(re.search(r"^(?:deleted file mode|rename from|copy from) ", text, re.M))
    # A change to a symlink/submodule can affect paths not present in this patch.
    structural |= bool(re.search(r"^(?:old mode|new mode|new file mode) (?:120000|160000)$", text, re.M))
    structural |= bool(re.search(r"^index .* 160000$", text, re.M))
    return ChangeSet(sorted(set(paths)), structural, text, dict(file_patches))


def changed_code(patch):
    return [
        line[1:].strip()
        for line in patch.splitlines()
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")) and not line[1:].lstrip().startswith("#")
    ]


def tooling_only(changes):
    """Skip ordinary tooling; runtime build settings and operator scripts are code."""
    for path in changes.paths:
        name = PurePosixPath(path).name
        suffix = PurePosixPath(path).suffix.lower()
        code = changed_code(changes.file_patches.get(path, changes.patch))
        if path.startswith("faiss/npu/ops/"):
            if suffix not in {".md", ".rst"}:
                return False
        elif path.startswith(("docs/", "faiss/npu/docs/")) or (
            suffix in {".md", ".rst"} and not set(PurePosixPath(path).parts) & {"test", "tests", "data", "fixtures"}
        ):
            continue
        elif name.startswith(("LICENSE", "NOTICE")) or name in {".gitignore", ".clang-format"}:
            continue
        elif path.startswith(("ci/", ".gitcode/", ".github/")):
            if suffix not in {".sh", ".py", ".yml", ".yaml"}:
                return False
            # Exporting analysis metadata does not change generated code.
            runtime_code = re.sub(
                r"(?<!\S)-DCMAKE_EXPORT_COMPILE_COMMANDS=(?:ON|OFF|TRUE|FALSE|0|1)(?=\s|$)",
                "",
                "\n".join(code),
                flags=re.I,
            )
            if suffix != ".py" and RUNTIME_BUILD.search(runtime_code):
                return False
        elif name == "CMakeLists.txt" or suffix == ".cmake":
            # Only comments/formatting and messages/install rules are provably
            # non-runtime without comparing two configured build graphs.
            if any(line and not line.startswith(("message(", "install(")) for line in code):
                return False
        else:
            return False
    return True


def relative_file(path, root):
    try:
        return Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        return None


def absolute_file(path, directory):
    value = Path(path)
    return (value if value.is_absolute() else directory / value).resolve()


def external_source(path, root, build):
    """Treat vendored and external sources as library boundaries."""
    relative = relative_file(path, root)
    if relative is None:
        relative = relative_file(path, build)
    return relative is None or bool(set(PurePosixPath(relative).parts) & {"thirdparty", "third_party", "_deps"})


def read_depfile(path, root, directory):
    data = path.read_text(encoding="utf-8").replace("\\\n", " ")
    # Only the first Make rule contains prerequisites (-MP adds empty rules).
    rule = data.splitlines()[0]
    if ":" not in rule:
        raise AnalysisError(f"invalid compiler depfile: {path}")
    deps = shlex.split(rule.split(":", 1)[1], comments=False)
    if not deps:
        raise AnalysisError(f"empty compiler depfile: {path}")
    return {rel for dep in deps if (rel := relative_file(absolute_file(dep, directory), root)) is not None}


def parse_symbols(output):
    definitions, references = set(), set()
    initializer = False
    for line in output.splitlines():
        fields = line.split()
        if len(fields) < 2:
            raise AnalysisError("unrecognized nm POSIX output")
        symbol, kind = fields[:2]
        if len(kind) != 1:
            raise AnalysisError("unrecognized nm symbol type")
        if symbol.startswith(("_GLOBAL__sub_I_", "__static_initialization_and_destruction_")):
            initializer = True
        if kind == "U" or (kind in {"w", "v"} and len(fields) == 2):
            references.add(symbol)
        elif kind.isupper() or kind in {"u", "i"}:
            definitions.add(symbol)
    return definitions, references, initializer


def read_symbols(path, nm):
    output = run([nm, "--format=posix", "--no-demangle", str(path)]).decode("utf-8")
    return parse_symbols(output)


@dataclass
class ObjectInfo:
    target: str
    files: set
    definitions: set
    references: set
    initializer: bool = False


def load_targets(build):
    reply = build / ".cmake/api/v1/reply"
    indexes = sorted(reply.glob("index-*.json"), key=lambda path: path.stat().st_mtime)
    if not indexes:
        raise AnalysisError("CMake File API reply is missing")
    index = json.loads(indexes[-1].read_text(encoding="utf-8"))
    entry = index["reply"]["codemodel-v2"]
    model = json.loads((reply / entry["jsonFile"]).read_text(encoding="utf-8"))
    configs = model["configurations"]
    if len(configs) != 1:
        raise AnalysisError("expected one build configuration")
    targets = {}
    for target in configs[0]["targets"]:
        targets[target["id"]] = json.loads((reply / target["jsonFile"]).read_text(encoding="utf-8"))
    return targets


def load_objects(root, build, targets, nm, target_ids=None):
    entries = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
    by_name = {target["name"]: key for key, target in targets.items()}
    target_ids = set(targets) if target_ids is None else target_ids
    objects = {}
    for entry in entries:
        directory = Path(entry["directory"])
        source_file = absolute_file(entry["file"], directory)
        if external_source(source_file, root, build):
            continue
        arguments = entry.get("arguments") or shlex.split(entry["command"])
        # The actual -o argument is relative to the compilation directory.
        # CMake's optional output metadata can instead be build-root-relative.
        command_output = next((arguments[i + 1] for i, arg in enumerate(arguments[:-1]) if arg == "-o"), None)
        output = command_output or entry.get("output")
        if not output:
            raise AnalysisError("compile command does not identify its object file")
        object_file = absolute_file(output, directory)
        if not command_output and not object_file.is_file():
            object_file = absolute_file(output, build)
        # The Make/Ninja generator places objects under CMakeFiles/<target>.dir.
        match = re.search(r"(?:^|/)CMakeFiles/([^/]+)\.dir/", object_file.as_posix())
        if not match or match[1] not in by_name:
            raise AnalysisError(f"unknown object target: {object_file}")
        if by_name[match[1]] not in target_ids:
            continue
        if not object_file.is_file():
            raise AnalysisError(f"object file is missing: {object_file}")
        if any(arg.startswith(("-flto", "-fwhole-program")) for arg in arguments):
            raise AnalysisError("LTO/whole-program objects need a different analysis backend")
        depfile = Path(str(object_file) + ".d")
        # -MF can override the usual CMake/GCC depfile location.
        for i, arg in enumerate(arguments[:-1]):
            if arg == "-MF":
                depfile = absolute_file(arguments[i + 1], directory)
        files = read_depfile(depfile, root, directory)
        source = relative_file(source_file, root)
        if source:
            files.add(source)
        objects[str(object_file)] = ObjectInfo(by_name[match[1]], files, set(), set())
    if not objects:
        raise AnalysisError("compilation database is empty")
    paths = list(objects)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as executor:
        for path, symbols in zip(paths, executor.map(lambda value: read_symbols(value, nm), paths)):
            obj = objects[path]
            obj.definitions, obj.references, obj.initializer = symbols
    # Never silently ignore a compiled target source absent from the database.
    for target_id, target in targets.items():
        if target_id not in target_ids:
            continue
        for source in target.get("sources", []):
            if "compileGroupIndex" not in source or Path(source["path"]).suffix not in SOURCE_SUFFIXES:
                continue
            source_file = absolute_file(source["path"], root)
            if external_source(source_file, root, build):
                continue
            rel = relative_file(source_file, root)
            if rel and not any(obj.target == target_id and rel in obj.files for obj in objects.values()):
                raise AnalysisError(f"compiled source is absent from dependency graph: {rel}")
    return objects


def target_closure(start, targets):
    pending, visited = [start], set()
    while pending:
        node = pending.pop()
        if node in visited:
            continue
        visited.add(node)
        pending.extend(dep["id"] for dep in targets[node].get("dependencies", []) if dep["id"] in targets)
    return visited


def object_library_roots(target_id, targets, build):
    """Objects archived in static libraries are reached through symbols."""
    scope = target_closure(target_id, targets)
    archived, shared = set(), set()
    direct_objects = set()
    for key in scope:
        kind = targets[key]["type"]
        if kind in {"STATIC_LIBRARY", "SHARED_LIBRARY", "MODULE_LIBRARY"}:
            members = target_closure(key, targets)
            archived.update(members)
            if kind != "STATIC_LIBRARY":
                shared.update(members)
        if key == target_id or kind in {"SHARED_LIBRARY", "MODULE_LIBRARY"}:
            for fragment in targets[key].get("link", {}).get("commandFragments", []):
                for argument in shlex.split(fragment["fragment"]):
                    if argument.endswith((".o", ".obj")):
                        direct_objects.add(str(absolute_file(argument, build)))
    unconditional = {
        key for key in scope if targets[key]["type"] == "OBJECT_LIBRARY" and (key not in archived or key in shared)
    }
    return unconditional, direct_objects


def dependency_map(objects, targets, tests, intent_map=None, build=None):
    """Follow all possible symbol providers, preserving weak/duplicate providers."""
    providers = defaultdict(set)
    for path, obj in objects.items():
        for symbol in obj.definitions:
            providers[symbol].add(path)
    file_map = defaultdict(set)
    for test_name, target_id in tests.items():
        scope = target_closure(target_id, targets)
        allowed = {path for path, obj in objects.items() if obj.target in scope}
        project_targets = {objects[path].target for path in allowed}
        object_targets, direct_objects = object_library_roots(target_id, targets, build or Path.cwd())
        # Shared libraries load every object; static archives are reached via
        # symbol references. Whole-archive and custom link modes fail closed.
        fragments = " ".join(
            fragment["fragment"]
            for key in scope
            if key == target_id or key in project_targets
            for fragment in targets[key].get("link", {}).get("commandFragments", [])
        )
        if any(
            option in fragments
            for option in (
                "whole-archive",
                "-flto",
                "--undefined",
                "-Wl,-u,",
                "--require-defined",
                "--script",
                "-Wl,-T",
                "-Wl,-init",
            )
        ):
            raise AnalysisError("unsupported link mode")
        wrapped = set(re.findall(r"--wrap[=,]([^,\s]+)", fragments))
        pending = [
            path
            for path in allowed
            if objects[path].target == target_id
            or targets[objects[path].target]["type"] in {"SHARED_LIBRARY", "MODULE_LIBRARY"}
            or objects[path].target in object_targets
            or objects[path].initializer
            or str(Path(path).resolve()) in direct_objects
        ]
        visited = set()
        if not pending:
            raise AnalysisError(f"no root objects for test: {test_name}")
        while pending:
            path = pending.pop()
            if path in visited:
                continue
            visited.add(path)
            obj = objects[path]
            if intent_map is not None:
                symbols = "\n".join(obj.definitions | obj.references)
                for intent, signal in INTENT_SIGNALS.items():
                    if signal.search(symbols):
                        intent_map[intent].add(test_name)
            for file in obj.files:
                file_map[file].add(test_name)
            for symbol in obj.references:
                candidates = set(providers[symbol])
                if symbol in wrapped:
                    candidates.update(providers["__wrap_" + symbol])
                if symbol.startswith("__real_") and symbol[7:] in wrapped:
                    candidates.update(providers[symbol[7:]])
                pending.extend((candidates & allowed) - visited)
    return {file: sorted(names) for file, names in sorted(file_map.items())}


def discover_tests(build, targets):
    inventory = json.loads(
        run(
            [
                "ctest",
                "--test-dir",
                str(build / "faiss/npu/test"),
                "--show-only=json-v1",
            ]
        )
    )
    executables = {}
    for key, target in targets.items():
        if target["type"] == "EXECUTABLE":
            for artifact in target.get("artifacts", []):
                executables[absolute_file(artifact["path"], build)] = key
    tests = {}
    for test in inventory["tests"]:
        command = test.get("command", [])
        if not command:
            raise AnalysisError(f"test has no executable: {test['name']}")
        target = executables.get(absolute_file(command[0], build / "faiss/npu/test"))
        if target is None:
            raise AnalysisError(f"test command cannot be mapped to a CMake executable: {test['name']}")
        tests[test["name"]] = target
    if not tests:
        raise AnalysisError("CTest inventory is empty")
    return tests


def config_fingerprint(build):
    lines = (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    relevant = sorted(
        line
        for line in lines
        if re.match(
            r"(?:CMAKE_(?:BUILD_TYPE|CXX_COMPILER|C_COMPILER|.*FLAGS|SYSTEM_PROCESSOR)|"
            r"FAISS_|BUILD_SHARED_LIBS|BUILD_TESTING)[^=]*=",
            line,
        )
    )
    return hashlib.sha256("\n".join(relevant).encode()).hexdigest()


def build_graph(root, build):
    targets = load_targets(build)
    tests = discover_tests(build, targets)
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    match = re.search(r"^CMAKE_NM:FILEPATH=(.+)$", cache, re.M)
    nm = match[1].strip() if match else "nm"
    target_ids = set()
    for target_id in tests.values():
        target_ids.update(target_closure(target_id, targets))
    objects = load_objects(root, build, targets, nm, target_ids)
    intents = defaultdict(set)
    file_map = dependency_map(objects, targets, tests, intents, build)
    return {
        "schema": SCHEMA,
        "commit": run(["git", "rev-parse", "HEAD"], root).decode().strip(),
        "config": config_fingerprint(build),
        "tests": sorted(tests),
        "files": file_map,
        "intents": {intent: sorted(names) for intent, names in intents.items()},
    }


def select_tests(changes, graph, old_graph=None):
    """An unknown file is a coverage gap, not evidence of no affected tests."""
    files = dict(graph["files"])
    if changes.structural and old_graph is None:
        return "full", {}, ["deleted/renamed code requires a matching baseline graph"]
    if old_graph:
        for path, tests in old_graph["files"].items():
            files[path] = sorted(set(files.get(path, [])) | set(tests))
    evidence = defaultdict(list)
    functional_patches = []
    for path in changes.paths:
        patch_text = changes.file_patches.get(path, changes.patch)
        if tooling_only(ChangeSet([path], False, patch_text)):
            continue
        functional_patches.append(patch_text)
        tests = files.get(path)
        if not tests:
            return "full", {}, [f"no complete static dependency for {path}"]
        for test in tests:
            if test in graph["tests"]:
                evidence[test].append(path)
    if old_graph:
        for test in set(graph["tests"]) - set(old_graph["tests"]):
            evidence[test].append("new CTest registration")
    # Recommendations are additive and derived from runtime API references,
    # never from a hand-maintained list of test names or a network service.
    changed_lines = "\n".join(
        line[1:]
        for patch in functional_patches
        for line in patch.splitlines()
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
    )
    for intent, signal in INTENT_SIGNALS.items():
        if signal.search(changed_lines):
            for test in graph.get("intents", {}).get(intent, []):
                if test in graph["tests"]:
                    evidence[test].append(f"intent:{intent}")
    if not evidence:
        return "full", {}, ["functional changes selected no registered tests"]
    mode = "full" if set(evidence) == set(graph["tests"]) else "selected"
    return mode, dict(evidence), ["compiler prerequisites and transitive object symbols"]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--diff", default="")
    parser.add_argument("--base", default="")
    parser.add_argument("--base-graph", type=Path)
    parser.add_argument("--phase", choices=["preflight", "select"], required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--force-all", action="store_true")
    args = parser.parse_args()
    root, build = args.root.resolve(), args.build.resolve()
    plan = {"schema": SCHEMA, "mode": "full", "selected": [], "reasons": [], "evidence": {}}
    try:
        changes = read_changes(root, args.diff, args.base)
        plan["changed_files"] = changes.paths
        plan["diff_sha256"] = hashlib.sha256(changes.patch.encode()).hexdigest()
        if args.force_all:
            plan["reasons"] = ["UT_RUN_ALL=1"]
        elif tooling_only(changes):
            plan.update(mode="skip", reasons=["only non-runtime tooling/documentation changes"])
        elif args.phase == "select":
            graph = build_graph(root, build)
            old = None
            baseline_path = args.base_graph or build / "ut-impact-graph.json"
            if baseline_path.is_file() and args.base:
                candidate = json.loads(baseline_path.read_text(encoding="utf-8"))
                base_sha = run(["git", "rev-parse", f"{args.base}^{{commit}}"], root).decode().strip()
                if (
                    candidate.get("schema") == SCHEMA
                    and candidate.get("commit") == base_sha
                    and candidate.get("config") == graph["config"]
                ):
                    old = candidate
            mode, evidence, reasons = select_tests(changes, graph, old)
            plan.update(
                mode=mode,
                evidence=evidence,
                selected=graph["tests"] if mode == "full" else sorted(evidence),
                reasons=reasons,
                registered_tests=graph["tests"],
                baseline_graph_used=old is not None,
                tested_commit=graph["commit"],
                configuration=graph["config"],
            )
            write_json(build / "ut-impact-graph.json", graph)
        else:
            plan["reasons"] = ["functional or unknown changes require build analysis"]
    except (AnalysisError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        plan.update(mode="full", selected=[], evidence={}, reasons=[f"analysis unavailable: {error}"])
    if plan["mode"] == "selected":
        plan["ctest_regex"] = "^(" + "|".join(re.escape(name) for name in plan["selected"]) + ")$"
    else:
        plan["ctest_regex"] = ".*"
    plan["coverage_scope"] = {"skip": "not executed", "selected": "selected tests", "full": "full suite"}[plan["mode"]]
    write_json(args.plan, plan)
    if plan["mode"] == "skip":
        report = build / "coverage/report/index.html"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            '<title>NPU UT: skipped</title><h1>NPU UT: not executed</h1><p>'
            + html.escape("; ".join(plan["reasons"]))
            + '</p><p>No coverage was collected for this run.</p></html>\n',
            encoding="utf-8",
        )
    print("[UT impact] " + "; ".join(plan["reasons"]), file=sys.stderr)
    if args.phase == "select" and plan.get("registered_tests"):
        print(
            f"[UT impact] selected {len(plan['selected'])}/{len(plan['registered_tests'])} tests: "
            + ", ".join(plan["selected"]),
            file=sys.stderr,
        )
        for test in plan["selected"]:
            reasons = plan["evidence"].get(test, plan["reasons"])
            print(f"[UT impact] {test}: " + "; ".join(reasons), file=sys.stderr)
    print(plan["mode"])


if __name__ == "__main__":
    main()
