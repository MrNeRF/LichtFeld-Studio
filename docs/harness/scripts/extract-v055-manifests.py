#!/usr/bin/env python3
"""Extract strictly-pinned LichtFeld Studio v0.5.5 manifests and Python stubs.

Reads ONLY via `git show v0.5.5:...` and `git archive v0.5.5 ...` from the
LichtFeld Studio repository (never from the working tree) and writes
deterministic artifacts to `docs-harness/v0.5.5/`.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

EXPECTED_TAG = "v0.5.5"
EXPECTED_VERSION = "0.5.5"
EXPECTED_COMMIT = "b496983141dc5beb77ebf3143259c94273f949df"

EXCLUDED_POST_055 = {
    "cli_flags": [
        "--schedule",
        "--training-schedule",
    ],
    "cli_patterns": [
        "multi-path -v/--view (passing multiple space-separated paths or repeating -v)",
    ],
    "python_symbols": [
        "training_schedule",
        "apply_training_schedule",
    ],
    "config_keys": [
        "training_schedule",
        "fast_schedule",
    ],
    "eval_metrics": [
        "mean_alpha",
        "mean_transmittance",
        "frac_alpha_lt_99",
        "frac_alpha_lt_90",
        "splat_mean_opacity",
        "splat_frac_gt_90",
        "splat_frac_gt_99",
        "splat_frac_lt_30",
        "light_through",
    ],
}


# ---------------------------------------------------------------------------
# Git helpers (read-only against tagged v0.5.5 in gaussian-splatting-cuda)
# ---------------------------------------------------------------------------


def git_run(repo: Path, args: list[str], *, text: bool = True) -> Any:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=text,
    )
    return proc.stdout


def verify_tag(repo: Path, tag: str) -> str:
    commit = git_run(repo, ["rev-parse", f"{tag}^{{commit}}"]).strip()
    if tag == EXPECTED_TAG and commit != EXPECTED_COMMIT:
        raise RuntimeError(
            f"Tag {tag} resolved to {commit}, expected {EXPECTED_COMMIT}"
        )
    return commit


def git_show(repo: Path, tag: str, rel_path: str) -> str:
    return git_run(repo, ["show", f"{tag}:{rel_path}"], text=True)


def git_archive_bytes(repo: Path, tag: str, *paths: str) -> bytes:
    return git_run(repo, ["archive", "--format=tar", tag, *paths], text=False)


# ---------------------------------------------------------------------------
# C++ token / expression helpers
# ---------------------------------------------------------------------------


def strip_cpp_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving string literals (incl. R\"(...)\")."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        # Raw string literal R"delim(...)delim"
        if ch == "R" and i + 1 < n and src[i + 1] == '"':
            j = i + 2
            while j < n and src[j] != "(":
                j += 1
            if j < n:
                delim = src[i + 2 : j]
                end_marker = f"){delim}\""
                k = src.find(end_marker, j + 1)
                if k != -1:
                    out.append(src[i : k + len(end_marker)])
                    i = k + len(end_marker)
                    continue
        if ch == '"' or ch == "'":
            quote = ch
            j = i + 1
            while j < n:
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == quote:
                    j += 1
                    break
                j += 1
            out.append(src[i:j])
            i = j
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i + 2)
            if j == -1:
                break
            out.append("\n")
            i = j + 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            if j == -1:
                break
            out.append(" " * 1)
            i = j + 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching(src: str, start: int, open_ch: str, close_ch: str) -> int:
    """Find matching close delimiter starting from `start` (which must be `open_ch`)."""
    depth = 0
    i = start
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "R" and i + 1 < n and src[i + 1] == '"':
            j = i + 2
            while j < n and src[j] != "(":
                j += 1
            if j < n:
                delim = src[i + 2 : j]
                end_marker = f"){delim}\""
                k = src.find(end_marker, j + 1)
                if k != -1:
                    i = k + len(end_marker)
                    continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def split_top_level(expr: str, sep: str = ",") -> list[str]:
    """Split C++ argument/initializer list by `sep` at nesting depth 0."""
    parts: list[str] = []
    buf: list[str] = []
    depth_paren = depth_brace = depth_bracket = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "R" and i + 1 < n and expr[i + 1] == '"':
            j = i + 2
            while j < n and expr[j] != "(":
                j += 1
            if j < n:
                delim = expr[i + 2 : j]
                end_marker = f"){delim}\""
                k = expr.find(end_marker, j + 1)
                if k != -1:
                    buf.append(expr[i : k + len(end_marker)])
                    i = k + len(end_marker)
                    continue
        if ch in ('"', "'"):
            quote = ch
            j = i + 1
            while j < n:
                if expr[j] == "\\":
                    j += 2
                    continue
                if expr[j] == quote:
                    j += 1
                    break
                j += 1
            buf.append(expr[i:j])
            i = j
            continue
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif (
            ch == sep
            and depth_paren == 0
            and depth_brace == 0
            and depth_bracket == 0
        ):
            parts.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def unescape_cpp_string(raw: str) -> str:
    """Decode one or more adjacent C++ string literals (regular or raw)."""
    pieces: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        if raw[i] == "R" and i + 1 < n and raw[i + 1] == '"':
            j = i + 2
            while j < n and raw[j] != "(":
                j += 1
            delim = raw[i + 2 : j]
            end_marker = f"){delim}\""
            k = raw.find(end_marker, j + 1)
            if k != -1:
                pieces.append(raw[j + 1 : k])
                i = k + len(end_marker)
                continue
        if raw[i] == '"':
            j = i + 1
            chars: list[str] = []
            while j < n and raw[j] != '"':
                if raw[j] == "\\" and j + 1 < n:
                    esc = raw[j + 1]
                    mapping = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}
                    chars.append(mapping.get(esc, esc))
                    j += 2
                else:
                    chars.append(raw[j])
                    j += 1
            pieces.append("".join(chars))
            i = j + 1
            continue
        i += 1
    return "".join(pieces)


def extract_cpp_string_constants(src: str) -> dict[str, str]:
    """Extract constexpr char*/string_view string constants."""
    consts: dict[str, str] = {}
    pattern = re.compile(
        r"(?:static\s+)?(?:inline\s+)?constexpr\s+(?:const\s+char\*|auto|std::string_view)\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"
    )
    for m in pattern.finditer(src):
        name = m.group(1)
        end = src.find(";", m.end())
        if end == -1:
            continue
        rhs = src[m.end() : end].strip()
        if '"' in rhs:
            val = unescape_cpp_string(rhs)
            if val:
                consts[name] = val
    return consts


# ---------------------------------------------------------------------------
# 1. Optimization properties + CLI manifest extraction (v0.5.5)
# ---------------------------------------------------------------------------


def parse_optimization_properties(repo: Path, tag: str) -> dict[str, dict[str, Any]]:
    """Parse src/core/optimization_properties.cpp & parameters.hpp defaults."""
    prop_src = strip_cpp_comments(git_show(repo, tag, "src/core/optimization_properties.cpp"))
    hdr_src = strip_cpp_comments(git_show(repo, tag, "src/core/include/core/parameters.hpp"))

    # Parse struct OptimizationParameters defaults from parameters.hpp
    struct_defaults: dict[str, str] = {}
    opt_m = re.search(r"struct\s+OptimizationParameters\s*\{", hdr_src)
    if opt_m:
        body_end = find_matching(hdr_src, opt_m.end() - 1, "{", "}")
        opt_body = hdr_src[opt_m.end() : body_end]
        for line in opt_body.splitlines():
            line = line.strip()
            dm = re.match(
                r"^[A-Za-z0-9_:<>,\s\*&]+?\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=\s*([^;]+)|\{([^}]*)\})\s*;",
                line,
            )
            if dm:
                field = dm.group(1)
                val = (dm.group(2) if dm.group(2) is not None else dm.group(3)).strip()
                struct_defaults[field] = val

    # Parse builder calls in optimization_properties.cpp
    props: dict[str, dict[str, Any]] = {}
    call_re = re.compile(
        r"\.(float_prop|int_prop|size_prop|bool_prop|string_prop|enum_prop|vec3_prop)\s*\("
    )
    matches = list(call_re.finditer(prop_src))
    for idx, m in enumerate(matches):
        kind = m.group(1)
        close = find_matching(prop_src, m.end() - 1, "(", ")")
        if close == -1:
            continue
        arg_str = prop_src[m.end() : close]
        args = split_top_level(arg_str)
        if len(args) < 3:
            continue
        member_m = re.search(r"&OptimizationParameters::([A-Za-z0-9_]+)", args[0])
        member = member_m.group(1) if member_m else ""
        prop_id = unescape_cpp_string(args[1])
        label = unescape_cpp_string(args[2])

        # Trailing chain until next prop call
        next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(prop_src)
        chain = prop_src[close + 1 : next_start]
        json_key_m = re.search(r'\.json_key\(\s*("[^"]+")\s*\)', chain)
        json_key = unescape_cpp_string(json_key_m.group(1)) if json_key_m else prop_id
        json_required = ".json_required()" in chain
        strat_m = re.search(r"\.strategies\(\s*\{([^}]+)\}\s*\)", chain)
        strategies = (
            [unescape_cpp_string(s) for s in split_top_level(strat_m.group(1))]
            if strat_m
            else ["all"]
        )

        # Description is usually last string literal argument; choices for enum_prop
        desc = ""
        choices: list[str] = []
        if kind == "enum_prop":
            # enum_prop(&M, id, label, default, {{name, val}, ...}, desc)
            for a in reversed(args[3:]):
                if '"' in a and not a.startswith("{"):
                    desc = unescape_cpp_string(a)
                    break
            for a in args[3:]:
                if a.startswith("{"):
                    for pair in re.findall(r'\{\s*"([^"]+)"\s*,', a):
                        choices.append(pair)
                    break
        else:
            for a in reversed(args[3:]):
                if '"' in a:
                    desc = unescape_cpp_string(a)
                    break

        default_val = struct_defaults.get(member)
        type_map = {
            "float_prop": "float",
            "int_prop": "int",
            "size_prop": "int",
            "bool_prop": "bool",
            "string_prop": "string",
            "enum_prop": "enum",
            "vec3_prop": "vec3",
        }
        props[prop_id] = {
            "id": prop_id,
            "member": member,
            "json_key": json_key,
            "label": label,
            "type": type_map[kind],
            "default": default_val,
            "description": desc,
            "choices": choices,
            "json_required": json_required,
            "strategies": strategies,
        }
    return props


def parse_cli_bindings(arg_src: str) -> dict[str, dict[str, Any]]:
    """Parse OPTIMIZATION_CLI_BINDINGS array in argument_parser.cpp."""
    bindings: dict[str, dict[str, Any]] = {}
    m = re.search(r"OPTIMIZATION_CLI_BINDINGS\s*\{", arg_src)
    if not m:
        return bindings
    end = find_matching(arg_src, m.end() - 1, "{", "}")
    body = arg_src[m.end() : end]
    for bm in re.finditer(r"OptimizationCliBinding\s*\{", body):
        bend = find_matching(body, bm.end() - 1, "{", "}")
        items = split_top_level(body[bm.end() : bend])
        if len(items) < 3:
            continue
        flag = unescape_cpp_string(items[0])
        prop_id = unescape_cpp_string(items[1])
        kind = items[2].strip()
        inverted = len(items) >= 4 and items[3].strip() == "true"
        suffix = unescape_cpp_string(items[4]) if len(items) >= 5 else ""
        bindings[flag] = {
            "flag": flag,
            "property_id": prop_id,
            "kind": kind,
            "inverted": inverted,
            "help_suffix": suffix,
        }
    return bindings


def infer_choices_from_text(text: str) -> list[str]:
    """Extract obvious enum/choice lists from flag descriptions."""
    choices: list[str] = []
    # Pattern: "values: a, b, c" or "values: a, b, or c"
    m = re.search(r"values:\s*([a-zA-Z0-9_+,.\-\s]+?)(?:\s*\(|\s*;|\s*$)", text)
    if m:
        raw = m.group(1)
        raw = re.sub(r"\bor\b", ",", raw)
        choices = [t.strip().strip("'\"") for t in raw.split(",") if t.strip()]
    return choices


def cpp_type_to_cli_type(cpp_type: str | None, is_flag: bool) -> str:
    if is_flag:
        return "bool"
    if not cpp_type:
        return "string"
    t = cpp_type.strip()
    if any(k in t for k in ("int", "uint", "size_t")):
        return "int"
    if any(k in t for k in ("float", "double")):
        return "float"
    if "bool" in t:
        return "bool"
    return "string"


def parse_args_block(
    block: str,
    *,
    consts: dict[str, str],
    opt_props: dict[str, dict[str, Any]],
    opt_bindings: dict[str, dict[str, Any]],
    default_group: str = "OPTIONS",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse ::args::* declarations inside a C++ function block."""
    groups: dict[str, str] = {}
    for gm in re.finditer(r"::args::Group\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", block):
        gname = gm.group(1)
        gend = find_matching(block, gm.end() - 1, "(", ")")
        if gend == -1:
            continue
        gargs = split_top_level(block[gm.end() : gend])
        if len(gargs) >= 2:
            title = unescape_cpp_string(gargs[1]).strip().rstrip(":")
            if title:
                groups[gname] = title

    flags: list[dict[str, Any]] = []
    positionals: list[dict[str, Any]] = []

    decl_re = re.compile(
        r"::args::(HelpFlag|Flag|CounterFlag|ValueFlag|ValueFlagList|MapFlag|MapFlagList|Positional|PositionalList)"
        r"(?:\s*<([^>]+)>)?\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
    )

    def resolve_help(expr: str) -> tuple[str, str | None, list[str]]:
        expr = expr.strip()
        std_str_m = re.match(r"^std::string\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)$", expr)
        if std_str_m and std_str_m.group(1) in consts:
            desc = consts[std_str_m.group(1)]
            return desc, None, infer_choices_from_text(desc)
        help_m = re.search(r'optimization_cli_help\(\s*("[^"]+")\s*\)', expr)
        if help_m:
            flag_key = unescape_cpp_string(help_m.group(1))
            binding = opt_bindings.get(flag_key)
            if binding:
                prop = opt_props.get(binding["property_id"], {})
                prefix = "Disable: " if binding["inverted"] else ""
                desc = f"{prefix}{prop.get('description', '')}{binding['help_suffix']}".strip()
                default_val = prop.get("default")
                choices = list(prop.get("choices") or [])
                if not choices:
                    choices = infer_choices_from_text(desc)
                return desc, default_val, choices
        if expr in consts:
            desc = consts[expr]
            return desc, None, infer_choices_from_text(desc)
        if '"' in expr:
            # Handle std::string(...) or constant + string concatenation
            if "+" in expr:
                parts = []
                for tok in re.split(r"\+", expr):
                    tok = tok.strip()
                    if tok in consts:
                        parts.append(consts[tok])
                    elif '"' in tok:
                        parts.append(unescape_cpp_string(tok))
                desc = "".join(parts)
            else:
                desc = unescape_cpp_string(expr)
            return desc, None, infer_choices_from_text(desc)
        return "", None, []

    for dm in decl_re.finditer(block):
        kind = dm.group(1)
        tpl_type = dm.group(2)
        end = find_matching(block, dm.end() - 1, "(", ")")
        if end == -1:
            continue
        args = split_top_level(block[dm.end() : end])
        if len(args) < 3:
            continue
        parent = args[0].strip()
        group_name = groups.get(parent, default_group)
        metavar = unescape_cpp_string(args[1])
        desc, default_val, choices = resolve_help(args[2])

        if kind in ("Positional", "PositionalList"):
            positionals.append(
                {
                    "name": metavar,
                    "multiple": kind == "PositionalList",
                    "value_type": cpp_type_to_cli_type(tpl_type, False),
                    "description": desc,
                }
            )
            continue

        if len(args) < 4:
            continue
        matcher = args[3].strip()
        short_flags: list[str] = []
        long_flags: list[str] = []
        if matcher.startswith("{") and matcher.endswith("}"):
            for item in split_top_level(matcher[1:-1]):
                item = item.strip()
                if item.startswith("'") and item.endswith("'") and len(item) == 3:
                    short_flags.append(f"-{item[1]}")
                elif '"' in item:
                    long_flags.append(f"--{unescape_cpp_string(item)}")
        if kind in ("MapFlag", "MapFlagList"):
            # 5th arg is the map expression (not a default value); extract keys if inline map literal
            if len(args) >= 5 and not choices:
                map_arg = args[4]
                inline_keys = re.findall(r'\{\s*"([^"]+)"\s*,', map_arg)
                if inline_keys:
                    choices = inline_keys
            if len(args) >= 6 and default_val is None:
                raw_def = args[5].strip()
                if raw_def and not raw_def.startswith("::args::"):
                    default_val = unescape_cpp_string(raw_def) if '"' in raw_def else raw_def
        elif len(args) >= 5 and default_val is None:
            raw_def = args[4].strip()
            if raw_def and not raw_def.startswith("::args::"):
                default_val = unescape_cpp_string(raw_def) if '"' in raw_def else raw_def

        if not long_flags and not short_flags:
            continue
        primary_long = long_flags[0] if long_flags else ""
        aliases = long_flags[1:] if len(long_flags) > 1 else []
        is_bool_flag = kind in ("HelpFlag", "Flag", "CounterFlag")
        val_type = "enum" if (choices or kind in ("MapFlag", "MapFlagList")) else cpp_type_to_cli_type(tpl_type, is_bool_flag)

        entry: dict[str, Any] = {
            "long": primary_long,
            "short": short_flags,
            "aliases": aliases,
            "takes_value": not is_bool_flag,
            "multiple": kind in ("ValueFlagList", "MapFlagList", "CounterFlag"),
            "value_type": val_type,
            "metavar": None if is_bool_flag else metavar,
            "group": group_name,
            "description": desc,
        }
        if choices:
            entry["choices"] = choices
        if default_val is not None:
            entry["default"] = default_val
        flags.append(entry)

    # Expand SogFlags helper if used
    if re.search(r"\bSogFlags\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", block):
        sog_flags = [
            ("--sog-iterations", "int", "iterations", "10", "SOG k-means iterations (default: 10)"),
            ("--lod-levels", "int", "value", "4", "LOD levels including finest [1-8] (default: 4)"),
            ("--lod-chunk-count", "int", "value", "512", "Target unit size in K gaussians (default: 512)"),
            ("--lod-chunk-min", "int", "value", "8", "Minimum extent split size in K gaussians (default: 8)"),
            ("--lod-ratio", "float", "value", "0.5", "LOD keep ratio (default: 0.5)"),
            ("--lod-chunk-extent", "float", "value", "16", "Leaf extent in world units (default: 16)"),
        ]
        sog_m = re.search(r"\bSogFlags\s+[A-Za-z_][A-Za-z0-9_]*\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)", block)
        sog_group = groups.get(sog_m.group(1), default_group) if sog_m else default_group
        for fl, vtype, mv, dv, desc in sog_flags:
            flags.append(
                {
                    "long": fl,
                    "short": [],
                    "aliases": [],
                    "takes_value": True,
                    "multiple": False,
                    "value_type": vtype,
                    "metavar": mv,
                    "group": sog_group,
                    "default": dv,
                    "description": desc,
                }
            )

    # Expand LogLevelFlag helper if used
    if re.search(r"\bLogLevelFlag\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", block):
        ll_m = re.search(r"\bLogLevelFlag\s+[A-Za-z_][A-Za-z0-9_]*\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)", block)
        ll_group = groups.get(ll_m.group(1), default_group) if ll_m else default_group
        flags.append(
            {
                "long": "--log-level",
                "short": [],
                "aliases": [],
                "takes_value": True,
                "multiple": False,
                "value_type": "enum",
                "metavar": "level",
                "choices": ["trace", "debug", "info", "perf", "warn", "error", "critical", "off"],
                "default": "info",
                "group": ll_group,
                "description": "Log level (trace, debug, info, perf, warn, error, critical, off)",
            }
        )

    return flags, positionals


def extract_function_body(src: str, signature_regex: str) -> str:
    m = re.search(signature_regex, src)
    if not m:
        raise RuntimeError(f"Could not locate C++ function matching: {signature_regex}")
    paren_open = src.find("(", m.start())
    if paren_open == -1:
        raise RuntimeError(f"No parameter list for: {signature_regex}")
    paren_close = find_matching(src, paren_open, "(", ")")
    if paren_close == -1:
        raise RuntimeError(f"Unclosed parameter list for: {signature_regex}")
    brace = src.find("{", paren_close + 1)
    end = find_matching(src, brace, "{", "}")
    if end == -1:
        raise RuntimeError(f"Unclosed function body for: {signature_regex}")
    return src[brace : end + 1]


def extract_cli_manifest(
    repo: Path, tag: str, opt_props: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    raw_src = git_show(repo, tag, "src/core/argument_parser.cpp")
    src = strip_cpp_comments(raw_src)
    consts = extract_cpp_string_constants(src)
    opt_bindings = parse_cli_bindings(src)

    # Top-level parser
    top_body = extract_function_body(src, r"parse_arguments\s*\(")
    top_flags, _ = parse_args_block(
        top_body, consts=consts, opt_props=opt_props, opt_bindings=opt_bindings
    )

    # Enrich known explicit enum choices from argument_parser.cpp
    explicit_choices: dict[str, list[str]] = {
        "--strategy": ["mrnf", "mcmc", "igs+", "mnrf", "lfs"],
        "--profile": ["sfm", "lidar", "default", "standard", "lidar-flat", "tersus"],
        "--resize_factor": ["auto", "1", "2", "4", "8"],
        "--sharpen-kernel": ["usm", "laplacian4", "laplacian8"],
        "--centralize": ["off", "by_pointcloud", "by_cameras"],
        "--depth-loss-mode": ["ssi", "ssi-disparity", "ssi-depth", "metric"],
        "--normal-loss-space": ["auto", "camera-opencv", "camera-opengl", "world"],
        "--eval-space": ["distorted", "undistorted"],
        "--eval-bit-depth": ["auto", "8", "16", "float"],
        "--eval-mask-report": ["mask", "unmasked", "inverted"],
        "--ppisp-holdout-appearance": ["nearest", "none"],
        "--slam-packed-fisheye": ["side-by-side", "top-bottom"],
        "--log-level": ["trace", "debug", "info", "perf", "warn", "error", "critical", "off"],
        "--export": ["ply", "sog", "ssog", "spz", "usd", "usda", "usdc", "html", "rad"],
    }
    for f in top_flags:
        if f["long"] in explicit_choices and "choices" not in f:
            f["choices"] = explicit_choices[f["long"]]
            if f["value_type"] == "string":
                f["value_type"] = "enum"

    # Extract each subcommand
    subcommands: dict[str, dict[str, Any]] = {}

    def add_parsed_subcommand(
        name: str,
        fn_regex: str,
        *,
        summary: str,
        aliases: list[str] | None = None,
        extra_choices: dict[str, list[str]] | None = None,
        forwards_training_flags: bool = False,
    ) -> None:
        body = extract_function_body(src, fn_regex)
        sflags, spos = parse_args_block(
            body, consts=consts, opt_props=opt_props, opt_bindings=opt_bindings
        )
        if extra_choices:
            for fl in sflags:
                if fl["long"] in extra_choices:
                    fl["choices"] = extra_choices[fl["long"]]
                    if fl["value_type"] == "string":
                        fl["value_type"] = "enum"
        entry: dict[str, Any] = {
            "name": name,
            "aliases": aliases or [],
            "summary": summary,
            "positionals": spos,
            "flags": sflags,
        }
        if forwards_training_flags:
            entry["forwards_training_flags"] = True
        subcommands[name] = entry

    add_parsed_subcommand(
        "convert",
        r"parseConvertArgs\s*\(",
        summary="Convert splat files between formats",
        extra_choices={
            "--format": [
                "ply", "sog", "ssog", "spz", "glb", "html", "usd",
                "usda", "usdc", "rad", "licht", "trigsbin", "asog",
            ],
            "--spz-version": ["3", "4"],
            "--lod-builder": ["bhatt", "octree"],
        },
    )

    # voxelize is inline inside parse_args()
    parse_args_body = extract_function_body(src, r"lfs::core::args::parse_args\s*\(")
    vox_m = re.search(r'if\s*\(\s*arg1\s*==\s*"voxelize"\s*\)\s*\{', parse_args_body)
    if not vox_m:
        raise RuntimeError("Could not find voxelize block in parse_args")
    vox_end = find_matching(parse_args_body, vox_m.end() - 1, "{", "}")
    vox_block = parse_args_body[vox_m.end() - 1 : vox_end + 1]
    vox_flags, vox_pos = parse_args_block(
        vox_block, consts=consts, opt_props=opt_props, opt_bindings=opt_bindings
    )
    for fl in vox_flags:
        if fl["long"] == "--filter":
            fl["choices"] = ["cleanup", "none"]
            fl["value_type"] = "enum"
    subcommands["voxelize"] = {
        "name": "voxelize",
        "aliases": [],
        "summary": "Generate a .voxel.json/.voxel.bin collision pair or a Voxel Schematic (.schem)",
        "positionals": vox_pos,
        "flags": vox_flags,
    }

    add_parsed_subcommand(
        "compare",
        r"parseCompareArgs\s*\(",
        summary="Score test images against reference images (PSNR, SSIM, LPIPS, optionally FLIP)",
        extra_choices={
            "--eval-space": ["distorted", "undistorted"],
            "--eval-bit-depth": ["auto", "8", "16", "float"],
            "--eval-mask-report": ["mask", "unmasked", "inverted"],
        },
    )

    # eval forwards top-level options except disallowed flags
    eval_body = extract_function_body(src, r"parseEvalArgs\s*\(")
    disallowed_m = re.search(
        r"for\s*\(\s*const\s+std::string_view\s+flag\s*:\s*\{([^}]+)\}", eval_body
    )
    disallowed_eval = (
        [unescape_cpp_string(x) for x in split_top_level(disallowed_m.group(1))]
        if disallowed_m
        else []
    )
    eval_help_body = extract_function_body(src, r"evaluation_options_help\s*\(")
    eval_opt_m = re.search(
        r"for\s*\(\s*const\s+std::string_view\s+flag\s*:\s*\{([^}]+)\}", eval_help_body
    )
    eval_highlighted = (
        [unescape_cpp_string(x) for x in split_top_level(eval_opt_m.group(1))]
        if eval_opt_m
        else []
    )
    eval_highlighted.extend(["--eval-mask-report", "--no-save-eval-images"])
    top_by_long = {f["long"]: f for f in top_flags if f["long"]}
    eval_flags = [
        {
            "long": "--help",
            "short": ["-h"],
            "aliases": [],
            "takes_value": False,
            "multiple": False,
            "value_type": "bool",
            "metavar": None,
            "group": "OPTIONS",
            "description": "Display help menu",
        },
        {
            "long": "--output-path",
            "short": ["-o"],
            "aliases": [],
            "takes_value": True,
            "multiple": False,
            "value_type": "string",
            "metavar": "output",
            "group": "OPTIONS",
            "description": "Output folder for evaluation metrics and comparison images (required)",
        },
        {
            "long": "--data-path",
            "short": ["-d"],
            "aliases": [],
            "takes_value": True,
            "multiple": False,
            "value_type": "string",
            "metavar": "dataset",
            "group": "OPTIONS",
            "description": "Dataset folder (required when evaluating a standalone splat file)",
        },
    ]
    for fl in eval_highlighted:
        if fl in top_by_long:
            eval_flags.append(dict(top_by_long[fl]))
    subcommands["eval"] = {
        "name": "eval",
        "aliases": [],
        "summary": "Score a .licht project, .resume checkpoint or splat file without training it",
        "positionals": [
            {
                "name": "model",
                "multiple": False,
                "value_type": "string",
                "description": "Path to .licht project, .resume checkpoint, or splat file",
            }
        ],
        "inherits_top_level_flags": True,
        "disallowed_flags": disallowed_eval,
        "flags": eval_flags,
    }

    add_parsed_subcommand(
        "mesh2splat",
        r"parseMesh2SplatArgs\s*\(",
        aliases=["mesh-to-splat"],
        summary="Convert mesh files to Gaussian splats",
        extra_choices={
            "--format": ["ply", "sog", "ssog", "spz", "glb", "html", "usd", "usda", "usdc", "rad"],
            "--spz-version": ["3", "4"],
        },
    )

    add_parsed_subcommand(
        "mask-video",
        r"parseVideoMaskArgs\s*\(",
        summary="Generate SAM2.1 masks for a video or extracted frames",
    )

    add_parsed_subcommand(
        "preprocess",
        r"parsePreprocessArgs\s*\(",
        summary="Generate dataset depth and/or normal maps with DA3",
        extra_choices={
            "--mode": ["depth", "normal", "both"],
            "--inference-backend": ["native", "auto"],
            "--bit-depth": ["8", "16"],
        },
    )

    add_parsed_subcommand(
        "batch-train",
        r"parseBatchTrainArgs\s*\(",
        aliases=["batch", "batch_train"],
        summary="Sequentially train Gaussian Splatting models on multiple datasets",
        forwards_training_flags=True,
    )

    # plugin subcommand (manual dispatch in parse_args)
    subcommands["plugin"] = {
        "name": "plugin",
        "aliases": [],
        "summary": "Manage plugins (create, check, list)",
        "sub_actions": [
            {"name": "create", "args": ["<name>"], "description": "Create plugin with venv and VS Code config"},
            {"name": "check", "args": ["<name>"], "description": "Validate plugin structure"},
            {"name": "list", "args": [], "description": "List installed plugins"},
        ],
        "positionals": [
            {"name": "command", "multiple": False, "value_type": "enum", "description": "create, check, or list"},
            {"name": "name", "multiple": False, "value_type": "string", "description": "Plugin name (required for create and check)"},
        ],
        "flags": [
            {
                "long": "--help",
                "short": ["-h"],
                "aliases": [],
                "takes_value": False,
                "multiple": False,
                "value_type": "bool",
                "metavar": None,
                "group": "OPTIONS",
                "description": "Display plugin command usage",
            }
        ],
    }

    # licht subcommand (manual parser in parseLichtArgs)
    subcommands["licht"] = {
        "name": "licht",
        "aliases": [],
        "summary": "Inspect or maintain .licht project files (embed dataset, list/prune/remove checkpoints)",
        "listed_in_top_help": False,
        "positionals": [
            {"name": "project.licht", "multiple": False, "value_type": "string", "description": "Path to .licht project file"},
        ],
        "flags": [
            {
                "long": "--help",
                "short": ["-h"],
                "aliases": [],
                "takes_value": False,
                "multiple": False,
                "value_type": "bool",
                "metavar": None,
                "group": "OPTIONS",
                "description": "Display licht subcommand usage",
            },
            {
                "long": "--embed",
                "short": [],
                "aliases": [],
                "takes_value": True,
                "optional_value": True,
                "multiple": False,
                "value_type": "string",
                "metavar": "dataset",
                "group": "OPTIONS",
                "description": "Embed the referenced dataset, or the given dataset folder",
            },
            {
                "long": "--checkpoints",
                "short": [],
                "aliases": [],
                "takes_value": False,
                "multiple": False,
                "value_type": "bool",
                "metavar": None,
                "group": "OPTIONS",
                "description": "List the training checkpoints stored in the project",
            },
            {
                "long": "--prune-checkpoints",
                "short": [],
                "aliases": [],
                "takes_value": False,
                "multiple": False,
                "value_type": "bool",
                "metavar": None,
                "group": "OPTIONS",
                "description": "Remove every checkpoint except the one training resumes from",
            },
            {
                "long": "--keep",
                "short": [],
                "aliases": [],
                "takes_value": True,
                "multiple": False,
                "value_type": "int",
                "metavar": "N",
                "group": "OPTIONS",
                "description": "With --prune-checkpoints, also keep the N newest other checkpoints",
            },
            {
                "long": "--remove-checkpoints",
                "short": [],
                "aliases": [],
                "takes_value": True,
                "multiple": False,
                "value_type": "string",
                "metavar": "iteration[,iteration...]",
                "group": "OPTIONS",
                "description": "Remove the checkpoints saved at these iterations",
            },
        ],
    }

    # Enforce strict v0.5.5 purity: forbid post-0.5.5 flags anywhere
    all_flag_names: set[str] = set()
    for fl in top_flags:
        if fl["long"]:
            all_flag_names.add(fl["long"])
        all_flag_names.update(fl["aliases"])
    for sc in subcommands.values():
        for fl in sc["flags"]:
            if fl["long"]:
                all_flag_names.add(fl["long"])
            all_flag_names.update(fl["aliases"])

    leaked = [f for f in EXCLUDED_POST_055["cli_flags"] if f in all_flag_names]
    if leaked:
        raise RuntimeError(f"Post-0.5.5 CLI flags leaked into v0.5.5 manifest: {leaked}")

    return {
        "version": EXPECTED_VERSION,
        "tag": tag,
        "binary_names": ["LichtFeld-Studio", "lichtfeld-studio"],
        "environment_variables": [
            {
                "name": "LFS_LOG_LEVEL",
                "description": "Set log level (trace, debug, info, perf, warn, error, critical, off)",
            }
        ],
        "top_level_flags": top_flags,
        "subcommands": subcommands,
    }


# ---------------------------------------------------------------------------
# 2. MCP manifest extraction (v0.5.5)
# ---------------------------------------------------------------------------


def normalize_mcp_tool_name(name: str) -> str:
    return name.replace(".", "_")


def parse_json_properties_block(block: str) -> dict[str, dict[str, Any]]:
    """Best-effort parser for nlohmann::json `properties` initializers in MCP C++ files."""
    props: dict[str, dict[str, Any]] = {}
    block = block.strip()
    if not block or block in ("json::object()", "{}", "nlohmann::json::object()"):
        return props

    # Unwrap outer json{...} or {...}
    m = re.match(r"^(?:nlohmann::)?json\s*\{", block)
    if m:
        end = find_matching(block, m.end() - 1, "{", "}")
        inner = block[m.end() : end] if end != -1 else block
    elif block.startswith("{") and block.endswith("}"):
        inner = block[1:-1]
    else:
        inner = block

    for entry in split_top_level(inner):
        entry = entry.strip()
        if not entry.startswith("{"):
            continue
        end = find_matching(entry, 0, "{", "}")
        if end == -1:
            continue
        kv = split_top_level(entry[1:end])
        if len(kv) < 2 or '"' not in kv[0]:
            continue
        pname = unescape_cpp_string(kv[0])
        spec_raw = kv[1]
        spec: dict[str, Any] = {}
        t_m = re.search(r'\{\s*"type"\s*,\s*"([^"]+)"\s*\}', spec_raw)
        if t_m:
            spec["type"] = t_m.group(1)
        elif "number_array_schema" in spec_raw or "bounded_rotation_schema" in spec_raw or "positive_scale_schema" in spec_raw:
            spec["type"] = "array"
        elif re.search(r"\bstring\b", spec_raw):
            spec["type"] = "string"
        elif re.search(r"\bboolean\b", spec_raw):
            spec["type"] = "boolean"
        elif re.search(r"\binteger\b|\brevision\b", spec_raw):
            spec["type"] = "integer"
        elif re.search(r"\btarget\b", spec_raw):
            spec["type"] = "object"
        else:
            spec["type"] = "any"

        d_m = re.search(r'\{\s*"description"\s*,\s*((?:"(?:[^"\\]|\\.)*"\s*)+)\}', spec_raw)
        if d_m:
            spec["description"] = unescape_cpp_string(d_m.group(1))
        e_m = re.search(r'\{\s*"enum"\s*,\s*(?:json::array\s*\(\s*)?\{([^}]+)\}', spec_raw)
        if e_m:
            spec["enum"] = [unescape_cpp_string(x) for x in split_top_level(e_m.group(1)) if '"' in x]
        props[pname] = spec
    return props


def parse_mcp_struct_tool(
    struct_body: str, source_file: str
) -> dict[str, Any] | None:
    """Parse designated-initializer McpTool{ .name = ..., .description = ..., .input_schema = ... }."""
    name_m = re.search(r"\.name\s*=\s*((?:\"[^\"]+\"\s*)+)(.)", struct_body)
    if not name_m or name_m.group(2) == "+":
        return None
    raw_name = unescape_cpp_string(name_m.group(1))
    if not raw_name or raw_name.startswith("mcp.tool:"):
        return None

    desc = ""
    desc_m = re.search(r"\.description\s*=\s*((?:\"(?:[^\"\\]|\\.)*\"\s*)+)", struct_body)
    if desc_m:
        desc = unescape_cpp_string(desc_m.group(1))

    cat = raw_name.split(".")[0] if "." in raw_name else raw_name.split("_")[0]
    cat_m = re.search(r'\.category\s*=\s*"([^"]+)"', struct_body)
    if cat_m:
        cat = cat_m.group(1)

    props: dict[str, dict[str, Any]] = {}
    required: list[str] = []
    schema_m = re.search(r"\.input_schema\s*=\s*\{", struct_body)
    if schema_m:
        send = find_matching(struct_body, schema_m.end() - 1, "{", "}")
        sbody = struct_body[schema_m.end() : send] if send != -1 else ""
        prop_m = re.search(r"\.properties\s*=\s*", sbody)
        if prop_m:
            rest = sbody[prop_m.end() :].lstrip()
            if rest.startswith("json{") or rest.startswith("nlohmann::json{") or rest.startswith("{"):
                open_idx = rest.find("{")
                pend = find_matching(rest, open_idx, "{", "}")
                if pend != -1:
                    props = parse_json_properties_block(rest[: pend + 1])
        req_m = re.search(r"\.required\s*=\s*\{([^}]*)\}", sbody)
        if req_m:
            required = [
                unescape_cpp_string(x)
                for x in split_top_level(req_m.group(1))
                if '"' in x
            ]

    return {
        "name": normalize_mcp_tool_name(raw_name),
        "raw_name": raw_name,
        "category": cat,
        "description": desc,
        "required": required,
        "properties": props,
        "source_file": source_file,
    }


def extract_mcp_manifest(repo: Path, tag: str) -> dict[str, Any]:
    mcp_files = [
        "src/mcp/mcp_tools.cpp",
        "src/mcp/shared_scene_tools.cpp",
        "src/app/mcp_gui_tools.cpp",
        "src/app/mcp_operator_tools.cpp",
        "src/app/mcp_runtime_tools.cpp",
        "src/app/mcp_sequencer_tools.cpp",
        "src/app/mcp_ui_registry_tools.cpp",
        "src/app/mcp_editor_tools.cpp",
        "src/app/mcp_shader_tools.cpp",
    ]

    tools_by_name: dict[str, dict[str, Any]] = {}
    resources_by_uri: dict[str, dict[str, Any]] = {}

    def record_tool(t: dict[str, Any]) -> None:
        key = t["name"]
        if key in tools_by_name:
            # Prefer GUI/app override if richer, while keeping union of properties
            prev = tools_by_name[key]
            merged_props = {**prev.get("properties", {}), **t.get("properties", {})}
            chosen = t if t["source_file"].startswith("src/app/") else prev
            chosen = dict(chosen)
            chosen["properties"] = merged_props
            if not chosen["required"] and prev.get("required"):
                chosen["required"] = prev["required"]
            tools_by_name[key] = chosen
        else:
            tools_by_name[key] = t

    def record_resource(r: dict[str, Any]) -> None:
        key = r["uri"]
        if key not in resources_by_uri or r["source_file"].startswith("src/app/"):
            resources_by_uri[key] = r

    for rel in mcp_files:
        src = strip_cpp_comments(git_show(repo, tag, rel))

        # 1) Direct registry.register_tool(McpTool{...}, ...)
        for m in re.finditer(r"register_tool\s*\(", src):
            end = find_matching(src, m.end() - 1, "(", ")")
            if end == -1:
                continue
            call_body = src[m.end() : end]
            tm = re.search(r"(?:mcp::)?McpTool\s*\{", call_body)
            if not tm:
                continue
            tend = find_matching(call_body, tm.end() - 1, "{", "}")
            if tend == -1:
                continue
            tool = parse_mcp_struct_tool(call_body[tm.end() : tend], rel)
            if tool:
                record_tool(tool)

        # 2) register_gui_operator_tool(..., GuiOperatorToolBinding{...})
        for m in re.finditer(r"register_gui_operator_tool\s*\(", src):
            end = find_matching(src, m.end() - 1, "(", ")")
            if end == -1:
                continue
            call_body = src[m.end() : end]
            bm = re.search(r"GuiOperatorToolBinding\s*\{", call_body)
            if not bm:
                continue
            bend = find_matching(call_body, bm.end() - 1, "{", "}")
            bbody = call_body[bm.end() : bend]
            tn_m = re.search(r'\.tool_name\s*=\s*"([^"]+)"', bbody)
            if not tn_m:
                continue
            raw_name = tn_m.group(1)
            cat_m = re.search(r'\.category\s*=\s*"([^"]+)"', bbody)
            desc_m = re.search(r'\.description\s*=\s*((?:"(?:[^"\\]|\\.)*"\s*)+)', bbody)
            req_m = re.search(r"\.required\s*=\s*\{([^}]*)\}", bbody)
            props: dict[str, dict[str, Any]] = {}
            po_m = re.search(r"\.property_overrides\s*=\s*json\s*\{", bbody)
            if po_m:
                po_end = find_matching(bbody, po_m.end() - 1, "{", "}")
                if po_end != -1:
                    props = parse_json_properties_block(bbody[po_m.end() - 1 : po_end + 1])
            record_tool(
                {
                    "name": normalize_mcp_tool_name(raw_name),
                    "raw_name": raw_name,
                    "category": cat_m.group(1) if cat_m else raw_name.split(".")[0],
                    "description": unescape_cpp_string(desc_m.group(1)) if desc_m else "",
                    "required": [
                        unescape_cpp_string(x)
                        for x in split_top_level(req_m.group(1))
                        if '"' in x
                    ]
                    if req_m
                    else [],
                    "properties": props,
                    "source_file": rel,
                }
            )

        # 3) AprilTag loop in mcp_gui_tools.cpp (ternary .name)
        if rel == "src/app/mcp_gui_tools.cpp" and "transform.scale_by_apriltags" in src:
            base_props = {
                "family": {"type": "string", "description": "AprilTag family name (default: tag36h11)"},
                "min_views": {"type": "integer", "description": "Minimum number of camera views per tag (default: 2)"},
                "min_parallax_deg": {"type": "number", "description": "Minimum ray parallax angle in degrees (default: 1.5)"},
                "max_reprojection_error_px": {"type": "number", "description": "Maximum reprojection error in pixels (default: 3.0)"},
                "max_hamming": {"type": "integer", "description": "Maximum corrected bit errors (default: 1)"},
                "min_decision_margin": {"type": "number", "description": "Minimum detector decision margin (default: 25.0)"},
                "active_cameras_only": {"type": "boolean", "description": "Scan only training-enabled cameras (default: false)"},
                "max_image_width": {"type": "integer", "description": "Optional maximum decoded image width in pixels (default: 0)"},
            }
            scale_extra = {
                "constraints": {"type": "array", "description": "Array of {tag_a, tag_b, distance} constraints in real-world units"},
                "inlier_relative_threshold": {"type": "number", "description": "RANSAC relative error threshold (default: 0.02)"},
                "inlier_absolute_threshold": {"type": "number", "description": "Optional RANSAC absolute error floor (default: 0.0)"},
                "min_inliers": {"type": "integer", "description": "Minimum required inlier constraints (default: 1)"},
                "min_inlier_ratio": {"type": "number", "description": "Minimum required inlier ratio (default: 0.5)"},
                "manifest_path": {"type": "string", "description": "Optional output file path for calibration manifest JSON"},
                "apply_to_scene": {"type": "boolean", "description": "Apply computed scale transform to scene nodes (default: true)"},
                "targets": {"type": "array", "description": "Explicit partial targets; omitted targets scale the complete scene"},
            }
            record_tool(
                {
                    "name": "transform_detect_apriltags",
                    "raw_name": "transform.detect_apriltags",
                    "category": "transform",
                    "description": "Start an AprilTag detection job; read results with runtime.job_describe for apriltag.scan",
                    "required": [],
                    "properties": dict(base_props),
                    "source_file": rel,
                }
            )
            record_tool(
                {
                    "name": "transform_scale_by_apriltags",
                    "raw_name": "transform.scale_by_apriltags",
                    "category": "transform",
                    "description": "Start an AprilTag scene calibration job; read results with runtime.job_describe for apriltag.scan",
                    "required": ["constraints"],
                    "properties": {**base_props, **scale_extra},
                    "source_file": rel,
                }
            )

        # 4) Table-driven editor.* tools in src/app/mcp_editor_tools.cpp
        if rel == "src/app/mcp_editor_tools.cpp":
            vec_m = re.search(r"std::vector<Tool>\s+tools\s*\{", src)
            if vec_m:
                vend = find_matching(src, vec_m.end() - 1, "{", "}")
                entries = split_top_level(src[vec_m.end() : vend])
                waits_props = {
                    "wait_for_completion": {"type": "boolean"},
                    "wait_for_output": {"type": "boolean"},
                    "timeout_ms": {"type": "integer"},
                    "output_max_chars": {"type": "integer"},
                    "output_tail": {"type": "boolean"},
                }
                for ent in entries:
                    ent = ent.strip()
                    if not ent.startswith("{"):
                        continue
                    eend = find_matching(ent, 0, "{", "}")
                    fields = split_top_level(ent[1:eend])
                    if len(fields) < 4:
                        continue
                    short_name = unescape_cpp_string(fields[0])
                    desc = unescape_cpp_string(fields[1])
                    raw_props = fields[2].strip()
                    props = (
                        dict(waits_props)
                        if raw_props == "waits"
                        else parse_json_properties_block(raw_props)
                    )
                    if short_name == "run":
                        props["code"] = {"type": "string"}
                        props["show_console"] = {"type": "boolean"}
                    if short_name == "wait":
                        props["asset_revision"] = {"type": "integer"}
                    if short_name not in ("list_documents", "new_document"):
                        props["document_id"] = {"type": "string"}
                    req_raw = fields[3].strip()
                    req = (
                        [unescape_cpp_string(x) for x in split_top_level(req_raw[1:-1]) if '"' in x]
                        if req_raw.startswith("{")
                        else []
                    )
                    raw_name = f"editor.{short_name}"
                    record_tool(
                        {
                            "name": normalize_mcp_tool_name(raw_name),
                            "raw_name": raw_name,
                            "category": "editor",
                            "description": desc,
                            "required": req,
                            "properties": props,
                            "source_file": rel,
                        }
                    )

        # 5) Resources: register_resource(...) and register_resource_prefix(...)
        for rm in re.finditer(r"register_resource\s*\(", src):
            rend = find_matching(src, rm.end() - 1, "(", ")")
            if rend == -1:
                continue
            rbody = src[rm.end() : rend]
            uri_m = re.search(r'\.uri\s*=\s*"([^"]+)"', rbody)
            if not uri_m:
                continue
            uri = uri_m.group(1)
            rname_m = re.search(r'\.name\s*=\s*"([^"]+)"', rbody)
            rdesc_m = re.search(r'\.description\s*=\s*((?:"(?:[^"\\]|\\.)*"\s*)+)', rbody)
            mime_m = re.search(r'\.mime_type\s*=\s*"([^"]+)"', rbody)
            record_resource(
                {
                    "uri": uri,
                    "is_prefix": False,
                    "name": rname_m.group(1) if rname_m else "",
                    "description": unescape_cpp_string(rdesc_m.group(1)) if rdesc_m else "",
                    "mime_type": mime_m.group(1) if mime_m else "application/json",
                    "source_file": rel,
                }
            )

        for pm in re.finditer(r"register_resource_prefix\s*\(\s*\"([^\"]+)\"", src):
            prefix = pm.group(1)
            record_resource(
                {
                    "uri": prefix,
                    "is_prefix": True,
                    "name": prefix,
                    "description": f"Dynamic resource prefix {prefix}*",
                    "mime_type": "application/json",
                    "source_file": rel,
                }
            )

    # 6) Table-driven shader.* tools & resources from src/visualizer/shaders/shader_api.cpp
    shader_src = strip_cpp_comments(git_show(repo, tag, "src/visualizer/shaders/shader_api.cpp"))
    st_body = extract_function_body(shader_src, r"std::vector<ShaderTool>\s+shaderTools\s*\(")
    ret_m = re.search(r"return\s*\{", st_body)
    if ret_m:
        rend = find_matching(st_body, ret_m.end() - 1, "{", "}")
        for ent in split_top_level(st_body[ret_m.end() : rend]):
            ent = ent.strip()
            if not ent.startswith("{"):
                continue
            eend = find_matching(ent, 0, "{", "}")
            fields = split_top_level(ent[1:eend])
            if len(fields) < 4:
                continue
            short_name = unescape_cpp_string(fields[0])
            desc = unescape_cpp_string(fields[1])
            props = parse_json_properties_block(fields[2])
            req_raw = fields[3].strip()
            req = (
                [unescape_cpp_string(x) for x in split_top_level(req_raw[1:-1]) if '"' in x]
                if req_raw.startswith("{")
                else []
            )
            raw_name = f"shader.{short_name}"
            record_tool(
                {
                    "name": normalize_mcp_tool_name(raw_name),
                    "raw_name": raw_name,
                    "category": "shader",
                    "description": desc,
                    "required": req,
                    "properties": props,
                    "source_file": "src/visualizer/shaders/shader_api.cpp",
                }
            )

    # Shader static resources registered via loop in src/app/mcp_shader_tools.cpp
    for sres in ("catalog", "state"):
        record_resource(
            {
                "uri": f"lichtfeld://shaders/{sres}",
                "is_prefix": False,
                "name": f"Shaders {sres}",
                "description": "Copied shader service observation",
                "mime_type": "application/json",
                "source_file": "src/app/mcp_shader_tools.cpp",
            }
        )

    tools = sorted(tools_by_name.values(), key=lambda x: x["name"])
    resources = sorted(resources_by_uri.values(), key=lambda x: x["uri"])
    return {
        "version": EXPECTED_VERSION,
        "tag": tag,
        "normalization_rule": "Dots ('.') in raw tool names are normalized to underscores ('_') on the MCP wire.",
        "tool_count": len(tools),
        "resource_count": len(resources),
        "tools": tools,
        "resources": resources,
    }


# ---------------------------------------------------------------------------
# 3. Config & manifest schemas extraction (v0.5.5)
# ---------------------------------------------------------------------------


def infer_json_type(val: Any) -> str:
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, str):
        return "string"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    return "null"


def extract_config_schemas(
    repo: Path, tag: str, opt_props: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    # 3a. Optimization config (golden JSONs + optimization_properties.cpp)
    golden_files = [
        "tests/data/param_json_golden/mrnf.json",
        "tests/data/param_json_golden/mcmc.json",
        "tests/data/param_json_golden/igs_plus.json",
    ]
    opt_keys: dict[str, dict[str, Any]] = {}
    strategy_defaults: dict[str, dict[str, Any]] = {}
    for gf in golden_files:
        data = json.loads(git_show(repo, tag, gf))
        sname = Path(gf).stem
        strategy_defaults[sname] = data
        for k, v in data.items():
            if k not in opt_keys:
                opt_keys[k] = {
                    "type": infer_json_type(v),
                    "example_default": v,
                }
    for prop in opt_props.values():
        jk = prop["json_key"]
        entry = opt_keys.setdefault(jk, {"type": prop["type"]})
        if prop.get("description"):
            entry["description"] = prop["description"]
        if prop.get("choices"):
            entry["choices"] = prop["choices"]
        if prop.get("json_required"):
            entry["required"] = True

    leaked_cfg = [k for k in EXCLUDED_POST_055["config_keys"] if k in opt_keys]
    if leaked_cfg:
        raise RuntimeError(f"Post-0.5.5 config keys leaked into v0.5.5 schema: {leaked_cfg}")

    # 3b. Plugin pyproject.toml schema (from compat.py & manager.py)
    compat_src = git_show(repo, tag, "src/python/lfs_plugins/compat.py")
    compat_tree = ast.parse(compat_src)
    compat_consts: dict[str, Any] = {}
    for node in compat_tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in (
                "LICHTFELD_VERSION",
                "PLUGIN_API_VERSION",
                "SUPPORTED_PLUGIN_FEATURES",
                "DEFAULT_PLUGIN_API_SPEC",
                "DEFAULT_LICHTFELD_VERSION_SPEC",
            ):
                compat_consts[name] = ast.literal_eval(node.value)

    plugin_pyproject_schema = {
        "source_files": [
            "src/python/lfs_plugins/compat.py",
            "src/python/lfs_plugins/manager.py",
            "src/python/lfs_plugins/validator.py",
        ],
        "host_version": compat_consts["LICHTFELD_VERSION"],
        "plugin_api_version": compat_consts["PLUGIN_API_VERSION"],
        "supported_required_features": list(compat_consts["SUPPORTED_PLUGIN_FEATURES"]),
        "sections": {
            "project": {
                "required": ["name", "version", "description"],
                "optional": ["authors", "dependencies", "readme", "license", "requires-python"],
                "types": {
                    "name": "string",
                    "version": "string",
                    "description": "string",
                    "authors": "array",
                    "dependencies": "array",
                },
            },
            "tool.lichtfeld": {
                "required": ["hot_reload", "plugin_api", "lichtfeld_version", "required_features"],
                "optional": ["auto_start", "entry_point", "author", "display_name"],
                "types": {
                    "hot_reload": "boolean",
                    "plugin_api": "pep440_specifier",
                    "lichtfeld_version": "pep440_specifier",
                    "required_features": "array<string>",
                    "auto_start": "boolean",
                    "entry_point": "string",
                    "author": "string",
                    "display_name": "string",
                },
            },
        },
        "required_python_hooks": ["on_load", "on_unload"],
    }

    # 3c. batch-train --manifest JSON schema (from src/core/parameters.cpp)
    params_src = git_show(repo, tag, "src/core/parameters.cpp")
    top_keys_m = re.search(
        r'static\s+constexpr\s+std::string_view\s+keys\[\]\s*=\s*\{([^}]+)\}',
        params_src,
    )
    job_keys_m = re.search(
        r'static\s+constexpr\s+std::string_view\s+job_keys\[\]\s*=\s*\{([^}]+)\}',
        params_src,
    )
    batch_top_keys = (
        [unescape_cpp_string(x) for x in split_top_level(top_keys_m.group(1))]
        if top_keys_m
        else []
    )
    batch_job_keys = (
        [unescape_cpp_string(x) for x in split_top_level(job_keys_m.group(1))]
        if job_keys_m
        else []
    )
    batch_manifest_schema = {
        "source_file": "src/core/parameters.cpp",
        "root_types": ["object", "array"],
        "top_level_allowed_keys": batch_top_keys,
        "top_level_types": {
            "args": "array<string>",
            "jobs": "array<job>",
            "output_dir": "string",
            "summary_file": "string",
            "report_file": "string",
            "continue_on_failure": "boolean",
            "recursive": "boolean",
            "dry_run": "boolean",
            "timeout_minutes": "integer",
        },
        "job_required_keys": ["dataset"],
        "job_allowed_keys": batch_job_keys,
        "job_types": {
            "dataset": "string",
            "name": "string",
            "output": "string",
            "config": "string",
            "args": "array<string>",
        },
    }

    # 3d. Temporal 4DGS capture manifest JSON schema (from temporal_capture.hpp)
    temporal_schema = {
        "source_file": "src/training/components/temporal_capture.hpp",
        "formats": {
            "sequence_manifest": {
                "filename": "sequence.json",
                "required_keys": ["frames"],
                "min_frames": 2,
                "frame_variants": {
                    "exported_sequence": {
                        "required": ["frame", "seconds", "dataset"],
                        "types": {"frame": "integer", "seconds": "number", "dataset": "string"},
                    },
                    "capture_plan": {
                        "required": ["frame", "seconds", "capture", "ordinal"],
                        "types": {
                            "frame": "integer",
                            "seconds": "number",
                            "capture": "string",
                            "ordinal": "integer",
                        },
                    },
                },
                "invariants": [
                    "frames must contain at least 2 entries",
                    "frame numbers and seconds must be finite and strictly increasing",
                    "capture_plan ordinals must start at 0 and be consecutive",
                    "all frames in a manifest must use the same layout (either all 'dataset' or all 'capture')",
                ],
            },
            "synchronized_colmap_timestamps": {
                "filename": "frame_timestamps.json",
                "required_keys": ["logical_origin_timestamp_ns", "cameras"],
                "types": {
                    "logical_origin_timestamp_ns": "integer",
                    "cameras": "object<camera_folder, {timestamp_ns: array<integer>}>",
                },
                "invariants": [
                    "logical_origin_timestamp_ns >= 0",
                    "at least 2 cameras required",
                    "each camera must share the exact same sorted timestamp_ns array (>= 2 entries)",
                ],
            },
        },
    }

    # 3e. SLAM rig / camera calibration JSON schema (from src/slam/calibration.cpp)
    slam_cal_schema = {
        "source_file": "src/slam/calibration.cpp",
        "projection_models": ["PINHOLE", "OPENCV", "OPENCV_FISHEYE"],
        "single_camera": {
            "required_keys": ["width", "height", "fx", "fy", "cx", "cy"],
            "optional_keys": [
                "projection_model",
                "model",
                "k1",
                "k2",
                "k3",
                "k4",
                "p1",
                "p2",
                "distortion_coefficients_k1_k2_k3_k4",
                "principal_point_source",
            ],
        },
        "multi_camera_rig": {
            "sensor_array_keys": ["cameras", "sensors"],
            "optional_top_level_keys": ["single_lens"],
            "sensor_required_keys": ["width", "height", "fx", "fy", "cx", "cy"],
            "sensor_optional_keys": [
                "name",
                "video_stream_index",
                "active",
                "projection_model",
                "model",
                "k1",
                "k2",
                "k3",
                "k4",
                "p1",
                "p2",
                "distortion_coefficients_k1_k2_k3_k4",
                "principal_point_source",
                "T_sensor_from_rig",
                "T_rig_from_sensor",
                "R_sr",
                "t_sr",
                "sensor_origin_in_rig",
            ],
        },
    }

    # 3f. Theme v2 schema (from docs/static/examples/theme-family-v2.json)
    theme_template = json.loads(git_show(repo, tag, "docs/static/examples/theme-family-v2.json"))
    style_sections: dict[str, dict[str, str]] = {}
    for container in [
        theme_template.get("shared", {}),
        *(theme_template.get("variants", {}).values()),
    ]:
        if not isinstance(container, dict):
            continue
        for sec, val in container.items():
            if sec.startswith("_") or sec in ("id", "name", "label_key", "fallback", "order"):
                continue
            if isinstance(val, dict):
                sec_map = style_sections.setdefault(sec, {})
                for prop_k, prop_v in val.items():
                    if prop_k.startswith("_"):
                        continue
                    sec_map[prop_k] = infer_json_type(prop_v)

    theme_v2_schema = {
        "source_file": "docs/static/examples/theme-family-v2.json",
        "schema_version": 2,
        "top_level_required": ["schema_version", "id", "name", "variants"],
        "top_level_optional": ["shared"],
        "variant_names": ["dark", "light"],
        "variant_required": ["id", "name"],
        "variant_optional": ["label_key", "fallback", "order", *sorted(style_sections.keys())],
        "style_sections": {k: dict(sorted(v.items())) for k, v in sorted(style_sections.items())},
    }

    schemas = {
        "version": EXPECTED_VERSION,
        "tag": tag,
        "optimization_config": {
            "source_files": [*golden_files, "src/core/optimization_properties.cpp"],
            "strategies": ["mrnf", "mcmc", "igs+"],
            "allowed_keys": dict(sorted(opt_keys.items())),
            "key_count": len(opt_keys),
        },
        "plugin_pyproject": plugin_pyproject_schema,
        "batch_manifest": batch_manifest_schema,
        "temporal_capture_manifest": temporal_schema,
        "slam_calibration": slam_cal_schema,
        "theme_v2": theme_v2_schema,
    }
    return schemas, compat_consts


# ---------------------------------------------------------------------------
# 4. Python stubs extraction (lichtfeld + lfs_plugins)
# ---------------------------------------------------------------------------


def extract_lichtfeld_stubs(repo: Path, tag: str, dst_stubs_root: Path) -> list[str]:
    dst = dst_stubs_root / "lichtfeld"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    raw_tar = git_archive_bytes(repo, tag, "src/python/stubs/lichtfeld")
    prefix = "src/python/stubs/lichtfeld/"
    extracted: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            rel = member.name[len(prefix) :]
            out_path = dst / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            data = tf.extractfile(member).read()
            text = data.decode("utf-8")
            for sym in EXCLUDED_POST_055["python_symbols"]:
                if sym in text:
                    raise RuntimeError(
                        f"Post-0.5.5 Python symbol '{sym}' leaked into lichtfeld stub {rel}"
                    )
            out_path.write_text(text, encoding="utf-8")
            if rel.endswith(".pyi"):
                extracted.append(rel)
    extracted.sort()
    return extracted


def _stubify_func(node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
    """Replace function body with `...` while keeping signature, decorators, and docstring? (strip body cleanly)."""
    new_body: list[ast.stmt] = [ast.Expr(value=ast.Constant(value=...))]
    cls = ast.AsyncFunctionDef if isinstance(node, ast.AsyncFunctionDef) else ast.FunctionDef
    return cls(
        name=node.name,
        args=node.args,
        body=new_body,
        decorator_list=node.decorator_list,
        returns=node.returns,
        type_comment=node.type_comment,
        type_params=getattr(node, "type_params", []),
    )


def _stubify_class(node: ast.ClassDef) -> ast.ClassDef:
    new_body: list[ast.stmt] = []
    for stmt in node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            new_body.append(_stubify_func(stmt))
        elif isinstance(stmt, ast.ClassDef):
            new_body.append(_stubify_class(stmt))
        elif isinstance(stmt, ast.AnnAssign):
            new_body.append(
                ast.AnnAssign(
                    target=stmt.target,
                    annotation=stmt.annotation,
                    value=ast.Constant(value=...) if stmt.value is not None else None,
                    simple=stmt.simple,
                )
            )
        elif isinstance(stmt, ast.Assign):
            # Keep class attributes (Enum values, descriptor props, __slots__, etc.)
            # Replace complex non-literal RHS with `...` except simple literals/Property calls
            keep_rhs = isinstance(stmt.value, ast.Constant) or (
                isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Name)
                and stmt.value.func.id.endswith("Property")
            )
            new_body.append(
                ast.Assign(
                    targets=stmt.targets,
                    value=stmt.value if keep_rhs else ast.Constant(value=...),
                )
            )
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            new_body.append(stmt)
    if not new_body:
        new_body = [ast.Expr(value=ast.Constant(value=...))]
    return ast.ClassDef(
        name=node.name,
        bases=node.bases,
        keywords=node.keywords,
        body=new_body,
        decorator_list=node.decorator_list,
        type_params=getattr(node, "type_params", []),
    )


def _module_to_pyi(source: str, *, is_lfs_plugins_init: bool = False) -> str:
    tree = ast.parse(source)
    out_stmts: list[ast.stmt] = []
    has_any_import = False

    def collect_stmts(stmts: list[ast.stmt], out: list[ast.stmt]) -> None:
        nonlocal has_any_import
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                out.append(stmt)
                if isinstance(stmt, ast.ImportFrom) and stmt.module == "typing":
                    for alias in stmt.names:
                        if alias.name == "Any":
                            has_any_import = True
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if is_lfs_plugins_init and stmt.name == "__getattr__":
                    continue
                out.append(_stubify_func(stmt))
            elif isinstance(stmt, ast.ClassDef):
                out.append(_stubify_class(stmt))
            elif isinstance(stmt, ast.AnnAssign):
                out.append(
                    ast.AnnAssign(
                        target=stmt.target,
                        annotation=stmt.annotation,
                        value=ast.Constant(value=...) if stmt.value is not None else None,
                        simple=stmt.simple,
                    )
                )
            elif isinstance(stmt, ast.Assign):
                # Keep __all__ and simple typed/constant module globals
                if (
                    len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "__all__"
                ):
                    out.append(stmt)
                    continue
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    tname = stmt.targets[0].id
                    if tname.startswith("_") and tname != "_LAZY_EXPORTS":
                        continue
                    if is_lfs_plugins_init and tname == "_LAZY_EXPORTS":
                        # Materialize lazy re-exports as real imports for static typecheckers!
                        try:
                            lazy_map = ast.literal_eval(stmt.value)
                            for export_name, (mod_name, attr_name) in lazy_map.items():
                                out.append(
                                    ast.ImportFrom(
                                        module=mod_name,
                                        names=[
                                            ast.alias(
                                                name=attr_name,
                                                asname=None if attr_name == export_name else export_name,
                                            )
                                        ],
                                        level=1,
                                    )
                                )
                        except Exception:
                            pass
                        continue
                    if isinstance(stmt.value, (ast.Constant, ast.Tuple, ast.List, ast.Dict, ast.Set)):
                        try:
                            ast.literal_eval(stmt.value)
                            out.append(stmt)
                            continue
                        except Exception:
                            pass
                    # Keep simple attribute/name aliases (e.g. `Panel = _lf.ui.Panel`)
                    if isinstance(stmt.value, (ast.Name, ast.Attribute)):
                        out.append(stmt)
                        continue
                    out.append(
                        ast.AnnAssign(
                            target=ast.Name(id=tname, ctx=ast.Store()),
                            annotation=ast.Name(id="Any", ctx=ast.Load()),
                            value=None,
                            simple=1,
                        )
                    )
                    has_any_import = True
            elif isinstance(stmt, ast.Try):
                # Unwrap try/except import fallbacks (take the primary try body)
                collect_stmts(stmt.body, out)
            elif isinstance(stmt, ast.If):
                # Skip `if __name__ == "__main__":`, otherwise collect primary branch definitions/exports
                is_main_guard = (
                    isinstance(stmt.test, ast.Compare)
                    and isinstance(stmt.test.left, ast.Name)
                    and stmt.test.left.id == "__name__"
                )
                if not is_main_guard:
                    collect_stmts(stmt.body, out)

    collect_stmts(tree.body, out_stmts)

    # For lfs_plugins/__init__.pyi also expose lazy submodules for `from lfs_plugins import manager`
    if is_lfs_plugins_init:
        for mod in ("manager", "marketplace", "registry", "settings", "templates", "installer", "props", "tools", "types", "ui"):
            out_stmts.append(
                ast.ImportFrom(
                    module=None,
                    names=[ast.alias(name=mod, asname=mod)],
                    level=1,
                )
            )

    # Ensure `from typing import Any` is present if we introduced Any annotations
    header_imports: list[ast.stmt] = []
    future_stmts: list[ast.stmt] = []
    rest_stmts: list[ast.stmt] = []
    for s in out_stmts:
        if isinstance(s, ast.ImportFrom) and s.module == "__future__":
            future_stmts.append(s)
        else:
            rest_stmts.append(s)
    if has_any_import:
        already = any(
            isinstance(s, ast.ImportFrom)
            and s.module == "typing"
            and any(a.name == "Any" for a in s.names)
            for s in rest_stmts
        )
        if not already:
            header_imports.append(
                ast.ImportFrom(module="typing", names=[ast.alias(name="Any")], level=0)
            )

    stub_mod = ast.Module(body=[*future_stmts, *header_imports, *rest_stmts], type_ignores=[])
    ast.fix_missing_locations(stub_mod)
    text = ast.unparse(stub_mod) + "\n"
    # Verify generated stub parses cleanly
    ast.parse(text)
    return text


def extract_lfs_plugins_stubs(repo: Path, tag: str, dst_stubs_root: Path) -> list[str]:
    dst = dst_stubs_root / "lfs_plugins"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    raw_tar = git_archive_bytes(
        repo,
        tag,
        "src/python/lfs_plugins",
        "src/python/_lfs_path_io.py",
        "src/python/_lfs_panel_contract.py",
    )
    extracted: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".py"):
                continue
            src_text = tf.extractfile(member).read().decode("utf-8")
            if member.name.startswith("src/python/lfs_plugins/"):
                rel = member.name[len("src/python/lfs_plugins/") :]
                rel_pyi = rel[:-3] + ".pyi"
                out_path = dst / rel_pyi
                is_init = rel == "__init__.py"
                pyi_text = _module_to_pyi(src_text, is_lfs_plugins_init=is_init)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(pyi_text, encoding="utf-8")
                extracted.append(f"lfs_plugins/{rel_pyi}")
            elif member.name.startswith("src/python/_lfs_"):
                fname = Path(member.name).name[:-3] + ".pyi"
                out_path = dst_stubs_root / fname
                pyi_text = _module_to_pyi(src_text)
                out_path.write_text(pyi_text, encoding="utf-8")
                extracted.append(fname)

    (dst / "py.typed").write_text("", encoding="utf-8")
    extracted.sort()
    return extracted


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def _default_lfs_repo() -> Path:
    env_repo = os.environ.get("LFS_REPO")
    if env_repo:
        return Path(env_repo)
    script_dir = Path(__file__).resolve().parent
    candidates = [
        # Inside LichtFeld-Studio: docs/harness/scripts/extract-v055-manifests.py
        script_dir.parents[2] if len(script_dir.parents) >= 3 else Path("."),
        # Sibling checkout next to lichtfeld-studio-web
        script_dir.parents[2] / "gaussian-splatting-cuda" if len(script_dir.parents) >= 3 else Path("."),
        script_dir.parents[2] / "LichtFeld-Studio" if len(script_dir.parents) >= 3 else Path("."),
        Path.cwd(),
    ]
    for cand in candidates:
        if (cand / ".git").exists() and (cand / "src" / "core" / "argument_parser.cpp").is_file():
            return cand
    return Path(".")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract pinned LichtFeld Studio v0.5.5 manifests and stubs."
    )
    parser.add_argument(
        "--lfs-repo",
        type=Path,
        default=_default_lfs_repo(),
        help="Path to local LichtFeld Studio git repository (or set LFS_REPO)",
    )
    parser.add_argument(
        "--tag",
        default=EXPECTED_TAG,
        help="Git tag to extract strictly from (default: v0.5.5)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "v0.5.5",
        help="Output directory for manifests and stubs",
    )
    args = parser.parse_args()

    commit = verify_tag(args.lfs_repo, args.tag)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    opt_props = parse_optimization_properties(args.lfs_repo, args.tag)
    cli_manifest = extract_cli_manifest(args.lfs_repo, args.tag, opt_props)
    mcp_manifest = extract_mcp_manifest(args.lfs_repo, args.tag)
    config_schemas, compat_consts = extract_config_schemas(args.lfs_repo, args.tag, opt_props)

    stubs_root = out_dir / "stubs"
    stubs_root.mkdir(parents=True, exist_ok=True)
    lf_stubs = extract_lichtfeld_stubs(args.lfs_repo, args.tag, stubs_root)
    plugins_stubs = extract_lfs_plugins_stubs(args.lfs_repo, args.tag, stubs_root)

    manifest_meta = {
        "version": EXPECTED_VERSION,
        "tag": args.tag,
        "commit": commit,
        "commit_short": commit[:10],
        "source_repo": "MrNeRF/LichtFeld-Studio",
        "plugin_api_version": compat_consts["PLUGIN_API_VERSION"],
        "supported_plugin_features": list(compat_consts["SUPPORTED_PLUGIN_FEATURES"]),
        "excluded_post_055": EXCLUDED_POST_055,
        "counts": {
            "cli_top_level_flags": len(cli_manifest["top_level_flags"]),
            "cli_subcommands": len(cli_manifest["subcommands"]),
            "mcp_tools": mcp_manifest["tool_count"],
            "mcp_resources": mcp_manifest["resource_count"],
            "optimization_config_keys": config_schemas["optimization_config"]["key_count"],
            "lichtfeld_stub_files": len(lf_stubs),
            "lfs_plugins_stub_files": len(plugins_stubs),
        },
    }

    def write_json(path: Path, data: Any) -> None:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    write_json(out_dir / "manifest-meta.json", manifest_meta)
    write_json(out_dir / "cli-manifest.json", cli_manifest)
    write_json(out_dir / "mcp-manifest.json", mcp_manifest)
    write_json(out_dir / "config-schemas.json", config_schemas)

    print(json.dumps(manifest_meta["counts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
