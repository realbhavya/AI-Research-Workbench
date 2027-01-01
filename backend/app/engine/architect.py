import ast
import copy
import inspect
import json
import os
import shutil
import math
import re
import subprocess
import sys
import tempfile
import textwrap
import typing
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.engine import llm
from app.engine.runtime import (
    ModelSession,
    get_canonical_weight,
    get_layer_dims,
    get_model_device,
    get_module,
    is_inspectable_layer,
)
from app.engine.store import validate_name

# -------------------- Safety & AST Helpers --------------------

BLOCKED_IMPORTS = {
    "os", "sys", "subprocess", "shutil", "socket", "urllib", "http", "requests",
    "pathlib", "ctypes", "pickle", "marshal", "shelve", "multiprocessing",
    "threading", "signal", "pty", "resource", "gc", "inspect", "importlib",
    "tempfile", "glob", "io", "builtins",
}

BLOCKED_CALL_NAMES = {
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "globals", "locals", "vars", "delattr",
}

ALLOWED_IMPORT_ROOTS = {"math", "typing", "functools", "collections", "torch"}

# Attribute names that lead from torch to the filesystem, processes or other modules.
# ponytail: a denylist is a speed bump, not a sandbox. In-process Python cannot be confined;
# real isolation needs an OS-level sandbox. The origin check in main.py keeps websites out.
BLOCKED_ATTRS = BLOCKED_IMPORTS | {
    "hub", "load", "save", "ops", "classes", "library", "jit", "package", "distributed",
    "utils", "serialization", "open", "from_file", "tofile", "dump", "dumps", "memmap",
    "np", "codecs", "linecache", "warnings", "onnx", "export", "compiler", "profiler",
    "testing", "cpp",
}

_REAL_IMPORT = __import__


def _safe_import(
    name: str,
    globals: Optional[Dict[str, Any]] = None,
    locals: Optional[Dict[str, Any]] = None,
    fromlist: Tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise ImportError(f"Relative imports are disallowed in sandbox: '{name}'.")
    root = name.split(".")[0]
    if root in BLOCKED_IMPORTS or root not in ALLOWED_IMPORT_ROOTS:
        raise ImportError(
            f"Disallowed import '{name}'. Allowed: torch, math, typing, functools, collections."
        )
    return _REAL_IMPORT(name, globals, locals, fromlist, level)


ALLOWED_BUILTINS: Dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "isinstance": isinstance,
    "issubclass": issubclass, "len": len, "list": list, "max": max, "min": min,
    "object": object, "print": print, "range": range, "reversed": reversed,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "super": super, "tuple": tuple, "type": type, "zip": zip, "property": property,
    "ValueError": ValueError, "TypeError": TypeError, "RuntimeError": RuntimeError,
    "KeyError": KeyError, "IndexError": IndexError,
    "__build_class__": __build_class__, "__name__": "__workbench_sandbox__",
}

ARCH_BUILTINS: Dict[str, Any] = {
    **ALLOWED_BUILTINS,
    "__import__": _safe_import,
}

ALLOWED_SCRIPT_METHODS = {
    "edit_parameter",
    "edit_edge",
    "add_skip_connection",
    "remove_skip_connection",
    "set_link",
    "insert_layer",
    "remove_layer",
    "add_neurons",
    "set_block",
    "set_layout",
    "resize_model",
    "add_part",
    "set_part_strength",
    "remove_part",
    "widen_mlp",
    "change_fact",
    "teach",
    "apply_dormancy",
    "set_steering_vector",
    "remove_steering_vector",
    "clear_steering_vectors",
    "set_layer_precision",
    "clear_precision",
}


def _check_ast_safety(code: str, allow_class_defs: bool = True) -> Tuple[Optional[ast.Module], List[Dict[str, Any]]]:
    """Parses Python source and checks for syntax errors or disallowed imports/calls."""
    diagnostics: List[Dict[str, Any]] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        diagnostics.append({
            "line": int(exc.lineno or 1),
            "col": int(exc.offset or 1),
            "severity": "error",
            "kind": "syntax",
            "message": f"SyntaxError: {exc.msg}",
        })
        return None, diagnostics

    def _flag(node: ast.AST, message: str) -> None:
        diagnostics.append({
            "line": int(getattr(node, "lineno", 1)),
            "col": int(getattr(node, "col_offset", 0)) + 1,
            "severity": "error",
            "kind": "security",
            "message": message,
        })

    def _bad_path(dotted: str) -> bool:
        return any(part.startswith("_") or part in BLOCKED_ATTRS for part in dotted.split(".")[1:])

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORT_ROOTS or _bad_path(alias.name):
                    _flag(node, f"Disallowed import '{alias.name}'. Allowed: torch, math, typing, functools, collections.")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if (
                mod.split(".")[0] not in ALLOWED_IMPORT_ROOTS
                or _bad_path(mod)
                or any(a.name == "*" or a.name.startswith("_") or a.name in BLOCKED_ATTRS for a in node.names)
            ):
                _flag(node, f"Disallowed import from '{mod}'.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALL_NAMES:
                _flag(node, f"Disallowed call '{node.func.id}()'.")
        elif isinstance(node, ast.Name) and node.id.startswith("__") and node.id != "__name__":
            _flag(node, f"Disallowed name '{node.id}'.")
        elif isinstance(node, ast.Match):
            # match patterns read attributes without an Attribute node
            _flag(node, "'match' statements are not allowed.")
        elif isinstance(node, ast.Attribute):
            own = allow_class_defs and isinstance(node.value, ast.Name) and node.value.id == "self"
            if node.attr in ("__init__", "__repr__", "__call__"):
                pass
            elif node.attr.startswith("__") or (not own and (node.attr.startswith("_") or node.attr in BLOCKED_ATTRS)):
                _flag(node, f"Disallowed attribute '{node.attr}'.")
        if not allow_class_defs and isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            diagnostics.append({
                "line": int(getattr(node, "lineno", 1)),
                "col": int(getattr(node, "col_offset", 0)) + 1,
                "severity": "error",
                "kind": "syntax",
                "message": "Expected a single Python expression (no class/function defs).",
            })

    return tree, diagnostics


def _extract_layer_lines(code: str, model: nn.Module) -> Dict[str, Dict[str, Any]]:
    """Maps module layer names -> line ranges inside the Python source."""
    mapping: Dict[str, Dict[str, Any]] = {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return mapping

    layer_info: Dict[str, Dict[str, Any]] = {}
    for name, mod in model.named_modules():
        if name and is_inspectable_layer(mod):
            in_d, out_d = get_layer_dims(mod)
            layer_info[name] = {
                "type": mod.__class__.__name__,
                "shape": [out_d, in_d],
            }

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if (
                    isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "self"
                ):
                    attr = tgt.attr
                    if attr in layer_info or any(k.startswith(f"{attr}.") for k in layer_info):
                        info = layer_info.get(attr, {"type": "Module", "shape": None})
                        mapping[attr] = {
                            "start_line": int(node.lineno),
                            "end_line": int(getattr(node, "end_lineno", node.lineno)),
                            "type": info["type"],
                            "shape": info["shape"],
                            "forward_lines": [],
                        }
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "self"
            ):
                attr = node.func.attr
                if attr in mapping:
                    mapping[attr].setdefault("forward_lines", []).append(int(node.lineno))

    return mapping


def _build_clean_sequential_source(session: ModelSession, class_name: Optional[str] = None) -> str:
    """Synthesizes clean editable nn.Module source reflecting active layer dims (incl. slices)."""
    cname = class_name or re.sub(r"[^a-zA-Z0-9_]", "", session.active_model.__class__.__name__) or "EditedModel"
    lines = [
        "import torch",
        "import torch.nn as nn",
        "import torch.nn.functional as F",
        "",
        "",
        f"class {cname}(nn.Module):",
        f'    """Active white-box architecture for {session.model_id} ({session.model_key})."""',
        "",
        "    def __init__(self) -> None:",
        "        super().__init__()",
    ]
    children = list(session.active_model.named_children())
    if children and all("." not in n for n in session.layer_names):
        for name, mod in children:
            if isinstance(mod, nn.Linear):
                bias_flag = mod.bias is not None
                lines.append(f"        self.{name} = nn.Linear({mod.in_features}, {mod.out_features}, bias={bias_flag})")
            elif isinstance(mod, nn.Tanh):
                lines.append(f"        self.{name} = nn.Tanh()")
            elif isinstance(mod, nn.GELU):
                lines.append(f"        self.{name} = nn.GELU()")
            elif isinstance(mod, nn.ReLU):
                lines.append(f"        self.{name} = nn.ReLU()")
            elif isinstance(mod, nn.SiLU):
                lines.append(f"        self.{name} = nn.SiLU()")
            elif isinstance(mod, nn.Sigmoid):
                lines.append(f"        self.{name} = nn.Sigmoid()")
            elif isinstance(mod, nn.LayerNorm):
                lines.append(f"        self.{name} = nn.LayerNorm({list(mod.normalized_shape)})")
            elif isinstance(mod, nn.Dropout):
                lines.append(f"        self.{name} = nn.Dropout(p={mod.p})")
            else:
                lines.append(f"        # Unsupported child module: self.{name} = {mod.__class__.__name__}(...)")
        lines.append("")
        lines.append("    def forward(self, x: torch.Tensor) -> torch.Tensor:")
        for name, _ in children:
            lines.append(f"        x = self.{name}(x)")
        lines.append("        return x")
        return "\n".join(lines) + "\n"

    lines.append(f"        # Structured summary ({len(session.layer_names)} inspectable layers).")
    lines.append("        # Note: Full nn.Module live rewiring is supported on flat/toy models.")
    lines.append("        # For Hugging Face checkpoints, use Surgery Script, Precision, Skip, and Export.")
    for lname in session.layer_names[:48]:
        mod = get_module(session.active_model, lname)
        in_d, out_d = get_layer_dims(mod)
        lines.append(f"        # {lname}: {mod.__class__.__name__}({in_d} -> {out_d})")
    if len(session.layer_names) > 48:
        lines.append(f"        # ... ({len(session.layer_names) - 48} more layers)")
    lines.append("")
    lines.append("    def forward(self, x: torch.Tensor) -> torch.Tensor:")
    lines.append("        return x")
    return "\n".join(lines) + "\n"


def _is_editable_full_module(session: ModelSession) -> bool:
    return session.meta.get("task") in ("binary_classification", "multiclass_classification") or (
        bool(session.layer_names) and all("." not in n for n in session.layer_names)
    )


def _trace_fx_or_fallback(session: ModelSession) -> Tuple[List[Dict[str, Any]], str, Optional[str]]:
    """Attempts torch.fx symbolic tracing with graceful AST/module fallback."""
    try:
        gm = torch.fx.symbolic_trace(session.active_model)
        nodes = []
        for n in gm.graph.nodes:
            args_repr = []
            for a in n.args:
                args_repr.append(a.name if isinstance(a, torch.fx.Node) else repr(a))
            nodes.append({
                "name": n.name,
                "op": n.op,
                "target": str(n.target),
                "args": args_repr[:6],
            })
        return nodes, "torch.fx", None
    except Exception as exc:
        nodes = []
        for i, lname in enumerate(session.layer_names):
            mod = get_module(session.active_model, lname)
            in_d, out_d = get_layer_dims(mod)
            nodes.append({
                "name": lname,
                "op": "call_module",
                "target": f"{mod.__class__.__name__}({in_d}->{out_d})",
                "args": [session.layer_names[i - 1]] if i > 0 else ["x"],
            })
        return (
            nodes,
            "ast_module_fallback",
            f"torch.fx symbolic_trace fell back to module DAG ({type(exc).__name__}: {str(exc)[:140]})",
        )


def _build_sample_input(session: ModelSession, batch: int = 1) -> Tuple[torch.Tensor, str]:
    """Returns (cpu_sample_input, dtype_str) for dry-run and finite checks."""
    if session.meta.get("eval_inputs") is not None:
        ev = session.meta["eval_inputs"]
        return ev[:batch].detach().cpu().float(), "float32"
    if session.tokenizer is not None:
        prompt = session.meta.get("default_prompt") or "Hello world"
        ids = session.tokenizer(prompt, return_tensors="pt")["input_ids"][:batch, :8].cpu()
        return ids, "long"
    in_dim = int(session.meta.get("input_dim", 2))
    return torch.zeros((batch, in_dim), dtype=torch.float32), "float32"


def _extract_arch_summary(model: nn.Module) -> Dict[str, Dict[str, Any]]:
    summary: Dict[str, Dict[str, Any]] = {}
    for name, mod in model.named_modules():
        if name and is_inspectable_layer(mod):
            in_d, out_d = get_layer_dims(mod)
            summary[name] = {
                "type": mod.__class__.__name__,
                "in_features": in_d,
                "out_features": out_d,
                "shape": [out_d, in_d],
                "has_bias": getattr(mod, "bias", None) is not None,
            }
    return summary


def _compute_arch_diff(
    old_layers: Dict[str, Dict[str, Any]],
    new_layers: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    diff: List[Dict[str, Any]] = []
    seen = list(dict.fromkeys(list(old_layers.keys()) + list(new_layers.keys())))
    for name in seen:
        old = old_layers.get(name)
        new = new_layers.get(name)
        if old is None and new is not None:
            diff.append({
                "layer": name,
                "status": "added",
                "type": new["type"],
                "old_shape": None,
                "new_shape": new["shape"],
            })
        elif old is not None and new is None:
            diff.append({
                "layer": name,
                "status": "removed",
                "type": old["type"],
                "old_shape": old["shape"],
                "new_shape": None,
            })
        elif old is not None and new is not None:
            if old["shape"] != new["shape"] or old["type"] != new["type"]:
                diff.append({
                    "layer": name,
                    "status": "shape_changed",
                    "type": new["type"],
                    "old_shape": old["shape"],
                    "new_shape": new["shape"],
                })
            else:
                diff.append({
                    "layer": name,
                    "status": "unchanged",
                    "type": new["type"],
                    "old_shape": old["shape"],
                    "new_shape": new["shape"],
                })
    return diff


def _detect_class_name(code: str) -> Optional[str]:
    try:
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                return node.name
    except SyntaxError:
        pass
    return None


# -------------------- Public API: Source & FX View --------------------

def get_architecture_code(session: ModelSession) -> Dict[str, Any]:
    editable = _is_editable_full_module(session)
    if session.arch_source:
        code = session.arch_source
        class_name = _detect_class_name(code) or session.active_model.__class__.__name__
    elif editable and not session.slices:
        try:
            src = textwrap.dedent(inspect.getsource(session.active_model.__class__))
            code = "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n\n" + src
            class_name = session.active_model.__class__.__name__
        except OSError:
            code = _build_clean_sequential_source(session)
            class_name = session.active_model.__class__.__name__
    else:
        code = _build_clean_sequential_source(session)
        class_name = session.active_model.__class__.__name__

    layer_lines = _extract_layer_lines(code, session.active_model)
    fx_nodes, trace_mode, trace_warning = _trace_fx_or_fallback(session)
    sample_x, _ = _build_sample_input(session, batch=1)
    in_shape = list(sample_x.shape)
    out_shape: Optional[List[int]] = None
    try:
        dev = get_model_device(session.active_model)
        with torch.no_grad():
            y = session.active_model(sample_x.to(dev))
            yt = y.logits if hasattr(y, "logits") else (y[0] if isinstance(y, tuple) else y)
            out_shape = list(yt.shape)
    except Exception:
        out_shape = None

    return {
        "model_id": session.model_id,
        "class_name": class_name,
        "editable_full_module": editable,
        "code": code,
        "layer_lines": layer_lines,
        "fx_nodes": fx_nodes,
        "trace_mode": trace_mode,
        "trace_warning": trace_warning,
        "input_shape": in_shape,
        "output_shape": out_shape,
        "precision_map": dict(session.precision_map),
        "history_count": len(session.arch_history),
        "arch_modified": session.arch_source is not None,
    }


# -------------------- Subprocess Meta Dry-Run Validator --------------------

_DRY_RUN_WORKER = "\n".join([
    "import json, math, sys, traceback, typing, collections, functools",
    "import torch",
    "import torch.nn as nn",
    "import torch.nn.functional as F",
    "ALLOWED_IMPORT_ROOTS = {'math', 'typing', 'functools', 'collections', 'torch'}",
    "_REAL_IMPORT = __import__",
    "def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):",
    "    if level != 0:",
    "        raise ImportError('Relative imports are disallowed in sandbox: ' + str(name))",
    "    root = name.split('.')[0]",
    "    if root not in ALLOWED_IMPORT_ROOTS:",
    "        raise ImportError('Disallowed import: ' + str(name))",
    "    return _REAL_IMPORT(name, globals, locals, fromlist, level)",
    "ALLOWED_BUILTINS = {",
    "    'abs': abs, 'all': all, 'any': any, 'bool': bool, 'dict': dict,",
    "    'enumerate': enumerate, 'float': float, 'int': int, 'isinstance': isinstance,",
    "    'issubclass': issubclass, 'len': len, 'list': list, 'max': max, 'min': min,",
    "    'object': object, 'print': lambda *a, **k: None, 'range': range,",
    "    'reversed': reversed, 'round': round, 'set': set, 'sorted': sorted,",
    "    'str': str, 'sum': sum, 'super': super, 'tuple': tuple, 'type': type,",
    "    'zip': zip, 'property': property,",
    "    'ValueError': ValueError, 'TypeError': TypeError, 'RuntimeError': RuntimeError,",
    "    'KeyError': KeyError, 'IndexError': IndexError,",
    "    '__build_class__': __build_class__, '__name__': '__workbench_sandbox__', '__import__': _safe_import,",
    "}",
    "payload = json.loads(sys.stdin.read())",
    "code = payload['code']",
    "input_shape = payload['input_shape']",
    "input_dtype = payload['input_dtype']",
    "preferred_cls = payload.get('class_name')",
    "verify_real = bool(payload.get('verify_real', False))",
    "ns = {'__builtins__': ALLOWED_BUILTINS, 'torch': torch, 'nn': nn, 'F': F, 'math': math, 'typing': typing, 'collections': collections, 'functools': functools}",
    "for attr in ('Any', 'Dict', 'List', 'Optional', 'Tuple', 'Union'):",
    "    ns[attr] = getattr(typing, attr)",
    "try:",
    "    exec(compile(code, '<architecture.py>', 'exec'), ns, ns)",
    "    candidates = [(k, v) for k, v in ns.items() if isinstance(v, type) and issubclass(v, nn.Module) and v is not nn.Module]",
    "    if not candidates:",
    "        raise ValueError('No nn.Module subclass found in code.')",
    "    chosen_name, cls = next(((k, v) for k, v in candidates if preferred_cls and k == preferred_cls), candidates[-1])",
    "    dry_mode = 'meta'",
    "    dt = torch.long if input_dtype == 'long' else torch.float32",
    "    try:",
    "        with torch.device('meta'):",
    "            model = cls()",
    "        x = torch.empty(tuple(input_shape), dtype=dt, device='meta')",
    "        with torch.no_grad():",
    "            y = model(x)",
    "        yt = y[0] if isinstance(y, tuple) else y",
    "        out_shape = list(yt.shape)",
    "    except Exception:",
    "        dry_mode = 'cpu_fallback'",
    "        model = cls()",
    "        x = torch.zeros(tuple(input_shape), dtype=dt)",
    "        with torch.no_grad():",
    "            y = model(x)",
    "        yt = y[0] if isinstance(y, tuple) else y",
    "        out_shape = list(yt.shape)",
    "    layers, params, total_params = {}, {}, 0",
    "    for name, mod in model.named_modules():",
    "        if name and isinstance(mod, nn.Linear):",
    "            layers[name] = {'type': 'Linear', 'in_features': int(mod.in_features), 'out_features': int(mod.out_features), 'shape': [int(mod.out_features), int(mod.in_features)], 'has_bias': mod.bias is not None}",
    "    for pname, p in model.named_parameters():",
    "        params[pname] = list(p.shape)",
    "        total_params += int(p.numel())",
    "    all_finite = None",
    "    if verify_real:",
    "        rmodel = cls().eval()",
    "        rx = torch.zeros(tuple(input_shape), dtype=dt) if dt == torch.long else torch.ones(tuple(input_shape), dtype=dt) * 0.5",
    "        with torch.no_grad():",
    "            ry = rmodel(rx)",
    "        ryt = ry[0] if isinstance(ry, tuple) else ry",
    "        all_finite = bool(torch.isfinite(ryt).all().item())",
    "    result = {'ok': True, 'class_name': chosen_name, 'dry_run_mode': dry_mode, 'input_shape': input_shape, 'output_shape': out_shape, 'layers': layers, 'params': params, 'total_params': total_params, 'all_finite': all_finite}",
    "except Exception as exc:",
    "    tb = traceback.extract_tb(exc.__traceback__)",
    "    line = 1",
    "    for frame in reversed(tb):",
    "        if frame.filename == '<architecture.py>':",
    "            line = int(frame.lineno)",
    "            break",
    "    result = {'ok': False, 'error_type': type(exc).__name__, 'message': str(exc), 'line': line}",
    "print('__WB_JSON__' + json.dumps(result))",
])


def _run_dry_subprocess(
    code: str,
    input_shape: List[int],
    input_dtype: str,
    class_name: Optional[str],
    verify_real: bool = False,
    timeout_s: float = 30.0,
) -> Dict[str, Any]:
    payload = json.dumps({
        "code": code,
        "input_shape": input_shape,
        "input_dtype": input_dtype,
        "class_name": class_name,
        "verify_real": verify_real,
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _DRY_RUN_WORKER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error_type": "TimeoutError",
            "message": f"Sandboxed execution timed out after {timeout_s:.1f}s (possible infinite loop).",
            "line": 1,
        }

    marker = "__WB_JSON__"
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    return {
        "ok": False,
        "error_type": "SubprocessError",
        "message": (proc.stderr or proc.stdout or "Worker crashed without output.")[-400:],
        "line": 1,
    }


def _plan_weight_transfer(
    old_params: Dict[str, List[int]],
    new_params: Dict[str, List[int]],
    transfer_policy: str,
    init_new: str,
) -> List[Dict[str, Any]]:
    plan = []
    for pname, nshape in new_params.items():
        if pname not in old_params:
            plan.append({
                "param": pname,
                "old_shape": None,
                "new_shape": nshape,
                "rule": init_new,
                "reason": "New parameter (zero/identity init to avoid random noise).",
            })
        elif old_params[pname] == nshape:
            plan.append({
                "param": pname,
                "old_shape": old_params[pname],
                "new_shape": nshape,
                "rule": "preserve",
                "reason": "Exact name & shape match.",
            })
        else:
            plan.append({
                "param": pname,
                "old_shape": old_params[pname],
                "new_shape": nshape,
                "rule": transfer_policy,
                "reason": f"Resized tensor {old_params[pname]} -> {nshape} via {transfer_policy}.",
            })
    return plan


def dry_run_validate(
    session: ModelSession,
    code: str,
    transfer_policy: str = "net2net",
    init_new: str = "zero_init",
    timeout_s: float = 30.0,
    verify_real: bool = False,
) -> Dict[str, Any]:
    if transfer_policy not in ("net2net", "slice", "zero_pad"):
        raise ValueError("transfer_policy must be 'net2net', 'slice', or 'zero_pad'.")
    if init_new not in ("zero_init", "identity_if_square", "keep_init"):
        raise ValueError("init_new must be 'zero_init', 'identity_if_square', or 'keep_init'.")

    _, diagnostics = _check_ast_safety(code, allow_class_defs=True)
    if diagnostics:
        return {
            "valid": False,
            "dry_run_mode": "ast",
            "diagnostics": diagnostics,
            "architecture_diff": [],
            "transfer_plan": [],
            "class_name": _detect_class_name(code),
            "output_shape": None,
        }

    sample_x, dtype_str = _build_sample_input(session, batch=1)
    class_name = _detect_class_name(code)
    res = _run_dry_subprocess(
        code=code,
        input_shape=list(sample_x.shape),
        input_dtype=dtype_str,
        class_name=class_name,
        verify_real=verify_real,
        timeout_s=timeout_s,
    )
    if not res.get("ok"):
        return {
            "valid": False,
            "dry_run_mode": "meta",
            "diagnostics": [{
                "line": int(res.get("line", 1)),
                "col": 1,
                "severity": "error",
                "kind": res.get("error_type", "RuntimeError"),
                "message": f"{res.get('error_type', 'Error')}: {res.get('message', 'Validation failed')}",
            }],
            "architecture_diff": [],
            "transfer_plan": [],
            "class_name": class_name,
            "output_shape": None,
        }

    old_layers = _extract_arch_summary(session.active_model)
    new_layers = res["layers"]
    arch_diff = _compute_arch_diff(old_layers, new_layers)
    old_params = {k: list(v.shape) for k, v in session.active_model.named_parameters()}
    new_params = res["params"]
    transfer_plan = _plan_weight_transfer(old_params, new_params, transfer_policy, init_new)

    old_out_shape = None
    try:
        dev = get_model_device(session.active_model)
        with torch.no_grad():
            oy = session.active_model(sample_x.to(dev))
            oyt = oy.logits if hasattr(oy, "logits") else (oy[0] if isinstance(oy, tuple) else oy)
            old_out_shape = list(oyt.shape)
    except Exception:
        pass

    warnings = []
    if old_out_shape is not None and res["output_shape"] != old_out_shape:
        warnings.append({
            "line": 1,
            "col": 1,
            "severity": "warning",
            "kind": "output_shape",
            "message": f"Output shape changed from {old_out_shape} to {res['output_shape']}. Eval diff may require matching target dims.",
        })

    if verify_real and res.get("all_finite") is False:
        return {
            "valid": False,
            "dry_run_mode": res["dry_run_mode"],
            "diagnostics": [{
                "line": 1,
                "col": 1,
                "severity": "error",
                "kind": "NonFiniteError",
                "message": "Forward pass produced NaN or Inf values.",
            }],
            "architecture_diff": arch_diff,
            "transfer_plan": transfer_plan,
            "class_name": res["class_name"],
            "output_shape": res["output_shape"],
        }

    return {
        "valid": True,
        "dry_run_mode": res["dry_run_mode"],
        "diagnostics": warnings,
        "class_name": res["class_name"],
        "input_shape": res["input_shape"],
        "output_shape": res["output_shape"],
        "old_output_shape": old_out_shape,
        "total_params": res["total_params"],
        "architecture_diff": arch_diff,
        "transfer_plan": transfer_plan,
        "all_finite": res.get("all_finite"),
    }


# -------------------- Smart Weight-Transfer Engine --------------------

def _smart_transfer_weights(
    old_model: nn.Module,
    new_model: nn.Module,
    transfer_policy: str = "net2net",
    init_new: str = "zero_init",
) -> List[Dict[str, Any]]:
    """Transfers weights using preserve / Net2Net / slice / zero_pad / zero_init."""
    old_params = dict(old_model.named_parameters())
    old_layer_order = [n for n, m in old_model.named_modules() if n and is_inspectable_layer(m)]
    new_layer_order = [n for n, m in new_model.named_modules() if n and is_inspectable_layer(m)]

    widened_out_ratios: Dict[str, Tuple[int, int]] = {}
    for lname in new_layer_order:
        if lname in old_layer_order:
            old_m = get_module(old_model, lname)
            new_m = get_module(new_model, lname)
            if isinstance(old_m, nn.Linear) and isinstance(new_m, nn.Linear):
                if new_m.out_features > old_m.out_features:
                    widened_out_ratios[lname] = (old_m.out_features, new_m.out_features)

    pred_map: Dict[str, str] = {}
    for i in range(1, len(new_layer_order)):
        pred_map[new_layer_order[i]] = new_layer_order[i - 1]

    log: List[Dict[str, Any]] = []
    with torch.no_grad():
        for pname, new_p in new_model.named_parameters():
            new_shape = list(new_p.shape)
            if pname not in old_params:
                if init_new == "zero_init":
                    new_p.zero_()
                elif init_new == "identity_if_square" and new_p.ndim == 2 and new_p.shape[0] == new_p.shape[1]:
                    nn.init.eye_(new_p)
                elif init_new == "identity_if_square" and new_p.ndim == 1:
                    new_p.zero_()
                log.append({
                    "param": pname,
                    "old_shape": None,
                    "new_shape": new_shape,
                    "rule": init_new,
                })
                continue

            old_t = old_params[pname].detach().cpu().to(dtype=new_p.dtype)
            old_shape = list(old_t.shape)
            if old_shape == new_shape:
                new_p.copy_(old_t.to(new_p.device))
                log.append({
                    "param": pname,
                    "old_shape": old_shape,
                    "new_shape": new_shape,
                    "rule": "preserve",
                })
                continue

            if new_p.ndim == 1 and old_t.ndim == 1:
                n_old, n_new = old_t.shape[0], new_p.shape[0]
                out = torch.zeros_like(new_p, device="cpu")
                if n_new <= n_old:
                    out.copy_(old_t[:n_new])
                elif transfer_policy == "net2net":
                    idx = torch.arange(n_new) % n_old
                    out.copy_(old_t[idx])
                else:
                    out[:n_old].copy_(old_t)
                new_p.copy_(out.to(new_p.device))
                log.append({
                    "param": pname,
                    "old_shape": old_shape,
                    "new_shape": new_shape,
                    "rule": transfer_policy,
                })
                continue

            if new_p.ndim == 2 and old_t.ndim == 2:
                o_old, i_old = old_t.shape
                o_new, i_new = new_p.shape
                out = torch.zeros((o_new, i_new), dtype=new_p.dtype)
                if transfer_policy in ("slice", "zero_pad"):
                    mo = min(o_old, o_new)
                    mi = min(i_old, i_new)
                    out[:mo, :mi].copy_(old_t[:mo, :mi])
                else:
                    lname = pname.rsplit(".", 1)[0] if "." in pname else ""
                    pred_name = pred_map.get(lname)
                    row_src = [r % o_old for r in range(o_new)] if o_new > o_old else list(range(o_new))
                    if i_new > i_old and pred_name in widened_out_ratios and widened_out_ratios[pred_name] == (i_old, i_new):
                        col_src = [c % i_old for c in range(i_new)]
                        counts: Dict[int, int] = {}
                        for s in col_src:
                            counts[s] = counts.get(s, 0) + 1
                        for r_i, s_r in enumerate(row_src):
                            for c_i, s_c in enumerate(col_src):
                                out[r_i, c_i] = old_t[s_r, s_c] / float(counts[s_c])
                    elif i_new > i_old:
                        for r_i, s_r in enumerate(row_src):
                            out[r_i, :i_old].copy_(old_t[s_r, :])
                    else:
                        for r_i, s_r in enumerate(row_src):
                            out[r_i, :].copy_(old_t[s_r, :i_new])
                new_p.copy_(out.to(new_p.device))
                log.append({
                    "param": pname,
                    "old_shape": old_shape,
                    "new_shape": new_shape,
                    "rule": transfer_policy,
                })
                continue

            slices = tuple(slice(0, min(a, b)) for a, b in zip(old_t.shape, new_p.shape))
            out = torch.zeros_like(new_p, device="cpu")
            out[slices].copy_(old_t[slices])
            new_p.copy_(out.to(new_p.device))
            log.append({
                "param": pname,
                "old_shape": old_shape,
                "new_shape": new_shape,
                "rule": "overlap_pad",
            })

    return log


def _snapshot_session_state(session: ModelSession) -> Dict[str, Any]:
    session._clear_hooks()
    # Quantized models share base_model/active_model and only undo hooks/metadata/LoRA parts.
    model_copy = None if session.is_quantized else copy.deepcopy(session.active_model).to("cpu")
    session._install_hooks()
    return {
        "active_model": model_copy,
        "current_branch": session.current_branch,
        "layer_names": list(session.layer_names),
        "paired_next": copy.deepcopy(session.paired_next),
        "orig_out_map": copy.deepcopy(session.orig_out_map),
        "orig_in_map": copy.deepcopy(session.orig_in_map),
        "soft_masks": {k: v.clone() for k, v in session.soft_masks.items()},
        "dormancy_meta": copy.deepcopy(session.dormancy_meta),
        "edge_soft_mutes": copy.deepcopy(session.edge_soft_mutes),
        "extra_connections": copy.deepcopy(session.extra_connections),
        "extra_conn_weights": {k: v.clone() for k, v in session.extra_conn_weights.items()},
        "slices": copy.deepcopy(session.slices),
        "links": copy.deepcopy(session.links),
        "inserts": copy.deepcopy(session.inserts),
        "blocks": copy.deepcopy(session.blocks),
        "additions": copy.deepcopy(session.additions),
        "parts": dict(session.parts),
        "steering_vectors": {
            k: {
                "vector": v["vector"].clone(),
                "alpha": float(v["alpha"]),
                "label": str(v["label"]),
                "mode": str(v.get("mode", "add")),
            }
            for k, v in session.steering_vectors.items()
        },
        "precision_map": dict(session.precision_map),
        "_fp32_weight_backups": {k: v.clone() for k, v in session._fp32_weight_backups.items()},
        "arch_source": session.arch_source,
        "script_lines": list(session.script_lines),
    }


def _restore_session_state(session: ModelSession, snap: Dict[str, Any]) -> None:
    session._clear_hooks()
    # every caller drops the snapshot afterwards, so use it directly: a copy would double the memory
    if snap["active_model"] is not None:
        session.active_model = snap["active_model"].to(session.device).eval()
    session.layer_names = list(snap["layer_names"])
    session.paired_next = copy.deepcopy(snap["paired_next"])
    session.orig_out_map = copy.deepcopy(snap["orig_out_map"])
    session.orig_in_map = copy.deepcopy(snap["orig_in_map"])
    session.soft_masks = {k: v.clone() for k, v in snap["soft_masks"].items()}
    session.dormancy_meta = copy.deepcopy(snap["dormancy_meta"])
    session.edge_soft_mutes = copy.deepcopy(snap["edge_soft_mutes"])
    session.extra_connections = copy.deepcopy(snap["extra_connections"])
    session.extra_conn_weights = {k: v.clone() for k, v in snap["extra_conn_weights"].items()}
    session.slices = copy.deepcopy(snap["slices"])
    session.links = copy.deepcopy(snap["links"])
    session.inserts = copy.deepcopy(snap["inserts"])
    session.blocks = copy.deepcopy(snap["blocks"])
    session.additions = copy.deepcopy(snap["additions"])
    session.parts = dict(snap["parts"])
    session.steering_vectors = {
        k: {
            "vector": v["vector"].clone(),
            "alpha": float(v["alpha"]),
            "label": str(v["label"]),
            "mode": str(v.get("mode", "add")),
        }
        for k, v in snap["steering_vectors"].items()
    }
    session.precision_map = dict(snap["precision_map"])
    session._fp32_weight_backups = {k: v.clone() for k, v in snap["_fp32_weight_backups"].items()}
    session.arch_source = snap["arch_source"]
    session.current_branch = snap["current_branch"]
    session.script_lines = list(snap["script_lines"])
    session._install_hooks()


def _sandbox_namespace() -> Dict[str, Any]:
    import collections, functools
    ns: Dict[str, Any] = {
        "__builtins__": ARCH_BUILTINS,
        "torch": torch,
        "nn": nn,
        "F": F,
        "math": math,
        "typing": typing,
        "collections": collections,
        "functools": functools,
    }
    for attr in ("Any", "Dict", "List", "Optional", "Tuple", "Union"):
        ns[attr] = getattr(typing, attr)
    return ns


def part_from_code(spec: Dict[str, Any], width: int) -> nn.Module:
    """A part written by the user: `class Part(nn.Module)`, built with the model's width.
    Same restrictions as the Code tab."""
    code = spec["code"]
    _, diags = _check_ast_safety(code, allow_class_defs=True)
    if diags:
        raise ValueError(f"Line {diags[0]['line']}: {diags[0]['message']}")
    ns = _sandbox_namespace()
    try:
        exec(compile(code, "<part.py>", "exec"), ns, ns)
        cls = ns.get("Part")
        if not (isinstance(cls, type) and issubclass(cls, nn.Module)):
            raise ValueError("Name your class Part and base it on nn.Module.")
        return cls(width)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Your code failed: {type(exc).__name__}: {exc}")


llm.load_code = part_from_code


def instantiate_model_from_source(code: str, class_name: Optional[str] = None) -> nn.Module:
    """Instantiates an AST-checked nn.Module subclass inside a restricted namespace."""
    _, diags = _check_ast_safety(code, allow_class_defs=True)
    if diags:
        raise ValueError(diags[0]["message"])
    ns = _sandbox_namespace()
    exec(compile(code, "<architecture.py>", "exec"), ns, ns)
    candidates = [
        (k, v) for k, v in ns.items()
        if isinstance(v, type) and issubclass(v, nn.Module) and v is not nn.Module
    ]
    if not candidates:
        raise ValueError("No nn.Module subclass found in code.")
    _, cls = next(
        ((k, v) for k, v in candidates if class_name and k == class_name),
        candidates[-1],
    )
    return cls()


def apply_architecture_code(
    session: ModelSession,
    code: str,
    transfer_policy: str = "net2net",
    init_new: str = "zero_init",
    timeout_s: float = 30.0,
) -> Dict[str, Any]:
    """Validates in isolated subprocess, applies smart weight transfer, checks finiteness, rolls back on error."""
    if not _is_editable_full_module(session):
        raise ValueError(
            "Full nn.Module rewiring is supported on flat/toy models. For Hugging Face checkpoints, use Surgery Script, Skip Connections, or Precision toggling."
        )
    if session.inserts:
        raise ValueError("Remove the layers added on arrows before applying new architecture code.")
    if any(s.get("op") == "grow" for s in session.slices):
        raise ValueError("Undo the added neurons before applying new architecture code.")

    validation = dry_run_validate(
        session,
        code,
        transfer_policy=transfer_policy,
        init_new=init_new,
        timeout_s=timeout_s,
        verify_real=True,
    )
    if not validation["valid"]:
        return {
            "status": "validation_failed",
            "rolled_back": True,
            "validation": validation,
            "transfer_log": [],
        }

    snap = _snapshot_session_state(session)
    old_param_count = sum(p.numel() for p in session.active_model.parameters())

    try:
        if session.precision_map:
            session.clear_precision()

        new_model = instantiate_model_from_source(code, validation["class_name"]).to("cpu").eval()
        transfer_log = _smart_transfer_weights(
            session.active_model.to("cpu"),
            new_model,
            transfer_policy=transfer_policy,
            init_new=init_new,
        )

        ev = session.meta.get("eval_inputs")
        sample_x, _ = _build_sample_input(session, batch=min(4, len(ev)) if ev is not None else 1)
        with torch.no_grad():
            y = new_model(sample_x)
            yt = y[0] if isinstance(y, tuple) else y
            if not torch.isfinite(yt).all().item():
                raise ValueError("Transferred model produced NaN/Inf on sample input.")

        session._clear_hooks()
        session.active_model = new_model.to(session.device).eval()
        session.layer_names = session._discover_layers(session.active_model)
        session.paired_next = session._infer_paired_layers_for(session.active_model)

        new_out_map: Dict[str, List[int]] = {}
        new_in_map: Dict[str, List[int]] = {}
        for lname in session.layer_names:
            in_d, out_d = get_layer_dims(get_module(session.active_model, lname))
            new_in_map[lname] = list(range(in_d))
            new_out_map[lname] = list(range(out_d))
        session.orig_out_map = new_out_map
        session.orig_in_map = new_in_map

        session.soft_masks = {
            k: v for k, v in session.soft_masks.items()
            if k in session.layer_names and v.numel() == get_layer_dims(get_module(session.active_model, k))[1]
        }
        session.dormancy_meta = {k: v for k, v in session.dormancy_meta.items() if k in session.soft_masks}
        session.steering_vectors = {
            k: v for k, v in session.steering_vectors.items()
            if k in session.layer_names and v["vector"].numel() == get_layer_dims(get_module(session.active_model, k))[1]
        }
        session.extra_connections = [
            c for c in session.extra_connections
            if c["source_layer"] in session.layer_names and c["target_layer"] in session.layer_names
        ]
        session.precision_map.clear()
        session._fp32_weight_backups.clear()
        session.slices.clear()
        session.links = {k: v for k, v in session.links.items() if k in session.layer_names}
        session.arch_source = code
        session.arch_history.append(snap)
        if len(session.arch_history) > 10:
            session.arch_history.pop(0)
        session.script_lines.append(
            f"# [Phase 3] Applied nn.Module edit ({validation['class_name']}, policy={transfer_policy}, init_new={init_new})"
        )
        session._install_hooks()

        new_param_count = sum(p.numel() for p in session.active_model.parameters())
        return {
            "status": "applied",
            "rolled_back": False,
            "class_name": validation["class_name"],
            "dry_run_mode": validation["dry_run_mode"],
            "transfer_policy": transfer_policy,
            "init_new": init_new,
            "param_count_before": old_param_count,
            "param_count_after": new_param_count,
            "output_shape": list(yt.shape),
            "output_finite": True,
            "architecture_diff": validation["architecture_diff"],
            "transfer_log": transfer_log,
            "history_count": len(session.arch_history),
        }
    except Exception as exc:
        _restore_session_state(session, snap)
        return {
            "status": "apply_failed",
            "rolled_back": True,
            "error": f"{type(exc).__name__}: {exc}",
            "validation": validation,
            "transfer_log": [],
        }


def revert_architecture(session: ModelSession, to_base: bool = False) -> Dict[str, Any]:
    if to_base:
        session._clear_hooks()
        session.inserts.clear()
        session.links.clear()
        session.blocks.clear()
        session.additions.clear()
        session.active_model = copy.deepcopy(session.base_model).to(session.device).eval()
        session.layer_names = session._discover_layers(session.active_model)
        session.paired_next = session._infer_paired_layers()
        session._reset_index_maps()
        session.soft_masks.clear()
        session.dormancy_meta.clear()
        session.edge_soft_mutes.clear()
        session.extra_connections.clear()
        session.extra_conn_weights.clear()
        session.slices.clear()
        session.steering_vectors.clear()
        session.precision_map.clear()
        session._fp32_weight_backups.clear()
        session.arch_source = None
        session.arch_history.clear()
        session.script_lines.append("# [Phase 3] Reverted architecture to pristine base_model")
        session._install_hooks()
        return {"status": "reverted_to_base", "history_count": 0}

    if not session.arch_history:
        raise ValueError("No architecture history snapshot available to revert.")
    snap = session.arch_history.pop()
    _restore_session_state(session, snap)
    session.script_lines.append("# [Phase 3] Reverted last architecture edit")
    return {"status": "reverted", "history_count": len(session.arch_history)}


# -------------------- Undo --------------------


UNDO_BUDGET_BYTES = 2 * 1024**3  # GPT-2 small (~500 MB) keeps 4 steps when memory allows


def _free_ram() -> int:
    """Bytes of RAM free right now (a large number if it cannot be read)."""
    try:
        if os.name == "nt":
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "tpf", "apf", "tv", "av", "aev")]

            st = _Status(dwLength=ctypes.sizeof(_Status))
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return int(st.avail)
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return 1 << 40

@contextmanager
def undoable(session: ModelSession) -> Iterator[None]:
    """Records the state before a change. A change that fails part-way is rolled back."""
    snap = _snapshot_session_state(session)
    try:
        yield
    except BaseException:
        _restore_session_state(session, snap)
        raise
    # Snapshots hold a full model copy (in CPU memory), so keep as many as fit in the budget.
    size = (
        1
        if snap["active_model"] is None
        else sum(p.numel() * p.element_size() for p in snap["active_model"].parameters())
    )
    keep = max(1, min(10, min(UNDO_BUDGET_BYTES, _free_ram() // 2) // max(1, size)))
    session.undo_stack.append(snap)
    del session.undo_stack[:-keep]


def undo_last_change(session: ModelSession) -> Dict[str, Any]:
    if not session.undo_stack:
        raise ValueError("Nothing to undo.")
    _restore_session_state(session, session.undo_stack.pop())
    return {"status": "undone", "undo_depth": len(session.undo_stack)}


# -------------------- Sandboxed Surgery Script Runner --------------------

class _SessionProxy:
    def __init__(self, session: ModelSession) -> None:
        self._session = session
        self.calls: List[str] = []

    def __getattr__(self, name: str) -> Any:
        if name not in ALLOWED_SCRIPT_METHODS:
            raise AttributeError(f"Method 'session.{name}' is not allowed in sandboxed script mode.")
        fn = getattr(self._session, name)

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            self.calls.append(f"session.{name}(...)")
            return fn(*args, **kwargs)

        return _wrapped


def run_surgery_script_sandboxed(session: ModelSession, script_text: str) -> Dict[str, Any]:
    lines = []
    for raw in script_text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("from app.engine.runtime import"):
            continue
        lines.append(raw)
    cleaned = "\n".join(lines)
    if not cleaned:
        return {"status": "noop", "executed_calls": 0, "rolled_back": False, "calls": []}

    tree, diags = _check_ast_safety(cleaned, allow_class_defs=False)
    if diags:
        return {"status": "validation_failed", "rolled_back": True, "diagnostics": diags, "executed_calls": 0}

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "session":
                if node.func.attr not in ALLOWED_SCRIPT_METHODS:
                    return {
                        "status": "validation_failed",
                        "rolled_back": True,
                        "diagnostics": [{
                            "line": int(getattr(node, "lineno", 1)),
                            "col": 1,
                            "severity": "error",
                            "kind": "security",
                            "message": f"Disallowed method 'session.{node.func.attr}'.",
                        }],
                        "executed_calls": 0,
                    }

    snap = _snapshot_session_state(session)
    proxy = _SessionProxy(session)
    ns = {"__builtins__": ALLOWED_BUILTINS, "session": proxy}
    try:
        exec(compile(cleaned, "<session_surgery.py>", "exec"), ns, ns)
        sample_x, _ = _build_sample_input(session, batch=1)
        dev = get_model_device(session.active_model)
        with torch.no_grad():
            y = session.active_model(sample_x.to(dev))
            yt = y.logits if hasattr(y, "logits") else (y[0] if isinstance(y, tuple) else y)
            if not torch.isfinite(yt).all().item():
                raise ValueError("Script produced NaN/Inf output; automatically rolled back.")
        return {
            "status": "applied",
            "rolled_back": False,
            "executed_calls": len(proxy.calls),
            "calls": proxy.calls,
            "output_finite": True,
        }
    except Exception as exc:
        _restore_session_state(session, snap)
        return {
            "status": "script_failed",
            "rolled_back": True,
            "error": f"{type(exc).__name__}: {exc}",
            "executed_calls": 0,
            "calls": proxy.calls,
        }


# -------------------- Custom Op / Kernel Latency Benchmark --------------------

_BENCH_WORKER = "\n".join([
    "import json, math, sys, time",
    "import torch",
    "import torch.nn.functional as F",
    "payload = json.loads(sys.stdin.read())",
    "data = torch.load(payload['tensor_path'], map_location='cpu')",
    "x, w, b = data['x'], data['w'], data['b']",
    "expr = payload['expr']",
    "iters = int(payload['iters'])",
    "ALLOWED_BUILTINS = {'abs': abs, 'float': float, 'int': int, 'len': len, 'max': max, 'min': min, 'range': range, 'round': round, 'sum': sum}",
    "ns = {'__builtins__': ALLOWED_BUILTINS, 'torch': torch, 'F': F, 'math': math, 'x': x, 'w': w, 'b': b}",
    "try:",
    "    compiled = compile(expr, '<custom_op>', 'eval')",
    "    with torch.no_grad():",
    "        base_out = F.linear(x, w, b)",
    "        custom_out = eval(compiled, ns, ns)",
    "        if not isinstance(custom_out, torch.Tensor):",
    "            raise TypeError('Expression must return a torch.Tensor, got ' + type(custom_out).__name__)",
    "        for _ in range(5):",
    "            _ = F.linear(x, w, b)",
    "            _ = eval(compiled, ns, ns)",
    "        t0 = time.perf_counter()",
    "        for _ in range(iters):",
    "            _ = F.linear(x, w, b)",
    "        base_ms = (time.perf_counter() - t0) * 1000.0 / max(iters, 1)",
    "        t1 = time.perf_counter()",
    "        for _ in range(iters):",
    "            _ = eval(compiled, ns, ns)",
    "        custom_ms = (time.perf_counter() - t1) * 1000.0 / max(iters, 1)",
    "        finite = bool(torch.isfinite(custom_out).all().item())",
    "        if custom_out.shape == base_out.shape:",
    "            diff = (custom_out.float() - base_out.float()).abs()",
    "            max_abs = float(diff.max().item())",
    "            mse = float((diff ** 2).mean().item())",
    "        else:",
    "            max_abs, mse = None, None",
    "    print('__WB_JSON__' + json.dumps({'ok': True, 'baseline_ms': round(base_ms, 5), 'custom_ms': round(custom_ms, 5), 'speedup': round(base_ms / max(custom_ms, 1e-9), 3), 'baseline_shape': list(base_out.shape), 'output_shape': list(custom_out.shape), 'max_abs_diff': round(max_abs, 6) if max_abs is not None else None, 'mse': round(mse, 6) if mse is not None else None, 'all_finite': finite}))",
    "except Exception as exc:",
    "    print('__WB_JSON__' + json.dumps({'ok': False, 'error': type(exc).__name__ + ': ' + str(exc)}))",
])


def benchmark_custom_op(
    session: ModelSession,
    layer: str,
    expr: str = "F.linear(x, w, b)",
    iters: int = 80,
    timeout_s: float = 30.0,
) -> Dict[str, Any]:
    if layer not in session.layer_names:
        raise KeyError(f"Layer '{layer}' not found.")
    expr = expr.strip()
    if not expr:
        raise ValueError("Expression cannot be empty.")
    _, diags = _check_ast_safety(expr, allow_class_defs=False)
    if diags:
        raise ValueError(diags[0]["message"])

    mod = get_module(session.active_model, layer)
    w = get_canonical_weight(mod).detach().cpu().float()
    b = mod.bias.detach().cpu().float() if getattr(mod, "bias", None) is not None else None

    captured: Dict[str, torch.Tensor] = {}

    def _cap(_m: nn.Module, inp: Any) -> None:
        if isinstance(inp, tuple) and inp and isinstance(inp[0], torch.Tensor):
            captured["x"] = inp[0].detach().cpu().float()

    h = mod.register_forward_pre_hook(_cap)
    try:
        ev = session.meta.get("eval_inputs")
        sx, _ = _build_sample_input(session, batch=min(4, len(ev)) if ev is not None else 1)
        with torch.no_grad():
            session.active_model(sx.to(get_model_device(session.active_model)))
    finally:
        h.remove()

    x = captured.get("x")
    if x is None:
        in_d, _ = get_layer_dims(mod)
        x = torch.randn((4, in_d), dtype=torch.float32)

    with tempfile.TemporaryDirectory() as tmp:
        tpath = Path(tmp) / "op_inputs.pt"
        torch.save({"x": x, "w": w, "b": b}, str(tpath))
        payload = json.dumps({"tensor_path": str(tpath), "expr": expr, "iters": int(max(5, min(iters, 500)))})
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _BENCH_WORKER],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            raise ValueError(f"Benchmark timed out after {timeout_s:.1f}s.")

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__WB_JSON__"):
            res = json.loads(line[len("__WB_JSON__"):])
            if not res.get("ok"):
                raise ValueError(res.get("error", "Benchmark failed."))
            res["layer"] = layer
            res["expr"] = expr
            res["iters"] = int(max(5, min(iters, 500)))
            res["input_shape"] = list(x.shape)
            return res
    raise ValueError(f"Benchmark worker error: {(proc.stderr or proc.stdout)[-300:]}")


# -------------------- Standalone Zero-Dependency Export --------------------

def export_standalone_package(
    session: ModelSession,
    export_name: Optional[str] = None,
) -> Dict[str, Any]:
    raw_name = export_name or f"{session.model_id}_{session.current_branch}"
    safe_name = validate_name(re.sub(r"[^a-zA-Z0-9_-]", "_", raw_name).lstrip("_-")[:64] or "export", "export_name")

    exports_root = session.store.root_dir / "exports"
    pkg_dir = exports_root / safe_name
    pkg_dir.mkdir(parents=True, exist_ok=True)

    is_lm = session.meta.get("task") == "causal_lm"
    state = {k: v.detach().cpu().contiguous().clone() for k, v in session.active_model.state_dict().items()}
    try:
        from safetensors.torch import save_file as st_save
        weights_file = "weights.safetensors"
        st_save(state, str(pkg_dir / weights_file))
    except Exception:
        weights_file = "weights.pt"
        torch.save(state, str(pkg_dir / weights_file))
    files_written = [weights_file, "config.json", "infer.py", "README.md"]

    sample_x, dtype_str = _build_sample_input(session, batch=1)
    if is_lm:
        class_name = session.active_model.__class__.__name__
        session.active_model.config.save_pretrained(pkg_dir / "hf")
        session.tokenizer.save_pretrained(pkg_dir / "hf")
        files_written += [f"hf/{f.name}" for f in sorted((pkg_dir / "hf").iterdir())]
    else:
        arch_info = get_architecture_code(session)
        class_name = arch_info["class_name"]
        (pkg_dir / "model_def.py").write_text(arch_info["code"], encoding="utf-8")
        files_written.append("model_def.py")

    if session.extra_conn_weights:
        torch.save({k: v.cpu() for k, v in session.extra_conn_weights.items()}, pkg_dir / "skips.pt")
        files_written.append("skips.pt")

    if session.blocks or session.additions:
        # the export runs the same hook code as the workbench
        shutil.copyfile(llm.__file__, pkg_dir / "llm_edits.py")
        files_written.append("llm_edits.py")
    for spec in session.additions:
        if "code" in spec:  # your own parts, one file each
            (pkg_dir / f"part_{spec['id']}.py").write_text(
                "import math\nfrom typing import Any, Dict, List, Optional, Tuple, Union\n\n"
                "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n\n" + spec["code"],
                encoding="utf-8")
            files_written.append(f"part_{spec['id']}.py")
    if session.additions:
        torch.save({s["id"]: {k: v.cpu() for k, v in session.parts[s["id"]].state_dict().items()}
                    for s in session.additions}, pkg_dir / "additions.pt")
        files_written.append("additions.pt")

    config = {
        "model_id": session.model_id,
        "model_key": session.model_key,
        "branch": session.current_branch,
        "class_name": class_name,
        "weights_file": weights_file,
        "task": session.meta.get("task"),
        "arch_family": session.meta.get("arch_family"),
        "editable_full_module": not is_lm,
        "input_shape": list(sample_x.shape[:-1]) + [sample_x.shape[-1] + session.added_io()[0]],
        "input_dtype": dtype_str,
        "default_prompt": session.meta.get("default_prompt"),
        "precision_map": dict(session.precision_map),
        "soft_masks": {k: torch.where(v == 0.0)[0].tolist() for k, v in session.soft_masks.items()},
        "steering_vectors": {
            k: {
                "vector": v["vector"].detach().cpu().float().tolist(),
                "alpha": float(v["alpha"]),
                "label": str(v.get("label", "concept")),
                "mode": str(v.get("mode", "add")),
            }
            for k, v in session.steering_vectors.items()
        },
        "extra_connections": copy.deepcopy(session.extra_connections),
        "links": copy.deepcopy(session.links),
        "inserts": copy.deepcopy(session.inserts),
        "blocks": copy.deepcopy(session.blocks),
        "additions": copy.deepcopy(session.additions),
        "total_params": sum(p.numel() for p in session.active_model.parameters()),
    }
    (pkg_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    if is_lm:
        build = [
            "from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer",
            'hf_config = AutoConfig.from_pretrained(HERE / "hf")',
            'model = AutoModelForCausalLM.from_config(hf_config, attn_implementation="eager")',
        ]
    else:
        build = [f"from model_def import {class_name}", f"model = {class_name}()"]

    infer_lines = [
        f'"""Standalone inference script for {safe_name!r}."""',
        "import json",
        "from pathlib import Path",
        "import torch",
        "import torch.nn.functional as F",
        "",
        "HERE = Path(__file__).resolve().parent",
        'cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))',
        *build,
        "",
        "# Added parts are built while the model is still its original shape.",
        'additions = cfg.get("additions", [])',
        "parts = {}",
        "if additions:",
        "    import importlib, sys",
        "    import llm_edits",
        "    sys.path.insert(0, str(HERE))",
        "    llm_edits.load_code = lambda spec, width: importlib.import_module('part_' + spec['id']).Part(width)",
        '    saved = torch.load(HERE / "additions.pt", map_location="cpu")',
        "    for spec in additions:",
        '        parts[spec["id"]] = llm_edits.build(model, spec)',
        '        parts[spec["id"]].load_state_dict(saved[spec["id"]])',
        "",
        'weights_path = HERE / cfg["weights_file"]',
        'if cfg["weights_file"].endswith(".safetensors"):',
        "    from safetensors.torch import load_file",
        "    state = load_file(str(weights_path))",
        "else:",
        '    state = torch.load(str(weights_path), map_location="cpu")',
        "",
        "# Layers added on arrows.",
        'inserts = cfg.get("inserts", [])',
        "for ins in inserts:",
        '    model.add_module(ins["name"], torch.nn.Linear(ins["dim"], ins["dim"]))',
        "",
        "# Physically sliced layers are smaller than a freshly built model: resize them first.",
        "for name, mod in model.named_modules():",
        '    weight = state.get(f"{name}.weight")',
        '    if weight is None or not hasattr(mod, "weight") or mod.weight.shape == weight.shape:',
        "        continue",
        "    mod.weight = torch.nn.Parameter(torch.empty_like(weight))",
        '    if getattr(mod, "bias", None) is not None:',
        '        mod.bias = torch.nn.Parameter(torch.empty_like(state[f"{name}.bias"]))',
        '    if mod.__class__.__name__ == "Conv1D":',
        "        mod.nf = weight.shape[1]",
        "    else:",
        "        mod.out_features, mod.in_features = weight.shape",
        "model.load_state_dict(state, strict=False)",
        "model.eval()",
        "",
        "# Runtime edits, applied in the same order as the workbench: skips, steering, mute.",
        'conns = cfg.get("extra_connections", [])',
        'skip_weights = torch.load(HERE / "skips.pt", map_location="cpu") if (HERE / "skips.pt").exists() else {}',
        "skip_buf = {}",
        "",
        "def link_hook(link):",
        "    def hook(m, inp, _out):",
        '        w = m.weight.T if m.__class__.__name__ == "Conv1D" else m.weight',
        '        bias = None if link["bypass"] else getattr(m, "bias", None)',
        '        if link["bypass"]:',
        "            w = torch.eye(w.shape[0], w.shape[1])",
        '        elif link["cut"]:',
        "            w = w * 0",
        "        else:",
        '            k = int(link["prune"] * w.numel())',
        "            if k > 0:",
        "                w = w * (w.abs() > w.abs().flatten().kthvalue(k).values)",
        '            w = w * link["scale"]',
        "        return F.linear(inp[0], w, bias)",
        "    return hook",
        "",
        "def without_units(m, inp, muted):",
        "    # a muted LSTM/GRU unit must not feed the other units either",
        "    hh = m.weight_hh_l0",
        "    saved = hh.detach().clone()",
        "    hh.data[:, muted] = 0.0",
        "    try:",
        "        return m.forward(*inp)[0]",
        "    finally:",
        "        hh.data.copy_(saved)",
        "",
        "def make_hook(layer):",
        "    def hook(_m, _inp, out):",
        "        t = out[0] if isinstance(out, tuple) else out",
        "        gone = cfg.get('soft_masks', {}).get(layer, [])",
        "        if gone and isinstance(_m, (torch.nn.LSTM, torch.nn.GRU)):",
        "            t = without_units(_m, _inp, gone)",
        "        # convolutions keep their neurons on the channel axis: move it to the end",
        "        axis = -3 if isinstance(_m, torch.nn.Conv2d) else -2 if isinstance(_m, torch.nn.Conv1d) else -1",
        "        t = t.movedim(axis, -1)",
        "        for c in conns:",
        '            if c["target_layer"] != layer or c["id"] not in skip_buf:',
        "                continue",
        '            src = skip_buf[c["id"]]',
        "            if src.shape[:-1] != t.shape[:-1]:",
        "                continue",
        '            if c["mode"] == "direct" and src.shape[-1] == t.shape[-1]:',
        '                t = t + c["alpha"] * src',
        '            elif c["mode"] == "projected":',
        '                w = skip_weights.get(c["id"])',
        "                if w is not None and w.shape == (t.shape[-1], src.shape[-1]):",
        '                    t = t + c["alpha"] * F.linear(src, w)',
        '        steer = cfg.get("steering_vectors", {}).get(layer)',
        '        if steer and len(steer["vector"]) == t.shape[-1]:',
        '            v = torch.tensor(steer["vector"], device=t.device, dtype=t.dtype)',
        '            if steer.get("mode") == "ablate":',
        '                t = t - steer["alpha"] * (t * v).sum(dim=-1, keepdim=True) * v',
        '            else:',
        '                t = t + steer["alpha"] * v',
        '        muted = [i for i in cfg.get("soft_masks", {}).get(layer, []) if i < t.shape[-1]]',
        "        if muted:",
        "            mask = torch.ones(t.shape[-1])",
        "            mask[muted] = 0.0",
        "            t = t * mask",
        "        for c in conns:",
        '            if c["source_layer"] == layer:',
        '                skip_buf[c["id"]] = t',
        "        t = t.movedim(-1, axis)",
        "        return (t,) + out[1:] if isinstance(out, tuple) else t",
        "    return hook",
        "",
        'involved = set(cfg.get("soft_masks", {})) | set(cfg.get("steering_vectors", {}))',
        'involved |= {c[k] for c in conns for k in ("source_layer", "target_layer")}',
        "modules = dict(model.named_modules())",
        "# Same order as the workbench: arrow controls, then added layers, then skips and mutes.",
        'for layer, link in cfg.get("links", {}).items():',
        "    modules[layer].register_forward_hook(link_hook(link))",
        "for ins in inserts:",
        '    modules[ins["before"]].register_forward_pre_hook(',
        '        lambda _m, inp, n=ins["name"]: (modules[n](inp[0]),) + inp[1:])',
        "for layer in involved & set(modules):",
        "    modules[layer].register_forward_hook(make_hook(layer))",
        "",
        "# Attention heads, skipped blocks and added parts.",
        'if cfg.get("blocks") or additions:',
        "    import llm_edits",
        '    llm_edits.install(model, cfg.get("blocks", {}), additions, parts)',
        "if additions:",
        "    model.generation_config.use_cache = False",
        "",
        f'print("Export:", {safe_name!r})',
    ]
    if is_lm:
        infer_lines += [
            'tok = AutoTokenizer.from_pretrained(HERE / "hf")',
            'ids = tok(cfg["default_prompt"], return_tensors="pt")["input_ids"]',
            "with torch.no_grad():",
            "    gen = model.generate(ids, max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)",
            'print("Output:", tok.decode(gen[0], skip_special_tokens=True))',
            "",
        ]
    else:
        infer_lines += [
            'dt = torch.long if cfg["input_dtype"] == "long" else torch.float32',
            'sample = torch.zeros(tuple(cfg["input_shape"]), dtype=dt)',
            "with torch.no_grad():",
            "    out = model(sample)",
            'print("Input shape:", list(sample.shape))',
            'print("Output:", out)',
            "",
        ]
    (pkg_dir / "infer.py").write_text("\n".join(infer_lines), encoding="utf-8")

    readme_lines = [
        f"# Standalone Export: {safe_name}",
        "",
        "Exported from **Local White-Box AI Workbench** with no workbench dependencies.",
        "Requires `torch` and `safetensors`" + (" and `transformers`." if is_lm else "."),
        "",
        f"- **Model ID:** `{session.model_id}` (`{session.model_key}`)",
        f"- **Branch:** `{session.current_branch}`",
        f"- **Class:** `{class_name}`",
        f"- **Weights:** `{weights_file}` ({config['total_params']} params)",
        f"- **Precision Overrides:** `{json.dumps(config['precision_map'])}`",
        "",
        "## Run",
        "```bash",
        "python infer.py",
        "```",
        "",
    ]
    (pkg_dir / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")

    zip_path = exports_root / f"{safe_name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in files_written:
            zf.write(pkg_dir / fn, arcname=f"{safe_name}/{fn}")

    return {
        "status": "exported",
        "export_name": safe_name,
        "path": str(pkg_dir),
        "zip_path": str(zip_path),
        "zip_bytes": zip_path.stat().st_size,
        "weights_file": weights_file,
        "files": files_written,
        "total_params": config["total_params"],
    }


def list_exports(session: ModelSession) -> List[Dict[str, Any]]:
    exports_root = session.store.root_dir / "exports"
    if not exports_root.exists():
        return []
    out = []
    for p in sorted(exports_root.iterdir()):
        if p.is_dir() and (p / "config.json").exists():
            try:
                cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
                zpath = exports_root / f"{p.name}.zip"
                out.append({
                    "export_name": p.name,
                    "model_id": cfg.get("model_id"),
                    "branch": cfg.get("branch"),
                    "class_name": cfg.get("class_name"),
                    "weights_file": cfg.get("weights_file"),
                    "total_params": cfg.get("total_params"),
                    "has_zip": zpath.exists(),
                    "zip_bytes": zpath.stat().st_size if zpath.exists() else 0,
                })
            except Exception:
                continue
    return out
