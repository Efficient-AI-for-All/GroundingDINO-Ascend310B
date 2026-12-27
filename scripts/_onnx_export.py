#!/usr/bin/env python3
"""Internal ONNX compatibility processing used by export_onnx.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def prepare_static_onnx(input_path: Path, output_path: Path) -> None:
    """Normalize and validate an exported model before publishing it."""
    model = onnx.load(str(input_path), load_external_data=True)
    # Raw torch.onnx exports may omit intermediate value_info. Static shape
    # inference supplies the fixed dimensions of the text identity matrix.
    if any(n.op_type == "EyeLike" for n in model.graph.node):
        model = onnx.shape_inference.infer_shapes(model)
    graph = model.graph
    value_types = {
        value.name: value.type.tensor_type.elem_type
        for value in [*graph.input, *graph.output, *graph.value_info]
        if value.type.HasField("tensor_type")
    }

    # PyTorch emits torch.eye(bool) as EyeLike; ATC may infer this as float
    # under force_fp16 even though the result feeds LogicalAnd. Inputs are
    # fixed-shape in these deployment graphs, so store the boolean identity
    # matrix as a constant instead.
    fixed_nodes = []
    eye_count = 0
    for node in graph.node:
        if node.op_type != "EyeLike":
            fixed_nodes.append(node)
            continue
        out = node.output[0]
        vi = next((v for v in graph.value_info if v.name == out), None)
        if vi is None:
            raise RuntimeError(f"missing value_info for EyeLike output {out}")
        dims = [dim.dim_value for dim in vi.type.tensor_type.shape.dim]
        if len(dims) != 2 or dims[0] != dims[1] or dims[0] <= 0:
            raise RuntimeError(f"EyeLike must have a fixed square shape, got {dims}")
        dtype = value_types.get(out, TensorProto.BOOL)
        if dtype != TensorProto.BOOL:
            raise RuntimeError(f"expected bool EyeLike output, got ONNX dtype {dtype}")
        tensor = numpy_helper.from_array(np.eye(dims[0], dtype=np.bool_), name=out + "_value")
        fixed_nodes.append(helper.make_node("Constant", [], [out], name=node.name + "_constant", value=tensor))
        eye_count += 1
    del graph.node[:]
    graph.node.extend(fixed_nodes)

    # Exported models can contain valid forward references; reorder by tensor
    # dependencies before running ATC/onnxsim.
    producer = {out: i for i, node in enumerate(graph.node) for out in node.output}
    ready = {value.name for value in graph.input}
    ready.update(value.name for value in graph.initializer)
    ready.update(value.values.name for value in graph.sparse_initializer)
    remaining = set(range(len(graph.node)))
    ordered = []
    while remaining:
        progress = [
            i for i in sorted(remaining)
            if all(not name or name in ready or name not in producer for name in graph.node[i].input)
        ]
        if not progress:
            raise RuntimeError("ONNX graph contains a cycle or unresolved dependency")
        for i in progress:
            node = graph.node[i]
            ordered.append(node)
            ready.update(node.output)
            remaining.remove(i)
    del graph.node[:]
    graph.node.extend(ordered)
    onnx.checker.check_model(model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    print(f"fixed_eye_like={eye_count} nodes={len(graph.node)} output={output_path}")
