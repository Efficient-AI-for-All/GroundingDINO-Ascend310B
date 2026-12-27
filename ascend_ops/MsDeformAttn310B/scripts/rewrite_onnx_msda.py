#!/usr/bin/env python3
"""Replace static GroundingDINO 4-scale MSDA cores with MsDeformAttn310B."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def module_prefixes(model: onnx.ModelProto) -> list[str]:
    prefixes = []
    seen = set()
    for node in model.graph.node:
        if node.op_type != "GridSample" or "/GridSample" not in node.name:
            continue
        prefix = node.name.split("/GridSample")[0]
        if prefix not in seen:
            seen.add(prefix)
            prefixes.append(prefix)
    return prefixes


def core_output_name(model: onnx.ModelProto, prefix: str) -> str:
    matmul_name = f"{prefix}/output_proj/MatMul"
    for node in model.graph.node:
        if node.name == matmul_name and node.input:
            return node.input[0]
    raise RuntimeError(f"cannot find MSDA core output for {prefix}")


def spatial_from_hw(height: int, width: int, num_levels: int = 4) -> tuple[np.ndarray, np.ndarray]:
    if num_levels < 1:
        raise ValueError(f"num_levels must be >= 1, got {num_levels}")
    # DINO-style maps: last level is stride 64, each earlier level doubles resolution.
    start_shift = 7 - num_levels  # levels=4 -> stride 8; levels=5 -> stride 4
    if start_shift < 1:
        raise ValueError(f"unsupported num_levels={num_levels} for stride pattern")
    hs = [height // (1 << (start_shift + i)) for i in range(num_levels)]
    ws = [width // (1 << (start_shift + i)) for i in range(num_levels)]
    if min(hs) < 1 or min(ws) < 1:
        raise ValueError(f"feature maps too small for H={height}, W={width}, levels={num_levels}: {list(zip(hs, ws))}")
    shapes = np.array([[h, w] for h, w in zip(hs, ws)], dtype=np.int32)
    starts = np.zeros((num_levels,), dtype=np.int32)
    acc = 0
    for i, (h, w) in enumerate(zip(hs, ws)):
        starts[i] = acc
        acc += h * w
    return shapes, starts


def consumers(model: onnx.ModelProto) -> dict[str, list]:
    cons = defaultdict(list)
    for node in model.graph.node:
        for inp in node.input:
            cons[inp].append(node)
    return cons


def topo_sort(model: onnx.ModelProto) -> None:
    producers = {}
    for node in model.graph.node:
        for out in node.output:
            producers[out] = node
    ready = {init.name for init in model.graph.initializer}
    ready.update(inp.name for inp in model.graph.input)
    remaining = list(model.graph.node)
    ordered = []
    while remaining:
        progress = False
        next_remaining = []
        for node in remaining:
            if all((not inp) or inp in ready or inp not in producers for inp in node.input):
                ordered.append(node)
                ready.update(node.output)
                progress = True
            else:
                next_remaining.append(node)
        if not progress:
            names = [n.name for n in next_remaining[:8]]
            raise RuntimeError(f"failed to topo-sort remaining nodes: {names}")
        remaining = next_remaining
    del model.graph.node[:]
    model.graph.node.extend(ordered)


def dce(model: onnx.ModelProto) -> None:
    producers = {}
    for node in model.graph.node:
        for out in node.output:
            producers[out] = node
    live = {o.name for o in model.graph.output}
    stack = list(live)
    keep_ids = set()
    while stack:
        name = stack.pop()
        node = producers.get(name)
        if node is None or id(node) in keep_ids:
            continue
        keep_ids.add(id(node))
        for inp in node.input:
            if inp and inp not in live:
                live.add(inp)
                stack.append(inp)
    keep = [node for node in model.graph.node if id(node) in keep_ids]
    del model.graph.node[:]
    model.graph.node.extend(keep)


def rewrite(src: str, dst: str, height: int, width: int, num_levels: int = 4) -> None:
    if Path(src).resolve() == Path(dst).resolve():
        raise ValueError("source and destination must differ")
    if height % 64 or width % 64 or num_levels != 4:
        raise ValueError("GroundingDINO deployment supports 4 levels and H/W divisible by 64")
    model = onnx.load(src)
    image_input = next(x for x in model.graph.input if x.name == "images")
    actual = [d.dim_value for d in image_input.type.tensor_type.shape.dim]
    if actual != [1, 3, height, width]:
        raise ValueError(f"ONNX image shape {actual} does not match requested canvas")
    prefixes = module_prefixes(model)
    if len(prefixes) != 12:
        raise RuntimeError(f"expected 12 MSDA modules, found {len(prefixes)}")
    tensors = {o for n in model.graph.node for o in n.output}
    info = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in model.graph.value_info
    }

    shapes, starts = spatial_from_hw(height, width, num_levels)
    print(f"spatial_shapes={shapes.tolist()} level_start_index={starts.tolist()}")
    shapes_name = "msda_spatial_shapes"
    starts_name = "msda_level_start_index"
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(shapes, shapes_name),
            numpy_helper.from_array(starts, starts_name),
        ]
    )

    new_nodes = []
    replace_out = {}
    for i, prefix in enumerate(prefixes):
        value = f"{prefix}/Reshape_output_0"
        loc = f"{prefix}/Add_output_0"
        attn = f"{prefix}/Reshape_3_output_0"
        if not {value, loc, attn}.issubset(tensors):
            raise RuntimeError(f"unsupported MSDA export pattern: {prefix}")
        value_shape, loc_shape, attn_shape = (info.get(x) for x in (value, loc, attn))
        spatial_size = int(sum(h * w for h, w in shapes))
        if value_shape != [1, spatial_size, 8, 32]:
            raise RuntimeError(f"unexpected value shape at {prefix}: {value_shape}")
        if not loc_shape or len(loc_shape) != 6 or loc_shape[0] != 1 or loc_shape[2:] != [8, 4, 4, 2]:
            raise RuntimeError(f"unexpected sampling locations at {prefix}: {loc_shape}")
        if attn_shape != loc_shape[:-1]:
            raise RuntimeError(f"unexpected attention shape at {prefix}: {attn_shape}")
        samples = [n for n in model.graph.node if n.op_type == "GridSample" and n.name.split("/GridSample")[0] == prefix]
        if len(samples) != 4:
            raise RuntimeError(f"expected 4 GridSample levels for {prefix}")
        for sample in samples:
            attrs = {a.name: helper.get_attribute_value(a) for a in sample.attribute}
            if attrs.get("align_corners", 0) != 0 or attrs.get("mode", b"bilinear") != b"bilinear" or attrs.get("padding_mode", b"zeros") != b"zeros":
                raise RuntimeError(f"unsupported GridSample semantics: {sample.name}")
        core_out = core_output_name(model, prefix)
        value_fp16 = f"{prefix}/MsDeformAttn_value_fp16"
        loc_fp32 = f"{prefix}/MsDeformAttn_loc_fp32"
        attn_fp32 = f"{prefix}/MsDeformAttn_attn_fp32"
        shapes_i32 = shapes_name
        starts_i32 = starts_name
        op_out_fp16 = f"{prefix}/MsDeformAttn_out_fp16"
        op_out_fp32 = f"{prefix}/MsDeformAttn_out_fp32"

        new_nodes.extend(
            [
                helper.make_node("Cast", [value], [value_fp16], name=f"{prefix}/MsDeformAttn_CastValue", to=TensorProto.FLOAT16),
                helper.make_node("Cast", [loc], [loc_fp32], name=f"{prefix}/MsDeformAttn_CastLoc", to=TensorProto.FLOAT),
                helper.make_node("Cast", [attn], [attn_fp32], name=f"{prefix}/MsDeformAttn_CastAttn", to=TensorProto.FLOAT),
                helper.make_node(
                    "MsDeformAttn310B",
                    [value_fp16, shapes_i32, starts_i32, loc_fp32, attn_fp32],
                    [op_out_fp16],
                    name=f"{prefix}/MsDeformAttn310B",
                ),
                helper.make_node(
                    "Cast",
                    [op_out_fp16],
                    [op_out_fp32],
                    name=f"{prefix}/MsDeformAttn_CastOut",
                    to=TensorProto.FLOAT,
                ),
            ]
        )
        replace_out[core_out] = op_out_fp32

    for node in model.graph.node:
        for j, inp in enumerate(node.input):
            if inp in replace_out:
                node.input[j] = replace_out[inp]
    model.graph.node.extend(new_nodes)
    dce(model)
    topo_sort(model)
    # Check data dependencies without requiring an ONNX schema for our custom op.
    available = {x.name for x in model.graph.input} | {x.name for x in model.graph.initializer}
    for node in model.graph.node:
        missing = [x for x in node.input if x and x not in available]
        if missing:
            raise RuntimeError(f"missing graph inputs for {node.name}: {missing}")
        available.update(node.output)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, dst)

    rewritten = onnx.load(dst)
    n_custom = sum(1 for n in rewritten.graph.node if n.op_type == "MsDeformAttn310B")
    n_gs = sum(1 for n in rewritten.graph.node if n.op_type == "GridSample")
    if n_custom != 12 or n_gs:
        raise RuntimeError(f"unexpected rewritten graph: custom={n_custom}, GridSample={n_gs}")
    print(f"modules={len(prefixes)} custom={n_custom} gridsample={n_gs} nodes={len(rewritten.graph.node)}")
    print(f"saved {dst}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--img-size", type=int, default=0, help="square input size; ignored if --height/--width are set")
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--num-levels", type=int, default=4)
    args = parser.parse_args()
    if args.height > 0 and args.width > 0:
        height, width = args.height, args.width
    elif args.img_size > 0:
        height = width = args.img_size
    else:
        height, width = 832, 1344
    rewrite(args.src, args.dst, height, width, args.num_levels)


if __name__ == "__main__":
    main()
