#!/usr/bin/env python3
"""Generate a tiny MsDeformAttn310B ONNX graph and numpy inputs/reference."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def msda_ref(value, shapes, starts, loc, attn):
    n, s, m, c = value.shape
    _, q, _, levels, points, _ = loc.shape
    out = np.zeros((n, q, m, c), dtype=np.float32)
    value_f = value.astype(np.float32)
    loc_f = loc.astype(np.float32)
    attn_f = attn.astype(np.float32)
    for b in range(n):
        for qi in range(q):
            for head in range(m):
                acc = np.zeros((c,), dtype=np.float32)
                for lvl in range(levels):
                    h = int(shapes[lvl, 0])
                    w = int(shapes[lvl, 1])
                    start = int(starts[lvl])
                    for p in range(points):
                        lx = loc_f[b, qi, head, lvl, p, 0]
                        ly = loc_f[b, qi, head, lvl, p, 1]
                        weight = attn_f[b, qi, head, lvl, p]
                        h_im = ly * h - 0.5
                        w_im = lx * w - 0.5
                        h_low = int(np.floor(h_im))
                        w_low = int(np.floor(w_im))
                        h_high = h_low + 1
                        w_high = w_low + 1
                        lh = h_im - h_low
                        lw = w_im - w_low
                        hh = 1.0 - lh
                        hw = 1.0 - lw

                        def sample(hh_i, ww_i):
                            if hh_i < 0 or ww_i < 0 or hh_i >= h or ww_i >= w:
                                return np.zeros((c,), dtype=np.float32)
                            spatial = start + hh_i * w + ww_i
                            return value_f[b, spatial, head]

                        bilinear = (
                            sample(h_low, w_low) * (hh * hw)
                            + sample(h_low, w_high) * (hh * lw)
                            + sample(h_high, w_low) * (lh * hw)
                            + sample(h_high, w_high) * (lh * lw)
                        )
                        acc += bilinear * weight
                out[b, qi, head] = acc
    return out.reshape(n, q, m * c)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--queries", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--levels", type=int, default=4)
    parser.add_argument("--points", type=int, default=4)
    parser.add_argument("--channels", type=int, default=32)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    n, heads, channels, levels, points = 1, args.heads, args.channels, args.levels, args.points
    shapes = np.array([[1 << (levels - 1 - i), 1 << (levels - 1 - i)] for i in range(levels)], dtype=np.int32)
    starts = np.zeros((levels,), dtype=np.int32)
    spatial = 0
    for i, (h, w) in enumerate(shapes):
        starts[i] = spatial
        spatial += int(h) * int(w)
    q = args.queries
    value = rng.standard_normal((n, spatial, heads, channels), dtype=np.float32).astype(np.float16)
    loc = rng.random((n, q, heads, levels, points, 2), dtype=np.float32)
    attn = rng.random((n, q, heads, levels, points), dtype=np.float32)
    attn = attn / attn.sum(axis=(3, 4), keepdims=True)
    ref = msda_ref(value, shapes, starts, loc, attn).astype(np.float32)

    nodes = [
        helper.make_node("Cast", ["value"], ["value_fp16"], name="CastValue", to=TensorProto.FLOAT16),
        helper.make_node(
            "MsDeformAttn310B",
            ["value_fp16", "spatial_shapes", "level_start_index", "sampling_locations", "attention_weights"],
            ["output_fp16"],
            name="MsDeformAttn310B",
        ),
        helper.make_node("Cast", ["output_fp16"], ["output"], name="CastOut", to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "msda_unit",
        [
            helper.make_tensor_value_info("value", TensorProto.FLOAT, [n, spatial, heads, channels]),
            helper.make_tensor_value_info("spatial_shapes", TensorProto.INT32, [levels, 2]),
            helper.make_tensor_value_info("level_start_index", TensorProto.INT32, [levels]),
            helper.make_tensor_value_info("sampling_locations", TensorProto.FLOAT, [n, q, heads, levels, points, 2]),
            helper.make_tensor_value_info("attention_weights", TensorProto.FLOAT, [n, q, heads, levels, points]),
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [n, q, heads * channels])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])
    model.ir_version = 8
    onnx.save(model, out_dir / "msda_unit.onnx")

    value.tofile(out_dir / "value.bin")
    # keep original fp32 value for ATC graph input
    value.astype(np.float32).tofile(out_dir / "value_fp32.bin")
    shapes.tofile(out_dir / "spatial_shapes.bin")
    starts.tofile(out_dir / "level_start_index.bin")
    loc.tofile(out_dir / "sampling_locations.bin")
    attn.tofile(out_dir / "attention_weights.bin")
    ref.tofile(out_dir / "output_ref.bin")
    np.savez(
        out_dir / "unit.npz",
        value=value.astype(np.float32),
        spatial_shapes=shapes,
        level_start_index=starts,
        sampling_locations=loc,
        attention_weights=attn,
        output=ref,
    )
    print(f"wrote {out_dir} ref_shape={ref.shape} ref_mean={ref.mean():.6f}")


if __name__ == "__main__":
    main()
