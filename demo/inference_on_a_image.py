#!/usr/bin/env python3
"""Run a static GroundingDINO OM directly with PyACL from an image and caption."""
import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.acl_runtime import AclModel
from demo.processing import TextProcessor, decode_detections, draw_detections, prepare_image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="single OM; canvas is read from its descriptor")
    p.add_argument("--model-landscape", type=Path, help="832x1344 OM (use together with --model-portrait)")
    p.add_argument("--model-portrait", type=Path, help="1344x832 OM")
    p.add_argument("--image", "-i", type=Path, required=True)
    p.add_argument("--caption", "-t", required=True)
    p.add_argument("--bert-dir", type=Path, required=True, help="local tokenizer assets; no BERT weights are loaded")
    p.add_argument("--output", "-o", type=Path, default=Path("results/detections.png"))
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--box-threshold", type=float, default=.35)
    p.add_argument("--text-threshold", type=float, default=.25)
    a = p.parse_args()
    if a.model:
        if a.model_landscape or a.model_portrait:
            p.error("use either --model or the landscape/portrait pair")
    elif not (a.model_landscape and a.model_portrait):
        p.error("provide --model or both --model-landscape and --model-portrait")
    if a.device < 0:
        p.error("device must be nonnegative")
    if not (0 <= a.box_threshold <= 1 and 0 <= a.text_threshold <= 1):
        p.error("thresholds must be in [0,1]")
    if a.output.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        p.error("output must be a PNG or JPEG image")
    if a.output.resolve() == a.image.resolve():
        p.error("output image must differ from the input image")
    with Image.open(a.image) as source:
        landscape = source.width >= source.height
    model_path = a.model or (a.model_landscape if landscape else a.model_portrait)
    with AclModel(model_path, a.device) as model:
        specs = {s["name"]: s for s in model.inputs}
        image_shape = specs.get("images", {}).get("shape", ())
        text_shape = specs.get("input_ids", {}).get("shape", ())
        if len(image_shape) != 4 or image_shape[:2] != (1, 3) or len(text_shape) != 2 or text_shape[0] != 1:
            raise ValueError("expected static GroundingDINO batch-1 image/text inputs")
        height, width = image_shape[2:]
        e2e_start = time.perf_counter()
        with Image.open(a.image) as source:
            image = source.convert("RGB")
        processor = TextProcessor(a.bert_dir)
        arrays, metadata = prepare_image(image, height, width)
        text, token_ids, caption = processor.prepare(a.caption, text_shape[1])
        arrays.update(text)
        outputs, _ = model.infer(arrays)
        if set(outputs) != {"pred_logits", "pred_boxes"}:
            raise ValueError(f"unrecognized OM output names: {list(outputs)}")
        detections = decode_detections(outputs["pred_logits"], outputs["pred_boxes"], token_ids, processor,
                                       image.size, a.box_threshold, a.text_threshold)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        draw_detections(image, detections).save(a.output)
        report = dict(model=str(model_path.resolve()), image=str(a.image.resolve()), caption=caption,
                      **metadata, device=a.device,
                      e2e_scope="image read + tokenizer + preprocessing + ACL execute + output copy + decode + result save; OM load and ACL init excluded",
                      detections=detections)
        report_path = a.output.with_suffix(".json")
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        e2e_ms = (time.perf_counter() - e2e_start) * 1000
        report["e2e_ms"] = e2e_ms
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"OM: {model_path} | canvas: {height}x{width} | text length: {text_shape[1]}")
    print(f"E2E (model resident): {e2e_ms:.1f} ms")
    print(f"detections: {len(detections)}")
    print(f"Saved {a.output} and {a.output.with_suffix('.json')}")
    for det in detections:
        print(f"  {det['label'] or 'object'}: {det['score']:.4f} {det['box_xyxy']}")


if __name__ == "__main__":
    main()
