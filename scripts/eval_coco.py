#!/usr/bin/env python3
"""Evaluate GroundingDINO static OMs on COCO with PyACL.

Follow the upstream COCO category prompt, token mapping and top-300 protocol.
Both orientation models remain loaded; inference runs one image at a time.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.acl_runtime import AclModel  # noqa: E402
from demo.processing import TextProcessor, prepare_image  # noqa: E402


def coco_prompt(categories, processor, max_length):
    """Return upstream-style category caption, tokenization and [91, L] map."""
    names = [item["name"].lower() for item in categories]
    caption = " . ".join(names) + " ."
    encoded = processor.tokenizer.encode(caption)
    if len(encoded.ids) > max_length:
        raise ValueError(
            f"COCO prompt tokenizes to {len(encoded.ids)} tokens, but the model "
            f"supports {max_length}; export with a longer text length"
        )
    positive = np.zeros((91, max_length), dtype=np.float32)
    cursor = 0
    for category in categories:
        name = category["name"].lower()
        start = caption.find(name, cursor)
        if start < 0:
            raise ValueError(f"cannot locate COCO category in caption: {name}")
        end = start + len(name)
        cursor = end
        token_indices = [
            i for i, (left, right) in enumerate(encoded.offsets)
            if right > left and left < end and right > start
        ]
        if not token_indices:
            raise ValueError(f"tokenizer produced no tokens for COCO category: {name}")
        cat_id = int(category["id"])
        positive[cat_id, token_indices] = 1.0 / (len(token_indices) + 1e-6)
    return caption, encoded, positive


def postprocess(outputs, positive, image_size, num_select):
    logits = np.asarray(outputs["pred_logits"], dtype=np.float32)
    boxes = np.asarray(outputs["pred_boxes"], dtype=np.float32)
    if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[2] != positive.shape[1]:
        raise ValueError(f"unexpected logits shape {logits.shape}; expected [1,Q,{positive.shape[1]}]")
    if boxes.shape != (1, logits.shape[1], 4):
        raise ValueError(f"unexpected boxes shape {boxes.shape}")
    if np.isnan(logits).any() or np.isposinf(logits).any() or not np.isfinite(boxes).all():
        raise ValueError("model returned non-finite outputs")
    token_prob = 1.0 / (1.0 + np.exp(-np.clip(logits[0], -50.0, 50.0)))
    category_prob = token_prob @ positive.T
    flat = category_prob.reshape(-1)
    k = min(num_select, flat.size)
    chosen = np.argpartition(flat, -k)[-k:]
    chosen = chosen[np.argsort(flat[chosen])[::-1]]
    query_ids, labels = np.divmod(chosen, category_prob.shape[1])
    width, height = image_size
    result = []
    for index, query in enumerate(query_ids):
        label = int(labels[index])
        cx, cy, bw, bh = boxes[0, query]
        result.append({
            "category_id": label,
            "bbox": [float((cx - bw / 2) * width), float((cy - bh / 2) * height),
                     float(bw * width), float(bh * height)],
            "score": float(flat[chosen[index]]),
        })
    return result


def run_acl_paired(args, records, caption, positive, processor):
    """Keep both static canvases loaded and select one per image orientation."""
    runners = {}
    try:
        runners["landscape"] = AclModel(args.model_landscape, args.device)
        runners["portrait"] = AclModel(args.model_portrait, args.device)
        for index, record in enumerate(records, start=1):
            image_path = args.image_dir / record["file_name"]
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            orientation = "landscape" if image.width >= image.height else "portrait"
            canvas = (832, 1344) if orientation == "landscape" else (1344, 832)
            arrays, _ = prepare_image(image, *canvas)
            text_arrays, _, _ = processor.prepare(caption, args.text_length)
            arrays.update(text_arrays)
            outputs, _ = runners[orientation].infer(arrays)
            record["predictions"] = postprocess(outputs, positive, image.size, args.num_select)
            print(f"[acl/{orientation}] {index}/{len(records)} image_id={record['id']}", flush=True)
    finally:
        for runner in reversed(list(runners.values())):
            runner.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-landscape", type=Path, required=True)
    parser.add_argument("--model-portrait", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--bert-dir", type=Path, required=True)
    parser.add_argument("--num-images", type=int, default=5000)
    parser.add_argument("--text-length", type=int, default=256)
    parser.add_argument("--num-select", type=int, default=300)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True, help="JSON predictions and COCO AP report")
    args = parser.parse_args()
    if min(args.num_images, args.text_length, args.num_select) < 1:
        parser.error("num-images, text-length and num-select must be positive")
    if args.device < 0:
        parser.error("device must be nonnegative")

    coco = COCO(str(args.annotations))
    selected_ids = sorted(coco.getImgIds())[:args.num_images]
    if len(selected_ids) != args.num_images:
        parser.error(f"annotation file has only {len(selected_ids)} images")
    records = [coco.imgs[image_id].copy() for image_id in selected_ids]
    processor = TextProcessor(args.bert_dir)
    caption, encoded, positive = coco_prompt(coco.dataset["categories"], processor, args.text_length)
    print(f"COCO prompt token count: {len(encoded.ids)} / {args.text_length}")

    print(f"loading both OM files: {args.model_landscape}, {args.model_portrait}")
    run_acl_paired(args, records, caption, positive, processor)

    predictions = [
        {"image_id": record["id"], **prediction}
        for record in records for prediction in record["predictions"]
    ]
    result_api = coco.loadRes(predictions) if predictions else COCO()
    evaluator = COCOeval(coco, result_api, iouType="bbox")
    evaluator.params.imgIds = selected_ids
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".coco.log").open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log):
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
    report = {
        "backend": "acl",
        "models": [str(args.model_landscape), str(args.model_portrait)],
        "image_ids": selected_ids,
        "image_count": len(selected_ids),
        "caption": caption,
        "caption_tokens": len(encoded.ids),
        "text_length": args.text_length,
        "num_select": args.num_select,
        "coco_bbox_stats": [float(value) for value in evaluator.stats],
        "AP": float(evaluator.stats[0]),
        "AP50": float(evaluator.stats[1]),
        "AP75": float(evaluator.stats[2]),
        "predictions": predictions,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"COCO ({len(selected_ids)} images) AP={report['AP']:.6f} AP50={report['AP50']:.6f} AP75={report['AP75']:.6f}")
    print(f"Saved {args.output} and {args.output.with_suffix('.coco.log')}")


if __name__ == "__main__":
    main()
