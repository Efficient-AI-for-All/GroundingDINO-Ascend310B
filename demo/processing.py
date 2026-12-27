"""GroundingDINO preprocessing/postprocessing without torch or transformers."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tokenizers import BertWordPieceTokenizer, Tokenizer


def normalize_caption(caption):
    caption = caption.lower().strip()
    if not caption:
        raise ValueError("caption must contain text")
    return caption if caption.endswith(".") else caption + "."


class TextProcessor:
    """Load the official local bert-base-uncased tokenizer assets only."""

    def __init__(self, bert_dir):
        directory = Path(bert_dir)
        if (directory / "tokenizer.json").is_file():
            self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        elif (directory / "vocab.txt").is_file():
            self.tokenizer = BertWordPieceTokenizer(str(directory / "vocab.txt"), lowercase=True)
        else:
            raise ValueError(f"no tokenizer.json or vocab.txt in {directory}")
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.special_ids = [self.tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]", ".", "?")]
        self.pad_id = self.tokenizer.token_to_id("[PAD]")
        if None in self.special_ids or self.pad_id is None:
            raise ValueError("expected the official bert-base-uncased special tokens")

    def prepare(self, caption, length):
        if not 1 <= length <= 256:
            raise ValueError("OM text length must be 1..256")
        caption = normalize_caption(caption)
        encoded = self.tokenizer.encode(caption)
        ids = encoded.ids
        if len(ids) > length:
            raise ValueError(f"caption has {len(ids)} tokens; OM supports {length}. Shorten the caption.")
        input_ids = np.full((1, length), self.pad_id, dtype=np.int64)
        input_ids[0, :len(ids)] = ids
        type_ids = np.zeros((1, length), dtype=np.int64)
        type_ids[0, :len(ids)] = encoded.type_ids
        token_mask = np.zeros((1, length), dtype=np.int64)
        token_mask[0, :len(ids)] = encoded.attention_mask
        # Match generate_masks_with_special_tokens_and_transfer_map exactly,
        # including the diagonal entries belonging to padded text positions.
        attention = np.eye(length, dtype=np.bool_)[None]
        position = np.zeros((1, length), dtype=np.int64)
        previous = 0
        for col in np.flatnonzero(np.isin(input_ids[0], self.special_ids)):
            if col == 0 or col == length - 1:
                attention[0, col, col] = True
            else:
                attention[0, previous + 1:col + 1, previous + 1:col + 1] = True
                position[0, previous + 1:col + 1] = np.arange(col - previous, dtype=np.int64)
            previous = int(col)
        return {
            "input_ids": input_ids,
            "token_type_ids": type_ids,
            "text_token_mask": token_mask,
            "text_attention_mask": attention,
            "position_ids": position,
        }, ids, caption

    def phrase(self, ids, token_scores, threshold):
        # Use the original, unpadded token sequence; exclude structural tokens.
        selected = [token for token, score in zip(ids, token_scores)
                    if score > threshold and token not in self.special_ids]
        return self.tokenizer.decode(selected, skip_special_tokens=True).strip()


def prepare_image(image, height, width):
    image = image.convert("RGB")
    w, h = image.size
    size = 800
    if max(w, h) / min(w, h) * size > 1333:
        size = int(round(1333 * min(w, h) / max(w, h)))
    if w < h:
        rw, rh = size, int(size * h / w)
    else:
        rh, rw = size, int(size * w / h)
    if rh > height or rw > width:
        raise ValueError(f"resized image {rh}x{rw} does not fit OM canvas {height}x{width}; use the other orientation")
    pixels = np.asarray(image.resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    pixels = (pixels - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
    tensor = np.zeros((1, 3, height, width), dtype=np.float32)
    tensor[0, :, :rh, :rw] = pixels.transpose(2, 0, 1)
    mask = np.ones((1, height, width), dtype=np.bool_)
    mask[:, :rh, :rw] = False
    return {"images": tensor, "mask": mask}, {"original_hw": [h, w], "resized_hw": [rh, rw], "canvas_hw": [height, width]}


def decode_detections(logits, boxes, ids, processor, image_size, box_threshold=.35, text_threshold=.25):
    logits, boxes = np.asarray(logits), np.asarray(boxes)
    if logits.ndim != 3 or logits.shape[0] != 1 or boxes.shape != (1, logits.shape[1], 4):
        raise ValueError(f"unexpected OM output shapes: {logits.shape}, {boxes.shape}")
    if np.isnan(logits).any() or not np.isfinite(boxes).all():
        raise ValueError("OM returned NaN logits or nonfinite boxes")
    scores = 1 / (1 + np.exp(-np.clip(logits[0].astype(np.float32), -50, 50)))
    confidence = scores.max(-1)
    w, h = image_size
    result = []
    for query in np.flatnonzero(confidence > box_threshold):
        cx, cy, bw, bh = boxes[0, query].astype(np.float64)
        xyxy = [float(np.clip((cx - bw/2)*w, 0, w)), float(np.clip((cy - bh/2)*h, 0, h)),
                float(np.clip((cx + bw/2)*w, 0, w)), float(np.clip((cy + bh/2)*h, 0, h))]
        if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
            continue
        result.append(dict(query=int(query), label=processor.phrase(ids, scores[query, :len(ids)], text_threshold),
                           score=float(confidence[query]), box_xyxy=xyxy))
    return sorted(result, key=lambda d: d["score"], reverse=True)


def draw_detections(image, detections):
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    for det in detections:
        box = det["box_xyxy"]
        draw.rectangle(box, outline=(255, 64, 32), width=3)
        draw.text((box[0], max(0, box[1] - 15)), f"{det['label'] or 'object'} {det['score']:.3f}", fill=(255, 64, 32))
    return output
