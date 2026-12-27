"""Export GroundingDINO with static image and text tensor shapes."""

import argparse
from pathlib import Path
import sys
import tempfile

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _onnx_export import prepare_static_onnx

from groundingdino.models import build_model
from groundingdino.util.misc import NestedTensor, clean_state_dict
from groundingdino.util.slconfig import SLConfig


class ExportModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(
        self, images, mask, input_ids, token_type_ids, text_token_mask, text_attention_mask, position_ids
    ):
        text_inputs = (input_ids, token_type_ids, text_token_mask, text_attention_mask, position_ids)
        outputs = self.model(NestedTensor(images, mask), text_inputs=text_inputs)
        return outputs["pred_logits"], outputs["pred_boxes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "groundingdino/config/GroundingDINO_SwinB_cfg.py",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bert-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--text-length", type=int, default=256)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if min(args.height, args.width) <= 0:
        parser.error("--height and --width must be positive")
    if args.height % 64 or args.width % 64:
        parser.error("F-MSDA deployment requires height and width divisible by 64")
    if (args.height, args.width) not in {(832, 1344), (1344, 832)}:
        parser.error("supported deployment canvases are 832x1344 and 1344x832")
    if not 1 <= args.text_length <= 256:
        parser.error("--text-length must be between 1 and 256")
    if not args.bert_dir.is_dir():
        parser.error("--bert-dir must be a local directory")
    if args.output is None:
        output_dir = ROOT / "onnx"
        args.output = output_dir / f"groundingdino_swinb_{args.height}x{args.width}.onnx"

    config = SLConfig.fromfile(str(args.config))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable")
    config.device = args.device
    config.text_encoder_type = str(args.bert_dir.resolve())
    config.use_checkpoint = False
    config.use_transformer_ckpt = False
    model = build_model(config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    load_result = model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
    if load_result.missing_keys:
        raise RuntimeError(f"Missing checkpoint weights: {load_result.missing_keys}")
    if load_result.unexpected_keys:
        print(f"Unused checkpoint entries: {load_result.unexpected_keys}")
    model.to(args.device)
    model.eval()
    wrapper = ExportModel(model).eval()

    # Representative text is generated only for tracing. All token tensors
    # remain named ONNX inputs; inference captions are not fixed here.
    caption = "a cat . a dog ."
    text_inputs = model.prepare_text_inputs(
        [caption], device=args.device, max_length=args.text_length
    )

    generator = torch.Generator(device=args.device).manual_seed(1234)
    images = torch.randn(
        1, 3, args.height, args.width, generator=generator, device=args.device
    )
    mask = torch.zeros(1, args.height, args.width, dtype=torch.bool, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a checker-clean model; temporary raw exports are removed
    # even if tracing or compatibility processing fails.
    with tempfile.TemporaryDirectory(prefix=".onnx-export-", dir=args.output.parent) as temporary:
        raw_output = Path(temporary) / "raw.onnx"
        checked_output = Path(temporary) / "checked.onnx"
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (images, mask, *text_inputs),
                str(raw_output),
                input_names=[
                    "images",
                    "mask",
                    "input_ids",
                    "token_type_ids",
                    "text_token_mask",
                    "text_attention_mask",
                    "position_ids",
                ],
                output_names=["pred_logits", "pred_boxes"],
                opset_version=16,
            )
        prepare_static_onnx(raw_output, checked_output)
        checked_output.replace(args.output)
    print(f"Exported {args.output}")


if __name__ == "__main__":
    main()
