"""Inference for the hwprint word classifier.

A word is given as a page image plus its bounding box (pixels, x0 y0 x1 y1). Two crops are made and scored by
ResNet-18 ensembles, and the probabilities are averaged:
  word: box + 15% of its height on every side, fitted into 64 x 256
  ctx : box + 1 height above/below and 3 heights left/right, fitted into 96 x 288, plus a mask channel marking the box
Very long words (wider than MAX_ASPECT x height, e.g. URLs) are scored on their first MAX_ASPECT heights only.
Preprocessing reproduces training exactly; do not resize the page before calling.
"""

import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from safetensors.torch import load_file

DEFAULT_REPO = "stefan-hf/hwprint"


def _fit(im, H, W):
    """Aspect-preserving resize into H x W on white; content capped at 254 (training convention)."""
    s = min(H / im.height, W / im.width)
    nw, nh = max(1, round(im.width * s)), max(1, round(im.height * s))
    canvas = Image.new("L", (W, H), 255)
    ox, oy = (W - nw) // 2, (H - nh) // 2
    canvas.paste(im.resize((nw, nh), Image.BILINEAR).point(lambda v: min(v, 254)), (ox, oy))
    return np.asarray(canvas, dtype=np.uint8), (s, ox, oy)


def _resnet18():
    m = torchvision.models.resnet18()
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


class HWPrint:
    """Handwritten-vs-printed word classifier.

    >>> clf = HWPrint.from_pretrained()                    # downloads weights from the Hugging Face Hub
    >>> p = clf.predict(page_image, [(x0, y0, x1, y1), ...])   # P(handwritten) per box
    """

    def __init__(self, members, config, device=None):
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.members = {}
        for mode, sds in members.items():
            ms = []
            for sd in sds:
                m = _resnet18()
                m.load_state_dict({k: v.float() for k, v in sd.items()})
                ms.append(m.to(self.device).eval())
            self.members[mode] = ms

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(cls, repo_or_path=DEFAULT_REPO, device=None, revision=None, token=None):
        """Load from a local directory or a Hugging Face Hub repo id."""
        if os.path.isdir(repo_or_path):
            d = repo_or_path
            cfg_path, w_path = os.path.join(d, "config.json"), os.path.join(d, "model.safetensors")
        else:
            from huggingface_hub import hf_hub_download

            cfg_path = hf_hub_download(repo_or_path, "config.json", revision=revision, token=token)
            w_path = hf_hub_download(repo_or_path, "model.safetensors", revision=revision, token=token)
        config = json.load(open(cfg_path))
        flat = load_file(w_path)
        members = {}
        for mode, n in config["members"].items():
            members[mode] = [
                {k[len(f"{mode}.{i}.") :]: v for k, v in flat.items() if k.startswith(f"{mode}.{i}.")} for i in range(n)
            ]
        return cls(members, config, device)

    # ------------------------------------------------------------------ preprocessing
    def _crops(self, im, boxes, mode):
        c = self.config
        H, W = c["input_size"][mode]
        X = np.zeros((len(boxes), 2, H, W), dtype=np.uint8)
        PW, PH = im.size
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            h = max(1e-6, y1 - y0)
            x1 = min(x1, x0 + c["max_aspect"] * h)
            if mode == "ctx":
                cb = (
                    x0 - c["ctx_pad_h"] * h,
                    y0 - c["ctx_pad_v"] * h,
                    x1 + c["ctx_pad_h"] * h,
                    y1 + c["ctx_pad_v"] * h,
                )
            else:
                p = max(2.0, c["word_pad"] * h)
                cb = (x0 - p, y0 - p, x1 + p, y1 + p)
            cb = (max(0, cb[0]), max(0, cb[1]), min(PW, cb[2]), min(PH, cb[3]))
            cb = tuple(int(round(v)) for v in cb)
            if cb[2] <= cb[0] or cb[3] <= cb[1]:
                continue
            X[i, 0], (s, ox, oy) = _fit(im.crop(cb), H, W)
            if mode == "ctx":
                bx0, by0, bx1, by1 = x0 - cb[0], y0 - cb[1], x1 - cb[0], y1 - cb[1]
                X[
                    i,
                    1,
                    max(0, int(oy + by0 * s)) : int(np.ceil(oy + by1 * s)),
                    max(0, int(ox + bx0 * s)) : int(np.ceil(ox + bx1 * s)),
                ] = 255
        return torch.from_numpy(X)

    @staticmethod
    def _to_input(xb, mode):
        x = xb.float() / 255.0
        img = (x[:, :1] - 0.5) / 0.25
        third = (x[:, 1:] - 0.5) / 0.25 if mode == "ctx" else img
        return torch.cat([img, img, third], 1)

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, image, boxes, batch_size=256, modes=None):
        """P(handwritten) for each box.

        image: PIL image, numpy array or path (converted to grayscale)
        boxes: iterable of (x0, y0, x1, y1) in pixels of `image`
        modes: subset of ("ctx", "word"); default both, averaged (the evaluated configuration)
        """
        if isinstance(image, (str, os.PathLike)):
            image = Image.open(image)
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        im = image.convert("L")
        boxes = [tuple(float(v) for v in b) for b in boxes]
        if not boxes:
            return np.zeros(0, dtype=np.float32)
        modes = modes or list(self.members)
        per_mode = []
        for mode in modes:
            X = self._crops(im, boxes, mode)
            ps = []
            for m in self.members[mode]:
                out = []
                for i in range(0, len(X), batch_size):
                    xb = self._to_input(X[i : i + batch_size].to(self.device), mode)
                    if self.device.type == "cuda":
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out.append(m(xb).float().softmax(1)[:, 1].cpu())
                    else:
                        out.append(m(xb).softmax(1)[:, 1])
                ps.append(torch.cat(out).numpy())
            per_mode.append(np.mean(ps, 0))
        return np.mean(per_mode, 0).astype(np.float32)

    def classify(self, image, boxes, threshold=0.5, **kw):
        """List of 'handwritten' / 'printed' labels, one per box."""
        return ["handwritten" if p > threshold else "printed" for p in self.predict(image, boxes, **kw)]


def textract_words(textract_json, image_size, skip_rotated=True):
    """WORD blocks of an AWS Textract response as dicts with a pixel box.

    The model was trained and evaluated on upright words only: with skip_rotated, words whose baseline is rotated
    >= 45 degrees, or tall narrow boxes of 3+ characters (vertical text), get 'supported': False.
    """
    if isinstance(textract_json, (str, os.PathLike)):
        textract_json = json.load(open(textract_json))
    W, H = image_size
    out = []
    for b in textract_json.get("Blocks", []):
        if b.get("BlockType") != "WORD":
            continue
        bb = b["Geometry"]["BoundingBox"]
        x0, y0 = max(0, bb["Left"] * W), max(0, bb["Top"] * H)
        x1, y1 = min(W, (bb["Left"] + bb["Width"]) * W), min(H, (bb["Top"] + bb["Height"]) * H)
        ok = x1 - x0 >= 4 and y1 - y0 >= 4
        if skip_rotated and ok:
            p = b["Geometry"].get("Polygon")
            if p:
                ang = math.degrees(math.atan2((p[1]["Y"] - p[0]["Y"]) * H, (p[1]["X"] - p[0]["X"]) * W))
                ok = abs(ang) < 45
            ok = ok and not (len(b.get("Text", "")) >= 3 and (y1 - y0) > 1.5 * (x1 - x0))
        out.append(
            {
                "id": b["Id"],
                "text": b.get("Text", ""),
                "box": (x0, y0, x1, y1),
                "supported": ok,
                "textract": b.get("TextType"),
            }
        )
    return out
