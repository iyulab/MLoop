"""Answer pictures from an exported image classifier's head, without MLoop.

    python image_head.py out/model.onnx.json <encoder.onnx> <picture-folder>

`mloop export onnx` of an image classifier trained through an image encoder writes the head as
`model.onnx` and a manifest (`manifestVersion` 2) that names the encoder and writes down every step
from a picture to the head's input. This reads those two files and the encoder's graph - Pillow,
numpy and ONNX Runtime, nothing of MLoop - checks itself against the manifest's conformance samples,
and prints one line per picture: path, answer, probability.
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

# The rule-made pictures of `encoder.conformance`, by name: the manifest states each rule in words (`pixels`).
RULES = {
    "bands-320x272": lambda x, y: ((3 * x + 5 * y) % 256, (x ^ y) % 256, ((x * x + y * y) // 16) % 256),
    "weave-150x301": lambda x, y: ((7 * x + y) % 256, (x * y) % 256, 255 - ((x + 2 * y) % 256)),
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main(manifest_path, encoder_path, folder):
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("manifestVersion") != 2 or "encoder" not in manifest:
        sys.exit("This manifest is not of a head that reads an encoder's vectors; score.py reads the others.")
    encoder, pre = manifest["encoder"], manifest["encoder"]["preprocessing"]
    head_path = os.path.join(os.path.dirname(manifest_path), manifest["onnxFile"])

    with open(head_path, "rb") as f:
        if sha256(f.read()) != manifest["onnxSha256"]:
            sys.exit("model.onnx is not the file the manifest names.")
    if encoder.get("sha256"):
        with open(encoder_path, "rb") as f:
            if sha256(f.read()) != encoder["sha256"]:
                sys.exit(f"The encoder file is not the one the head was trained with ({encoder['id']}, sha256 {encoder['sha256']}).")

    encode = ort.InferenceSession(encoder_path, providers=["CPUExecutionProvider"])
    head = ort.InferenceSession(head_path, providers=["CPUExecutionProvider"])
    mean, std = np.array(pre["mean"], np.float32), np.array(pre["std"], np.float32)

    def cropped(image):
        """Steps 1-3: RGB, resize (Pillow's bicubic is the arithmetic the manifest names), centre crop."""
        image = image.convert("RGB")
        width, height = image.size
        edge, crop = pre["shortestEdge"], pre["cropSize"]
        if pre["resize"] == "square":
            size = (edge, edge)
        elif width <= height:
            size = (edge, int(height * edge / width))
        else:
            size = (int(width * edge / height), edge)
        image = image.resize(size, Image.BICUBIC)
        left, top = (size[0] - crop) // 2, (size[1] - crop) // 2
        return np.asarray(image.crop((left, top, left + crop, top + crop)), dtype=np.uint8)

    def vector(pixels):
        """Steps 4-5, the encoder, pooling, normalization."""
        tensor = ((pixels.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)
        output = encode.run([encoder["outputName"]], {encoder["inputName"]: tensor[None]})[0]
        pooled = output[0, 0] if encoder["pooling"] == "first-token" else output[0]
        return (pooled / np.linalg.norm(pooled)).astype(np.float32)

    def score(embedding):
        return head.run([manifest["outputs"][0]["name"]], {manifest["inputs"][0]["name"]: embedding[None]})[0][0]

    # Before any answer: does this implementation of the path give what the exporter's gave?
    for sample in encoder.get("conformance") or []:
        rule = RULES.get(sample["name"])
        if rule is None:
            continue
        rgb = np.array([[rule(x, y) for x in range(sample["width"])] for y in range(sample["height"])], dtype=np.uint8)
        if sha256(rgb.tobytes()) != sample["rgbSha256"]:
            sys.exit(f"{sample['name']}: the picture built from the rule is not the manifest's.")
        pixels = cropped(Image.fromarray(rgb))
        if sha256(pixels.tobytes()) != sample["croppedRgbSha256"]:
            sys.exit(f"{sample['name']}: the resize and crop here give other pixels than the manifest's.")
        embedding = vector(pixels)
        # float32 results of a runtime: close, not bit for bit.
        if np.abs(embedding - np.array(sample["embedding"], np.float32)).max() > 1e-4:
            sys.exit(f"{sample['name']}: the encoder here gives another vector than the manifest's.")
        if sample.get("score") and np.abs(score(embedding) - np.array(sample["score"], np.float32)).max() > 1e-4:
            sys.exit(f"{sample['name']}: the head here gives another score than the manifest's.")

    classes = manifest["label"]["classes"]
    extensions = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")
    for path in sorted(p for p in glob.glob(os.path.join(folder, "**", "*"), recursive=True) if p.lower().endswith(extensions)):
        with Image.open(path) as image:
            probabilities = score(vector(cropped(image)))
        best = int(probabilities.argmax())
        print(f"{path},{classes[best]},{probabilities[best]:.6f}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
