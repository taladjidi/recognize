"""Write python/data/unrecognisable_face.json: the recognition model's embedding of a black crop.

Faces with no usable identity (blur, occlusion, non-faces) embed close to this direction;
python/clustering.py keeps them out of clusters. Rerun when the recognition model changes.

usage: unrecognisable_face.py [--model PATH] [--out PATH]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = REPO / "models" / "insightface" / "models" / "buffalo_l" / "w600k_r50.onnx"  # daemon's model
DEFAULT_OUT = REPO / "python" / "data" / "unrecognisable_face.json"
CROP = 112  # pixels, side of the aligned face the model reads (insightface arcface_onnx)
BLACK = -1.0  # pixel value 0 after insightface's (x - 127.5) / 127.5 for this model
DECIMALS = 6  # kept per component; cosine error below 1e-5


def embed_black(model):
    """Unit embedding [512] of an all-black crop."""
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    blob = np.full((1, 3, CROP, CROP), BLACK, dtype=np.float32)
    vector = session.run(None, {session.get_inputs()[0].name: blob})[0][0]
    return vector / np.linalg.norm(vector)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    vector = embed_black(args.model)
    args.out.write_text(json.dumps([round(float(v), DECIMALS) for v in vector]) + "\n")
    print(f"wrote {args.out} ({len(vector)} components)")


if __name__ == "__main__":
    main()
