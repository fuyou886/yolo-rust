"""Optional. Produce independent CPU reference outputs with LiteRT."""
import hashlib
from pathlib import Path
import numpy as np
from ai_edge_litert.interpreter import Interpreter

root = Path(__file__).resolve().parents[1]
model = root / "assets/dawan320.tflite"
if hashlib.sha256(model.read_bytes()).hexdigest() != "7cb66fdf65a66af6426661ff29e50c29b7722289f2295c4c17672c4fde9722e6":
    raise ValueError("unexpected model")
engine = Interpreter(model_path=str(model), num_threads=1)
engine.allocate_tensors()
y, x = np.indices((320, 320), dtype=np.uint32)
i = np.arange(320 * 320 * 3, dtype=np.uint32)
cases = {
    "black": np.zeros((320, 320, 3), dtype=np.uint8),
    "gradient": np.stack([x % 256, y % 256, (x + 3*y) % 256], axis=-1),
    "texture": (((i * 2654435761) ^ (i >> 4)) >> 24).reshape(320, 320, 3),
}
for name, img in cases.items():
    data = img.astype(np.float32) * np.float32(1.0/255)
    engine.set_tensor(0, data[None])
    engine.invoke()
    out = engine.get_tensor(548)
    assert out.shape == (1, 11, 2100) and np.isfinite(out).all()
    out.astype("<f4").tofile(root / f"assets/{name}.f32le")
    print(name, out[0, :4, 0], "max score", out[0, 4:].max())
