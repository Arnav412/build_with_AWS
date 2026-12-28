"""Pure-Python inference for the exported model (no numpy / scikit-learn)."""
import math
import struct


def _f32(x: float) -> float:
    # scikit-learn trees compare float32 inputs; do the same to match exactly.
    return struct.unpack("f", struct.pack("f", x))[0]


def predict_proba(model: dict, row: dict) -> dict:
    """Return {class: probability} for one feature row."""
    x = [float(row[name]) for name in model["features"]]
    classes = model["classes"]
    if model["kind"] == "logistic":
        z = [(v - m) / s for v, m, s in zip(x, model["mean"], model["scale"])]
        logits = [sum(c * v for c, v in zip(coef, z)) + b
                  for coef, b in zip(model["coef"], model["intercept"])]
        top = max(logits)
        exp = [math.exp(v - top) for v in logits]
        return {c: e / sum(exp) for c, e in zip(classes, exp)}

    x = [_f32(v) for v in x]
    totals = [0.0] * len(classes)
    for nodes in model["trees"]:
        node = nodes[0]
        # Split nodes are [feature, threshold, left, right]; leaves hold 3 probabilities.
        while len(node) == 4:
            feature, threshold, left, right = node
            node = nodes[left if x[feature] <= threshold else right]
        totals = [t + p for t, p in zip(totals, node)]
    return {c: t / len(model["trees"]) for c, t in zip(classes, totals)}
