import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from age_pipeline import decode_image, YuNetDetector
from mivolo import MiVOLO, MODEL, SHA256


def collect(graph):
    graph.graph.output.append(next(value for value in graph.graph.value_info if value.name == "select"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])
    del graph.graph.output[-1]
    detector = YuNetDetector()
    cv2.setNumThreads(1)
    with open("age-trained.predictions.csv") as source:
        seen = {row["sample_digest"] for row in csv.DictReader(source)}
    groups = [[] for _ in range(6)]
    with ZipFile("utk.zip") as archive:
        names = sorted(name for name in archive.namelist() if name.endswith(".jpg"))
        np.random.default_rng(42).shuffle(names)
        for name in names:
            label = Path(name).name.split("_")[0]
            if not label.isdigit() or int(label) > 116:
                continue
            age = int(label)
            group = groups[np.searchsorted([13, 20, 35, 50, 65], age, side="right")]
            if len(group) >= 50:
                continue
            data = archive.read(name)
            digest = hashlib.sha256(data).hexdigest()[:16]
            if digest in seen:
                continue
            seen.add(digest)
            image = decode_image(data)
            boxes = detector.detect(image)
            if len(boxes) != 1:
                continue
            left, top, width, height = boxes[0]
            tensor = MiVOLO.prepare(image[top:top+height, left:left+width])
            pred, embedding = session.run(["age", "select"], {"faces_bodies": tensor})
            group.append(np.r_[age, pred.item(), embedding[0]])
            count = sum(map(len, groups))
            if count % 25 == 0:
                print(count, flush=True)
            if count == 300:
                break
    if min(map(len, groups)) != 50:
        raise ValueError("Incomplete sample")
    return np.asarray(groups, dtype=float)


def train(samples, graph):
    import torch
    from safetensors.numpy import load_file

    torch.set_num_threads(1)
    original = load_file("models/original.safetensors")
    params = {item.name: item for item in graph.graph.initializer}
    for suffix in ("weight", "bias"):
        name = "mivolo.model.head." + suffix
        np.testing.assert_array_equal(original[name], numpy_helper.to_array(params["m." + name]))

    def split(start, stop):
        rows = samples[:, start:stop].reshape(-1, 386)
        inputs = torch.tensor(np.column_stack((rows[:, 2:], np.ones(len(rows)))))
        return inputs, torch.tensor(rows[:, 0] - rows[:, 1])

    inputs, target = split(0, 30)
    valid, residual = split(30, 40)
    test, held = split(40, 50)
    candidates = []
    for strength in (10, 100, 500, 2000, 10000):
        delta = torch.zeros(385, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([delta], max_iter=100, line_search_fn="strong_wolfe")

        def objective():
            optimizer.zero_grad()
            loss = torch.nn.functional.huber_loss(inputs @ delta, target, delta=3, reduction="sum")
            loss = loss + strength * delta.square().sum() / 2
            loss.backward()
            return loss

        optimizer.step(objective)
        score = (valid @ delta.detach() - residual).abs().mean().item()
        candidates.append((score, strength, delta.detach()))
    score, strength, best = min(candidates, key=lambda trial: trial[0])
    for suffix, change in (("weight", best[:-1]), ("bias", best[-1])):
        name = "m.mivolo.model.head." + suffix
        values = numpy_helper.to_array(params[name]).copy()
        values[2] += change.numpy() / 122
        params[name].CopyFrom(numpy_helper.from_array(values, name))
    onnx.checker.check_model(graph)
    onnx.save(graph, "models/mivolo-tuned.onnx")
    errors = (test @ best - held).abs()
    report = dict(train=180, validation=60, test=60, penalty=strength,
                  validation_before=residual.abs().mean().item(), validation_after=score,
                  before=held.abs().mean().item(), after=errors.mean().item(),
                  band_before=held.abs().reshape(6, 10).mean(1).tolist(),
                  band_after=errors.reshape(6, 10).mean(1).tolist())
    print(report)
    Path("tuning.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    if hashlib.file_digest(MODEL.open("rb"), "sha256").hexdigest() != SHA256:
        raise ValueError("Unexpected base model")
    graph = onnx.load(MODEL)
    train(collect(graph), graph)
