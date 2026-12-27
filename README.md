# SegmentsRunner

Run a sequence of TensorFlow Lite model segments on an Edge TPU for image classification or object detection.

Install with `python -m pip install .` on Python 3.9 with access to PyCoral and the TensorFlow Lite runtime. From the repository root, classify the bundled parrot image with the [MobileNet V2 segments](models/).

```python
from segments_runner import SegmentsRunner

paths = [f"models/mobilenet_v2_segment_{i}_of_3_edgetpu.tflite" for i in range(3)]
runner = SegmentsRunner(paths)
runner.invoke_all(task="classification")
print(runner.get_result(top_n=3))
```

Supply segments in execution order. Each later input must match an earlier output by tensor name.

[Detection, profiling and offline tests](docs/README-details.md)
