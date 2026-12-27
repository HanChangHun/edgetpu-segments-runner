# SegmentsRunner detection, profiling and tests

[SegmentsRunner](../README.md)

## Installation

Use a Python 3.9 environment with PyCoral, TensorFlow Lite and the Edge TPU runtime
for real models. The [package settings](../pyproject.toml) include a legacy HTTP index
for uv. Install dependencies from trusted HTTPS sources or verified local wheels.

```sh
git clone https://github.com/HanChangHun/edgetpu-segments-runner.git
cd edgetpu-segments-runner
python -m pip install .
```

The distribution name is `segments-runner`. Import it as `segments_runner`.
If your package source already provides a compatible build, install it with
`python -m pip install segments-runner`. With uv, use `uv --no-config pip install .`
in a prepared environment to skip the legacy project index configuration.

## Execution and profiling

Pass a non-empty sequence of model paths in execution order. Each input
after the first segment must match an earlier output by tensor name.
The default image is the [bundled parrot](../src/segments_runner/test_data/parrot.jpg).
Pass `input_file` to use a different image.
If a delegate path contains `_ce`, supply the base model names. The runner
opens the corresponding `_c` and `_e` files and caches each segment once.

`invoke_all()` runs the whole chain. For scheduling one segment at a time,
`invoke_and_next()` returns `0` while segments remain and `1` after the
last segment, resetting the index for the next image. `invoke_idx(i, profile=True)`
returns input transfer, execution, and output transfer times in milliseconds.

### Classification

Replace the example paths with your own two classification segments, labels and input image.

```python
from pathlib import Path
from segments_runner import SegmentsRunner

# Paths to two classification model segments and a label file
model_paths = [
    Path("model_segment1.tflite"),
    Path("model_segment2.tflite")
]
labels_path = "labels.txt"

# Initialize the runner
runner = SegmentsRunner(
    model_paths=model_paths,
    labels_path=labels_path,
    input_file="test_image.jpg"
)

# Invoke all segments
runner.invoke_all(task="classification")

# Retrieve classification results
results = runner.get_result(top_n=3)  # Top 3 classes
print("Classification Results:", results)
```

### Detection

Supply your own detection segments, label file and image. Set `task="detection"` for input preparation and `detection=True` when reading the results.

```python
from pathlib import Path
from segments_runner import SegmentsRunner

# Paths to two detection model segments and a COCO label file
model_paths = [
    Path("detection_segment1.tflite"),
    Path("detection_segment2.tflite")
]
labels_path = "coco_labels.txt"

# Initialize the runner
runner = SegmentsRunner(
    model_paths=model_paths,
    labels_path=labels_path,
    input_file="sample_image.jpg"
)

# Invoke all segments for detection
runner.invoke_all(task="detection")

# Retrieve detection results with a threshold
detection_results = runner.get_result(
    detection=True,
    score_threshold=0.5
)

# Print detected objects
for obj in detection_results:
    label_name = runner.labels.get(obj.id, obj.id)
    print(f"Detected {label_name} with score {obj.score:.2f} at {obj.bbox}")
```

## Offline tests

Run `python -B -m pytest -p no:cacheprovider tests/test_pure_logic.py tests/test_runner.py` from the project root with
pytest, NumPy, and Pillow available. Mock interpreters exercise segment
execution, caching, and result handling without models or a device. The
PyCoral geometry checks and sample image check require their respective
dependencies. Running real models requires PyCoral and TensorFlow Lite.
