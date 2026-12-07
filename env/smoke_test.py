"""Verify the shuangxing environment without reading project data."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    versions = {}
    for distribution, module in [
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("pillow", "PIL"),
        ("matplotlib", "matplotlib"),
        ("pyyaml", "yaml"),
        ("tqdm", "tqdm"),
        ("pydantic", "pydantic"),
        ("jsonlines", "jsonlines"),
        ("jsonschema", "jsonschema"),
        ("psutil", "psutil"),
        ("pytest", "pytest"),
        ("opencv-python-headless", "cv2"),
        ("pandas", "pandas"),
        ("threadpoolctl", "threadpoolctl"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
    ]:
        importlib.import_module(module)
        versions[distribution] = importlib.metadata.version(distribution)

    import cv2
    import matplotlib
    import numpy as np
    import torch
    import torch.nn.functional as functional
    import torchvision
    from PIL import Image
    from scipy.optimize import least_squares, linear_sum_assignment
    from scipy.spatial.transform import Rotation

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row, column = linear_sum_assignment([[9.0, 1.0], [2.0, 8.0]])
    assert np.array_equal(row, [0, 1])
    assert np.array_equal(column, [1, 0])
    fitted = least_squares(lambda x: np.array([x[0] - 3.0]), [0.0])
    np.testing.assert_allclose(fitted.x, [3.0], atol=1e-7)
    rotation = Rotation.from_rotvec([0.1, 0.2, -0.05]).as_matrix()
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-14)

    # Exercise the normalized five-point entry point needed by the plan.
    points = np.array([
        [-0.3, -0.2, 3.0],
        [0.4, -0.1, 4.0],
        [-0.2, 0.5, 5.0],
        [0.6, 0.3, 6.0],
        [0.1, -0.6, 4.5],
    ])
    translated = points @ rotation.T + np.array([0.2, 0.03, 0.01])
    points_a = np.ascontiguousarray(points[:, :2] / points[:, 2:])
    points_b = np.ascontiguousarray(translated[:, :2] / translated[:, 2:])
    essential, _ = cv2.findEssentialMat(
        points_a, points_b, np.eye(3), method=cv2.RANSAC, threshold=1e-6
    )
    assert essential is not None and essential.shape[1] == 3
    assert essential.shape[0] % 3 == 0 and np.isfinite(essential).all()

    with TemporaryDirectory(prefix="shuangxing_smoke_") as directory:
        temporary = Path(directory)
        pixels = np.arange(64, dtype=np.uint16).reshape(8, 8) * 512
        np.savez_compressed(temporary / "pixels.npz", images=pixels)
        with np.load(temporary / "pixels.npz", allow_pickle=False) as bundle:
            assert bundle["images"].dtype == np.uint16
            np.testing.assert_array_equal(bundle["images"], pixels)
        Image.fromarray(pixels).save(temporary / "pixels.png")
        np.testing.assert_array_equal(np.array(Image.open(temporary / "pixels.png")), pixels)
        figure, axes = plt.subplots()
        axes.plot([0, 1], [0, 1])
        figure.savefig(temporary / "headless.png")
        plt.close(figure)
        assert (temporary / "headless.png").stat().st_size > 0

    assert torch.cuda.is_available(), "PyTorch cannot access the GPU"
    torch.manual_seed(20261117)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cpu_matrix = torch.randn(128, 128)
    gpu_matrix = cpu_matrix.cuda()
    torch.testing.assert_close(
        (gpu_matrix @ gpu_matrix.T).cpu(), cpu_matrix @ cpu_matrix.T,
        rtol=2e-4, atol=2e-4,
    )
    source = torch.randn(2, 1, 32, 32)
    kernel = torch.randn(1, 1, 5, 5)
    expected = functional.conv2d(source, kernel, padding=2)
    actual = functional.conv2d(source.cuda(), kernel.cuda(), padding=2).cpu()
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
    boxes = torch.tensor([[0.0, 0.0, 2.0, 2.0], [0.1, 0.1, 2.1, 2.1]], device="cuda")
    scores = torch.tensor([0.9, 0.8], device="cuda")
    assert torchvision.ops.nms(boxes, scores, 0.5).cpu().tolist() == [0]
    np.testing.assert_array_equal(torch.from_numpy(np.arange(5)).numpy(), np.arange(5))
    torch.cuda.synchronize()

    report = {
        "status": "passed",
        "python": platform.python_version(),
        "executable": sys.executable,
        "versions": versions,
        "cuda_available": True,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "checks": [
            "all_dependency_imports",
            "scipy_assignment_optimization_rotation",
            "opencv_five_point_solver",
            "uint16_npz_png_roundtrip",
            "matplotlib_headless",
            "cuda_matrix_multiply",
            "cuda_convolution",
            "torchvision_cuda_nms",
            "numpy_torch_bridge",
        ],
    }
    target = Path(__file__).resolve().with_name("validation.json")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
