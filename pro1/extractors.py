"""The four feature extractors of the PRO1 comparison behind one interface (no ROS needed).

Each extractor takes a grey uint8 image (540 x 720, HILTI cam0) and returns keypoints (N x 2, pixels, u = column),
scores (N) and descriptors (N x D). Every extractor keeps at most MAX_KP keypoints, the budget of the filter.

- ORB: OpenCV, the filter's settings (FAST threshold 10, 8 levels, scale 1.2), 32-byte binary descriptor, CPU.
- SuperPoint: LightGlue implementation, official Magic Leap weights, 256-float descriptor, GPU.
- ALIKED-n16: LightGlue implementation (pure PyTorch), official weights, 128-float descriptor, GPU.
- RDD v3: official repository (https://github.com/xtcpete/rdd, branch v3), weights RDD-v3.pth, 256-float
  descriptor, GPU. Set RDD_DIR to the clone (weights in RDD_DIR/weights). Without a CUDA compiler the deformable
  attention runs in its PyTorch form, which keeps the samples of all five feature levels in memory at once and does
  not fit a 6 GB GPU at 720 x 540; it is replaced here by a version that adds the levels one at a time (same
  arithmetic; see check_rdd_patch).
"""
import os
import pathlib
import sys
import time

import cv2
import numpy as np

MAX_KP = 600
NAMES = ["orb", "superpoint", "aliked", "rdd"]
LABEL = {"orb": "ORB", "superpoint": "SuperPoint", "aliked": "ALIKED", "rdd": "RDD"}


class Orb:
    name, binary, device = "orb", True, "cpu"

    def __init__(self, max_kp=MAX_KP):
        self.det = cv2.ORB_create(nfeatures=max_kp, scaleFactor=1.2, nlevels=8, fastThreshold=10)

    def __call__(self, image):
        kps, desc = self.det.detectAndCompute(image, None)
        if not kps:
            return np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros((0, 32), np.uint8)
        return np.array([k.pt for k in kps], np.float32), np.array([k.response for k in kps], np.float32), desc

    def sync(self):
        pass


class _Torch:
    binary, device = False, "cuda"

    def sync(self):
        self.torch.cuda.synchronize()


class SuperPointX(_Torch):
    name = "superpoint"

    def __init__(self, max_kp=MAX_KP):
        import torch
        from lightglue import SuperPoint
        self.torch = torch
        # detection threshold 0: the keypoint budget, not a score threshold, decides how many are kept
        self.model = SuperPoint(max_num_keypoints=max_kp, detection_threshold=0.0).eval().cuda()

    def __call__(self, image):
        torch = self.torch
        x = torch.from_numpy(image).float().div(255.0)[None, None].cuda()
        with torch.no_grad():
            out = self.model({"image": x})
        return (out["keypoints"][0].cpu().numpy().astype(np.float32), out["keypoint_scores"][0].cpu().numpy().astype(np.float32),
                out["descriptors"][0].cpu().numpy().astype(np.float32))


class AlikedX(_Torch):
    name = "aliked"

    def __init__(self, max_kp=MAX_KP):
        import torch
        from lightglue import ALIKED
        self.torch = torch
        self.model = ALIKED(model_name="aliked-n16", max_num_keypoints=max_kp, detection_threshold=0.0).eval().cuda()

    def __call__(self, image):
        torch = self.torch
        x = torch.from_numpy(image).float().div(255.0)[None].cuda()
        with torch.no_grad():
            out = self.model.extract(x.repeat(3, 1, 1), resize=None)
        return (out["keypoints"][0].cpu().numpy().astype(np.float32), out["keypoint_scores"][0].cpu().numpy().astype(np.float32),
                out["descriptors"][0].cpu().numpy().astype(np.float32))


def ms_deform_attn_levelwise(value, value_spatial_shapes, sampling_locations, attention_weights):
    """RDD's ms_deform_attn_core_pytorch with the sum over levels done level by level (no stack of all levels)."""
    import torch.nn.functional as F
    n, _, m, d = value.shape
    _, lq, m, nl, p, _ = sampling_locations.shape
    values = value.split([h * w for h, w in value_spatial_shapes], dim=1)
    grids = 2 * sampling_locations - 1
    aw = attention_weights.transpose(1, 2).reshape(n * m, 1, lq, nl, p)
    out = None
    for lid, (h, w) in enumerate(value_spatial_shapes):
        v = values[lid].flatten(2).transpose(1, 2).reshape(n * m, d, h, w)
        g = grids[:, :, :, lid].transpose(1, 2).flatten(0, 1)
        s = F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False)  # n*m, d, lq, p
        c = (s * aw[:, :, :, lid, :]).sum(-1)
        out = c if out is None else out + c
    return out.view(n, m * d, lq).transpose(1, 2).contiguous()


def _rdd_dir():
    if "RDD_DIR" not in os.environ:
        raise SystemExit("set RDD_DIR to a clone of https://github.com/xtcpete/rdd (branch v3) with weights/RDD-v3.pth")
    return pathlib.Path(os.environ["RDD_DIR"])


def _rdd_modules():
    p = str(_rdd_dir())
    if p not in sys.path:
        sys.path.insert(0, p)
    import src.RDD as R
    import src.models.ops.modules.ms_deform_attn as A
    from src.config.default import get_cfg_defaults
    from src.utils import lower_config
    return R, A, get_cfg_defaults, lower_config


class RddX(_Torch):
    name = "rdd"

    def __init__(self, max_kp=MAX_KP, levelwise=True):
        import torch
        import warnings
        warnings.filterwarnings("ignore")
        R, A, get_cfg_defaults, lower_config = _rdd_modules()
        if levelwise:
            A.ms_deform_attn_core_pytorch = ms_deform_attn_levelwise
        self.torch = torch
        cfg = lower_config(get_cfg_defaults())["rdd"]
        cfg["descriptor"]["pretrain_backbone"] = False  # the full weights below replace the backbone weights
        cfg["top_k"] = max_kp
        # the repository's threshold 0.1 is kept: RDD then decides itself how many of the 600 it can find
        self.model = R.build(cfg, weights=str(_rdd_dir() / "weights/RDD-v3.pth")).cuda()
        self.model.eval()  # RDD.eval() returns None, so it is not chained

    def __call__(self, image):
        torch = self.torch
        x = torch.from_numpy(image).float().div(255.0)[None, None].repeat(1, 3, 1, 1).cuda()
        out = self.model.extract(x)[0]
        return (out["keypoints"].cpu().numpy().astype(np.float32), out["scores"].cpu().numpy().astype(np.float32),
                out["descriptors"].cpu().numpy().astype(np.float32))


def make(name, max_kp=MAX_KP):
    return {"orb": Orb, "superpoint": SuperPointX, "aliked": AlikedX, "rdd": RddX}[name](max_kp)


def timed(ext, image):
    t = time.perf_counter()
    out = ext(image)
    ext.sync()
    return out, (time.perf_counter() - t) * 1000.0


def check_rdd_patch(image, size=(256, 192)):
    """Same RDD output with the repository's attention and the level-wise one, on a reduced image that fits both."""
    import torch
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    a = RddX(levelwise=False)
    ka, sa, da = a(small)
    del a
    torch.cuda.empty_cache()
    b = RddX(levelwise=True)
    kb, sb, db = b(small)
    same_n = len(ka) == len(kb)
    return {"keypoints_original": len(ka), "keypoints_levelwise": len(kb), "same_count": same_n,
            "max_kp_diff_px": float(np.abs(ka - kb).max()) if same_n and len(ka) else None,
            "max_desc_diff": float(np.abs(da - db).max()) if same_n and len(ka) else None}
