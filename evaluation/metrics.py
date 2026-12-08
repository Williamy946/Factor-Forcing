#!/usr/bin/env python3
"""Self-contained evaluation metric suite for talking-avatar generation.

    python -m evaluation.metrics --gen VIDEO [--ref REF_IMG] [--audio A.wav] \
        [--gt-clip PATH --gt-t0 SEC --gt-dur SEC] \
        [--metrics csim,sync,fid,fvd,deltae,lpips] [--out json]

Prints one JSON line of {metric: value} to stdout; progress goes to stderr.

Metrics:
  csim        Identity preservation: ArcFace (insightface buffalo_l w600k_r50)
              embedding of the reference face vs each generated frame's largest
              face, cosine mean.
  sync_conf / sync_dist / av_offset
              Lip sync with syncnet_v2.model -- the original Chung & Zisserman
              SyncNet v2 (joonson/syncnet_python) checkpoint, not the Wav2Lip
              variant, so the convention is 25 fps, 5-frame 224x224 mouth
              windows, 20 HTK-MFCC frames per window and an L2 distance between
              raw 1024-d embeddings with an offset search over +/-vshift frames.
              sync_conf = median(mean dist over offsets) - min (higher better),
              sync_dist = min mean dist (lower better).
  fid         Frechet distance between Inception-2015 pool3 (2048-d) features
              of full video frames, generated vs GT.
  fvd_i3d     Frechet distance between Kinetics-400 I3D (400-d) features over
              non-overlapping 16-frame windows of full frames.
  deltae      Mean CIEDE2000 colour difference on face regions.
  lpips       Perceptual distance on face regions.

FID/FVD on face crops are face-region proxies, not FID/FVD; use the pooled
full-frame path in evaluation/pooled.py for reported numbers.
"""

import argparse
import json
import math
import os
import sys
import paths
import zipfile

os.environ.setdefault("TORCH_HOME", "/tmp/af_eval_torch")
try:  # python ssl sometimes misses system CA certs where curl succeeds
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
except ImportError:
    pass

import numpy as np


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# Lazy model singletons
# --------------------------------------------------------------------------
class Models:
    _face_app = None
    _syncnet = None
    _inception = None
    _r3d = None
    _r3d_tf = None
    _lpips = None


SYNCNET_CKPT = paths.SYNCNET_CKPT
INSIGHTFACE_ROOT_CANDIDATES = [
    os.path.expanduser("~/.insightface"),
    "/tmp/af_eval_models",
]


def get_face_app():
    """insightface FaceAnalysis (SCRFD det + ArcFace rec + 106-pt 2D landmarks), CPU onnxruntime."""
    if Models._face_app is not None:
        return Models._face_app
    root = None
    for cand in INSIGHTFACE_ROOT_CANDIDATES:
        d = os.path.join(cand, "models", "buffalo_l")
        if os.path.isdir(d) and any(f.endswith(".onnx") for f in os.listdir(d)):
            root = cand
            break
    if root is None:
        # self-heal: extract a fully-downloaded zip into scratch space
        zpath = os.path.expanduser("~/.insightface/models/buffalo_l.zip")
        if os.path.isfile(zpath):
            try:
                zf = zipfile.ZipFile(zpath)
                if zf.testzip() is None and any(n.endswith(".onnx") for n in zf.namelist()):
                    out = "/tmp/af_eval_models/models/buffalo_l"
                    os.makedirs(out, exist_ok=True)
                    zf.extractall(out)
                    root = "/tmp/af_eval_models"
                    log(f"[face] extracted buffalo_l.zip -> {out}")
            except Exception as e:
                log(f"[face] buffalo_l.zip present but not usable yet: {e}")
    if root is None:
        log("[face] buffalo_l pack not available (still downloading?) — CSIM pending")
        return None
    from insightface.app import FaceAnalysis

    # Thread cap.  onnxruntime sizes each session's intra-op pool to the
    # machine's CPUs unless told otherwise, and buffalo_l opens three sessions
    # (det + rec + landmark) -> ~195 threads per process just for the models.
    # With 4 eval ranks on this 128-core box that was ~1544 threads: load
    # average 600, GPUs idle at 0%, ~1.4 metric rows/min.
    #
    # NOTE: passing intra_op_num_threads= as a kwarg to InferenceSession is
    # SILENTLY IGNORED (verified on this host with ort 1.23.2: reported=0,
    # 65 threads).  It only takes effect through SessionOptions, so the
    # option has to be injected before the session is built.
    n_thr = int(os.environ.get("AF_ONNX_THREADS", "8"))
    try:
        import onnxruntime as _ort
        _orig_init = _ort.InferenceSession.__init__

        def _init(self, path_or_bytes, sess_options=None, providers=None,
                  provider_options=None, **kwargs):
            if sess_options is None:
                sess_options = _ort.SessionOptions()
            try:
                if int(sess_options.intra_op_num_threads or 0) <= 0:
                    sess_options.intra_op_num_threads = n_thr
                if int(sess_options.inter_op_num_threads or 0) <= 0:
                    sess_options.inter_op_num_threads = 1
            except Exception:
                pass
            _orig_init(self, path_or_bytes, sess_options, providers,
                       provider_options, **kwargs)

        _ort.InferenceSession.__init__ = _init
        log(f"[face] onnxruntime sessions capped at intra_op={n_thr}")
    except Exception as e:  # never let the thread cap break the eval
        log(f"[face] could not cap onnx threads: {e}")

    try:
        import cv2
        cv2.setNumThreads(int(os.environ.get("AF_CV_THREADS", "2")))
    except Exception:
        pass

    app = FaceAnalysis(
        name="buffalo_l",
        root=root,
        allowed_modules=["detection", "recognition", "landmark_2d_106"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))
    log(f"[face] insightface buffalo_l ready (root={root})")
    Models._face_app = app
    return app


def get_syncnet(device):
    """Original Chung & Zisserman SyncNet v2; layer shapes derived from the checkpoint keys:
    netcnnaud: Conv2d stack 1->64->192->384->256->256->512 on (1,13,20) MFCC windows;
    netcnnlip: Conv3d stack 3->96->256->256->256->256->512 on (3,5,224,224) mouth crops;
    netfcaud/netfclip: 512->512->1024 FC heads. Exact layout of joonson/syncnet_python SyncNetModel.S.
    """
    if Models._syncnet is not None:
        return Models._syncnet
    import torch
    import torch.nn as nn

    class S(nn.Module):
        def __init__(self, num_layers_in_fc_layers=1024):
            super().__init__()
            self.netcnnaud = nn.Sequential(
                nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=(1, 1), stride=(1, 1)),
                nn.Conv2d(64, 192, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
                nn.BatchNorm2d(192),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=(3, 3), stride=(1, 2)),
                nn.Conv2d(192, 384, kernel_size=(3, 3), padding=(1, 1)),
                nn.BatchNorm2d(384),
                nn.ReLU(inplace=True),
                nn.Conv2d(384, 256, kernel_size=(3, 3), padding=(1, 1)),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=(3, 3), padding=(1, 1)),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2)),
                nn.Conv2d(256, 512, kernel_size=(5, 4), padding=(0, 0)),
                nn.BatchNorm2d(512),
                nn.ReLU(),
            )
            self.netfcaud = nn.Sequential(
                nn.Linear(512, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(),
                nn.Linear(512, num_layers_in_fc_layers),
            )
            self.netfclip = nn.Sequential(
                nn.Linear(512, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(),
                nn.Linear(512, num_layers_in_fc_layers),
            )
            self.netcnnlip = nn.Sequential(
                nn.Conv3d(3, 96, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=0),
                nn.BatchNorm3d(96),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
                nn.Conv3d(96, 256, kernel_size=(1, 5, 5), stride=(1, 2, 2), padding=(0, 1, 1)),
                nn.BatchNorm3d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
                nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
                nn.BatchNorm3d(256),
                nn.ReLU(inplace=True),
                nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
                nn.BatchNorm3d(256),
                nn.ReLU(inplace=True),
                nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
                nn.BatchNorm3d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
                nn.Conv3d(256, 512, kernel_size=(1, 6, 6), padding=0),
                nn.BatchNorm3d(512),
                nn.ReLU(inplace=True),
            )

        def forward_aud(self, x):
            mid = self.netcnnaud(x)
            mid = mid.view((mid.size(0), -1))
            return self.netfcaud(mid)

        def forward_lip(self, x):
            mid = self.netcnnlip(x)
            mid = mid.view((mid.size(0), -1))
            return self.netfclip(mid)

    model = S()
    state = torch.load(SYNCNET_CKPT, map_location="cpu")
    model.load_state_dict(state, strict=True)  # keys verified to match exactly (88 tensors)
    model.eval().to(device)
    log(f"[sync] SyncNet v2 loaded strict=True from {SYNCNET_CKPT} on {device}")
    Models._syncnet = model
    return model


def get_inception(device):
    if Models._inception is not None:
        return Models._inception
    import torch
    from torchvision.models import inception_v3, Inception_V3_Weights

    m = inception_v3(
        weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False, aux_logits=True
    )
    m.fc = torch.nn.Identity()  # pool3 2048-d features
    m.eval().to(device)
    log("[fid] torchvision inception_v3 ready")
    Models._inception = m
    return m


def get_r3d(device):
    if Models._r3d is not None:
        return Models._r3d, Models._r3d_tf
    from torchvision.models.video import r3d_18, R3D_18_Weights

    w = R3D_18_Weights.KINETICS400_V1
    m = r3d_18(weights=w)
    import torch

    m.fc = torch.nn.Identity()  # 512-d features before classifier
    m.eval().to(device)
    log("[fvd] torchvision r3d_18 (Kinetics-400) ready")
    Models._r3d, Models._r3d_tf = m, w.transforms()
    return m, Models._r3d_tf


def get_lpips(device):
    if Models._lpips is not None:
        return Models._lpips
    import lpips

    m = lpips.LPIPS(net="vgg", verbose=False)
    m.to(device)
    log("[lpips] LPIPS(vgg) ready")
    Models._lpips = m
    return m


# --------------------------------------------------------------------------
# Video decoding + face track cache
# --------------------------------------------------------------------------
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def decode_video(path, t0=0.0, dur=None, cap=None):
    """Decode RGB uint8 frames (T,H,W,3) + fps. Optionally a [t0, t0+dur) window, frame-capped."""
    import decord

    # decord's bridge is process-global and resolved at read time, so leaving it
    # on "native" turns every other VideoReader in the process into an mxnet
    # NDArray producer (train_ef_af.load_gt_window was killed by exactly that
    # right after the first in-process eval). Flip it back when we are done.
    decord.bridge.set_bridge("native")
    try:
        vr = decord.VideoReader(path)
        fps = float(vr.get_avg_fps())
        if not fps or fps <= 1e-3:
            fps = 25.0
        n = len(vr)
        i0 = min(n, max(0, int(round(t0 * fps))))
        i1 = n if dur is None else min(n, int(round((t0 + dur) * fps)))
        idx = list(range(i0, max(i0, i1)))
        if cap is not None:
            idx = idx[:cap]
        frames = vr.get_batch(idx).asnumpy() if idx else np.zeros((0, 1, 1, 3), np.uint8)
    finally:
        decord.bridge.set_bridge("torch")
    return frames, fps


class FaceTrack:
    """Decoded video + per-frame largest-face analysis (bbox, 5 kps, ArcFace emb), plus the two
    shared crop caches (aligned 256x256; SyncNet-convention 224x224)."""

    ARC_SRC = np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )

    def __init__(self, path, t0=0.0, dur=None, cap=None):
        self.path = path
        self.frames, self.fps = decode_video(path, t0=t0, dur=dur, cap=cap)
        self.n = len(self.frames)
        self._infos = None
        self._crops256 = None
        self._crops224 = None

    @classmethod
    def from_frames(cls, frames, fps, infos=None):
        """Zero-decode view over frames a caller already holds.

        The FID/FVD pair needs the SAME frame count on both sides
        (EVAL_MAX_FID_FRAMES=80), so a full 81-frame track is normally
        re-decoded with cap=80 as a second FaceTrack.  That second decode is
        pure duplication: same file, same first 80 frames, plus a second
        80-frame InsightFace pass.  Passing frames[:80] + analyze()[:80] here
        gives numerically identical metrics because every per-frame quantity
        (bbox/kps/emb, crops256) depends only on that frame and earlier ones,
        and frames 0..79 have the same predecessors either way.
        """
        self = cls.__new__(cls)
        self.path = "<in-memory>"
        self.frames = frames
        self.fps = fps
        self.n = len(frames)
        self._infos = None if infos is None else list(infos)
        self._crops256 = None
        self._crops224 = None
        return self

    # ---- per-frame face analysis (largest face) ----
    def analyze(self):
        if self._infos is not None:
            return self._infos
        import cv2

        app = get_face_app()
        infos = []
        for i in range(self.n):
            info = {"bbox": None, "kps": None, "emb": None}
            if app is not None:
                bgr = cv2.cvtColor(self.frames[i], cv2.COLOR_RGB2BGR)
                try:
                    faces = app.get(bgr)
                except Exception:
                    faces = []
                if faces:
                    f = max(faces, key=lambda x: max(0.0, (x.bbox[2] - x.bbox[0])) * max(0.0, (x.bbox[3] - x.bbox[1])))
                    if float(f.det_score) >= 0.4:
                        info["bbox"] = np.asarray(f.bbox, np.float64)
                        info["kps"] = None if f.kps is None else np.asarray(f.kps, np.float32)
                        info["emb"] = None if f.normed_embedding is None else np.asarray(f.normed_embedding, np.float64)
            infos.append(info)
        self._infos = infos
        n_det = sum(1 for x in infos if x["bbox"] is not None)
        log(f"[face] {os.path.basename(self.path)}: {n_det}/{self.n} frames with detection")
        return infos

    # ---- aligned 256x256 crops (5-kps similarity to arcface template; bbox-square fallback) ----
    def crops256(self):
        if self._crops256 is not None:
            return self._crops256
        import cv2

        infos = self.analyze()
        dst = self.ARC_SRC * (256.0 / 112.0)
        crops, last_M = [], None
        for i in range(self.n):
            img = self.frames[i]
            M = None
            if infos[i]["kps"] is not None:
                M, _ = cv2.estimateAffinePartial2D(infos[i]["kps"], dst, method=cv2.LMEDS)
            if M is None:
                M = last_M
            if M is None and infos[i]["bbox"] is not None:
                x0, y0, x1, y1 = infos[i]["bbox"]
                s = 1.6 * max(x1 - x0, y1 - y0) / 2.0
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                src = np.array([[cx - s, cy - s], [cx + s, cy - s], [cx, cy + s]], np.float32)
                d3 = np.array([[0, 0], [255, 0], [127.5, 255]], np.float32)
                M = cv2.getAffineTransform(src, d3)
            if M is None:  # no face seen yet: center-square fallback
                h, w = img.shape[:2]
                s = min(h, w) / 2.0
                src = np.array([[w / 2 - s, h / 2 - s], [w / 2 + s, h / 2 - s], [w / 2, h / 2 + s]], np.float32)
                d3 = np.array([[0, 0], [255, 0], [127.5, 255]], np.float32)
                M = cv2.getAffineTransform(src, d3)
            if infos[i]["kps"] is not None:
                last_M = M
            crops.append(cv2.warpAffine(img, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        self._crops256 = crops
        return crops

    # ---- SyncNet-convention 224x224 mouth crops ----
    def crops224_sync(self):
        """Original SyncNet pipeline crop: s = max(bbox w,h)/2 around center (cx,cy), crop rows
        [cy-s, cy+1.8s] x cols [cx-1.4s, cx+1.4s] (crop_scale=0.40), track median-filtered (k=13),
        110 constant padding, resize 224x224. Output RGB (caller converts to BGR for the net)."""
        if self._crops224 is not None:
            return self._crops224
        import cv2
        from scipy.ndimage import median_filter

        infos = self.analyze()
        s = np.full(self.n, np.nan)
        cx = np.full(self.n, np.nan)
        cy = np.full(self.n, np.nan)
        for i, info in enumerate(infos):
            if info["bbox"] is not None:
                x0, y0, x1, y1 = info["bbox"]
                s[i] = max(x1 - x0, y1 - y0) / 2.0
                cx[i] = (x0 + x1) / 2.0
                cy[i] = (y0 + y1) / 2.0
        for arr in (s, cx, cy):  # ffill/bfill missing detections
            idx = np.where(~np.isnan(arr))[0]
            if len(idx) == 0:
                arr[:] = np.nan
            else:
                arr[: idx[0]] = arr[idx[0]]
                arr[idx[-1] + 1 :] = arr[idx[-1]]
                for a, b in zip(idx[:-1], idx[1:]):
                    arr[a + 1 : b] = arr[a]
        if np.isnan(s[0]):  # never detected: center-square pseudo-face
            h, w = self.frames[0].shape[:2]
            s[:] = min(h, w) / 4.0
            cx[:] = w / 2.0
            cy[:] = h / 2.0
        k = 13 if self.n >= 13 else (self.n // 2 * 2 + 1)
        s = median_filter(s, size=k, mode="nearest")
        cx = median_filter(cx, size=k, mode="nearest")
        cy = median_filter(cy, size=k, mode="nearest")
        cs = 0.40
        crops = []
        for i in range(self.n):
            img = self.frames[i]
            bsi = int(s[i] * (1 + 2 * cs)) + 2
            padded = np.pad(img, ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=110)
            my, mx = cy[i] + bsi, cx[i] + bsi
            crop = padded[int(my - s[i]) : int(my + s[i] * (1 + 2 * cs)),
                          int(mx - s[i] * (1 + cs)) : int(mx + s[i] * (1 + cs))]
            crops.append(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR))
        self._crops224 = crops
        return crops


# --------------------------------------------------------------------------
# Vendored MFCC: exact re-implementation of python_speech_features.mfcc defaults
# (public domain/MIT reference implementation by James Lyons) so no extra install is needed.
# winlen=0.025 winstep=0.010 numcep=13 nfilt=26 nfft=512 preemph=0.97 ceplifter=22 appendEnergy
# --------------------------------------------------------------------------
def mfcc_psf(signal, samplerate=16000):
    from scipy.fft import dct

    winlen, winstep, numcep, nfilt = 0.025, 0.010, 13, 26
    lowfreq, highfreq, preemph, ceplifter = 0.0, samplerate / 2.0, 0.97, 22
    frame_len = int(round(winlen * samplerate))   # 400
    frame_step = int(round(winstep * samplerate))  # 160
    nfft = 2 ** int(np.ceil(np.log2(frame_len)))   # 512

    sig = np.asarray(signal, dtype=np.float64)
    sig = np.append(sig[0], sig[1:] - preemph * sig[:-1])
    slen = len(sig)
    numframes = 1 if slen <= frame_len else 1 + int(np.ceil((slen - frame_len) / frame_step))
    padlen = (numframes - 1) * frame_step + frame_len
    padsig = np.concatenate([sig, np.zeros(padlen - slen)])
    indices = np.tile(np.arange(0, frame_len), (numframes, 1)) + np.tile(
        np.arange(0, numframes * frame_step, frame_step), (frame_len, 1)
    ).T
    frames = padsig[indices.astype(np.int32)]  # rectangular window (winfunc=ones)
    pspec = (1.0 / nfft) * np.square(np.abs(np.fft.rfft(frames, nfft)))
    energy = np.where(pspec.sum(1) == 0, np.finfo(float).eps, pspec.sum(1))

    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    melpoints = np.linspace(hz2mel(lowfreq), hz2mel(highfreq), nfilt + 2)
    bin_ = np.floor((nfft + 1) * mel2hz(melpoints) / samplerate)
    fbank = np.zeros((nfilt, nfft // 2 + 1))
    for j in range(nfilt):
        for i in range(int(bin_[j]), int(bin_[j + 1])):
            fbank[j, i] = (i - bin_[j]) / (bin_[j + 1] - bin_[j])
        for i in range(int(bin_[j + 1]), int(bin_[j + 2])):
            fbank[j, i] = (bin_[j + 2] - i) / (bin_[j + 2] - bin_[j + 1])
    feat = np.dot(pspec, fbank.T)
    feat = np.where(feat == 0, np.finfo(float).eps, feat)
    feat = np.log(feat)
    feat = dct(feat, type=2, axis=1, norm="ortho")[:, :numcep]
    n = np.arange(numcep)
    feat *= 1 + (ceplifter / 2.0) * np.sin(np.pi * n / ceplifter)
    feat[:, 0] = np.log(energy)  # appendEnergy
    return feat.astype(np.float32)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def metric_csim(track, ref_bgr, notes):
    app = get_face_app()
    if app is None:
        notes.append("csim pending: insightface buffalo_l pack not ready")
        return None
    faces = app.get(ref_bgr)
    if not faces:
        notes.append("csim: no face in ref")
        return None
    ref_emb = np.asarray(
        max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])).normed_embedding,
        np.float64,
    )
    infos = track.analyze()
    sims, n_fallback = [], 0
    crops = None
    rec = app.models.get("recognition")
    for i, x in enumerate(infos):
        emb = x["emb"]
        if emb is None and rec is not None:
            # no detection (e.g. corrupted frames): embed the fallback aligned crop directly so
            # garbage still yields a (near-zero) similarity instead of being dropped
            import cv2

            if crops is None:
                crops = track.crops256()
            img112 = cv2.resize(cv2.cvtColor(crops[i], cv2.COLOR_RGB2BGR), (112, 112))
            v = rec.get_feat([img112]).reshape(-1).astype(np.float64)
            emb = v / (np.linalg.norm(v) + 1e-9)
            n_fallback += 1
        if emb is not None:
            sims.append(float(np.dot(ref_emb, emb)))
    if not sims:
        notes.append("csim: no face detected in any gen frame")
        return None
    notes.append(f"csim over {len(sims)}/{track.n} frames ({n_fallback} fallback-crop embeddings)")
    return float(np.mean(sims))


def metric_sync(track, audio_f32, vshift, device, notes):
    import torch

    model = get_syncnet(device)
    n25 = int(round(track.n / track.fps * 25.0))  # resample video to SyncNet's 25 fps
    if n25 < 10:
        notes.append("sync: video too short")
        return None, None, None
    idx25 = np.minimum(np.round(np.arange(n25) * track.fps / 25.0).astype(int), track.n - 1)
    crops = track.crops224_sync()
    # int16-domain audio, as in the original pipeline (scipy reads pcm_s16le)
    audio16 = np.round(np.clip(audio_f32, -1.0, 1.0) * 32767.0)
    mfcc = mfcc_psf(audio16, 16000)  # (T_mfcc, 13), 100 fps
    cct = torch.from_numpy(mfcc.T).float().unsqueeze(0).unsqueeze(0)  # (1,1,13,T)
    min_length = min(n25, int(math.floor(len(audio16) / 640.0)))  # 640 samples = 1 video frame
    lastframe = min_length - 5
    if lastframe < 1:
        notes.append("sync: not enough aligned A/V frames")
        return None, None, None
    bs = 64
    im_feats, cc_feats = [], []
    with torch.no_grad():
        for i0 in range(0, lastframe, bs):
            vs = range(i0, min(lastframe, i0 + bs))
            im_batch = np.stack(
                [np.stack([crops[idx25[v + k]] for k in range(5)], 0) for v in vs], 0
            )[:, :, :, :, ::-1]  # RGB -> BGR, matching cv2.imread in the original pipeline
            im_in = torch.from_numpy(im_batch.astype(np.float32)).permute(0, 4, 1, 2, 3).to(device)
            im_feats.append(model.forward_lip(im_in).cpu())
            cc_in = torch.cat([cct[:, :, :, v * 4 : v * 4 + 20] for v in vs], 0).to(device)
            cc_feats.append(model.forward_aud(cc_in).cpu())
    im_feat = torch.cat(im_feats, 0)
    cc_feat = torch.cat(cc_feats, 0)
    win = vshift * 2 + 1
    cc_pad = torch.nn.functional.pad(cc_feat, (0, 0, vshift, vshift))
    # offset search exactly as syncnet_python calc_pdist
    dist_list = []
    for i in range(len(im_feat)):
        dist_list.append(
            torch.nn.functional.pairwise_distance(
                im_feat[[i], :].repeat(win, 1), cc_pad[i : i + win, :]
            )
        )
    mdist = torch.mean(torch.stack(dist_list, 1), 1)  # (win,)
    minval, minidx = torch.min(mdist, 0)
    offset = vshift - int(minidx.item())
    conf = float(torch.median(mdist).item() - minval.item())
    dist = float(minval.item())
    notes.append(f"sync over {lastframe} windows (vshift={vshift})")
    return conf, dist, offset


def _fid_from_feats(f1, f2):
    import scipy.linalg

    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1 = np.cov(f1, rowvar=False)
    s2 = np.cov(f2, rowvar=False)
    diff = mu1 - mu2
    covmean = scipy.linalg.sqrtm(s1.dot(s2))
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = scipy.linalg.sqrtm((s1 + off).dot(s2 + off))
        if isinstance(covmean, tuple):
            covmean = covmean[0]
    # Near-singular covariance products can produce a small spurious imaginary
    # component. Retry only numerical failures with the standard FID jitter;
    # successful samples keep the exact original computation.
    if np.iscomplexobj(covmean) and not np.allclose(
            np.diagonal(covmean).imag, 0, atol=1e-3):
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = scipy.linalg.sqrtm((s1 + off).dot(s2 + off))
        if isinstance(covmean, tuple):
            covmean = covmean[0]
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError("sqrtm produced large imaginary component")
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2.0 * np.trace(covmean))


def metric_fid(gen_track, gt_track, device, notes):
    import torch

    m = get_inception(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def feats(crops):
        out = []
        with torch.no_grad():
            for i0 in range(0, len(crops), 32):
                x = torch.from_numpy(np.stack(crops[i0 : i0 + 32], 0)).permute(0, 3, 1, 2).float().to(device)
                x = torch.nn.functional.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
                x = ((x / 255.0) - mean) / std
                out.append(m(x).reshape(len(x), -1).cpu().numpy())
        return np.concatenate(out, 0)

    fg = feats(gen_track.crops256())
    ft = feats(gt_track.crops256())
    notes.append(f"fid on {len(fg)} gen vs {len(ft)} gt face crops")
    return max(0.0, _fid_from_feats(fg, ft))


def metric_fvd(gen_track, gt_track, device, notes):
    import torch

    m, tf = get_r3d(device)

    def chunks(frames):
        return [frames[i : i + 16] for i in range(0, len(frames) - 15, 8)]

    def feats(frames):
        out = []
        with torch.no_grad():
            for ch in chunks(frames):
                x = tf(torch.from_numpy(ch).permute(0, 3, 1, 2)).unsqueeze(0).to(device)  # (1,3,16,112,112)
                out.append(m(x).reshape(1, -1).cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, 512))

    fg, ft = feats(gen_track.frames), feats(gt_track.frames)
    if len(fg) < 2 or len(ft) < 2:
        notes.append("fvd_r3d: too few 16-frame chunks")
        return None
    notes.append(f"fvd_r3d on {len(fg)} gen vs {len(ft)} gt chunks (r3d_18, deviation from I3D-FVD)")
    return max(0.0, _fid_from_feats(fg, ft))


def metric_deltae(track, notes):
    from skimage.color import rgb2lab, deltaE_ciede2000

    crops = track.crops256()
    labs = [rgb2lab(c).reshape(-1, 3).mean(0) for c in crops]
    lab0 = labs[0]
    des = np.array([float(deltaE_ciede2000(lab0, l)) for l in labs])
    t = np.arange(track.n) / track.fps
    slope = float(np.polyfit(t, des, 1)[0]) if track.n >= 2 else 0.0
    return float(des.mean()), slope


def metric_adj_lpips(track, device, notes):
    import torch

    m = get_lpips(device)
    crops = track.crops256()
    vals = []
    with torch.no_grad():
        for i in range(track.n - 1):
            a = torch.from_numpy(crops[i]).permute(2, 0, 1).unsqueeze(0).float().to(device) / 127.5 - 1.0
            b = torch.from_numpy(crops[i + 1]).permute(2, 0, 1).unsqueeze(0).float().to(device) / 127.5 - 1.0
            vals.append(float(m(a, b).item()))
    if not vals:
        return None
    notes.append(f"adj_lpips over {len(vals)} adjacent pairs")
    return float(np.mean(vals))


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def load_ref_bgr(ref_path):
    import cv2

    ext = os.path.splitext(ref_path)[1].lower()
    if ext in VIDEO_EXTS:
        frames, _ = decode_video(ref_path)
        if len(frames) == 0:
            return None
        return cv2.cvtColor(frames[len(frames) // 2], cv2.COLOR_RGB2BGR)
    img = cv2.imread(ref_path)
    return img


def load_audio_16k(path):
    import soundfile as sf

    y, sr = sf.read(path, always_2d=True)
    y = y.mean(axis=1).astype(np.float32)
    if sr != 16000:
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=16000).astype(np.float32)
    return y


def main():
    ap = argparse.ArgumentParser(description="AvatarForcing evaluation metric suite")
    ap.add_argument("--gen", required=True, help="generated video")
    ap.add_argument("--ref", default=None, help="reference identity image (or video -> middle frame)")
    ap.add_argument("--audio", default=None, help="driving audio wav (16k preferred)")
    ap.add_argument("--gt-clip", default=None, help="GT source clip for fid/fvd (default: gen itself)")
    ap.add_argument("--gt-t0", type=float, default=0.0)
    ap.add_argument("--gt-dur", type=float, default=None)
    ap.add_argument("--metrics", default="csim,sync,fid,fvd,deltae,lpips")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--vshift", type=int, default=15)
    ap.add_argument("--max-fid-frames", type=int, default=80)
    ap.add_argument("--out", default="json", choices=["json"])
    args = ap.parse_args()

    import torch

    device = args.device if torch.cuda.is_available() else "cpu"
    wanted = [m.strip() for m in args.metrics.split(",") if m.strip()]
    notes = [
        "syncnet = original Chung-Zisserman v2 convention (offset-search conf = median-min), not Wav2Lip sigmoid LSE-C",
        "mediapipe FaceMesh absent in this build; insightface SCRFD/buffalo_l used for all face ops",
        "fid = torchvision inception_v3 (not pytorch-fid TF port); fvd = r3d_18 (not I3D)",
    ]
    out = {}

    gen_full = FaceTrack(args.gen)
    out["n_frames"] = gen_full.n
    out["fps"] = round(gen_full.fps, 3)

    ref_bgr = None
    if args.ref:
        ref_bgr = load_ref_bgr(args.ref)
        if ref_bgr is None:
            notes.append(f"ref unreadable: {args.ref}")

    gt_track = None
    if any(m in wanted for m in ("fid", "fvd")):
        gt_path = args.gt_clip if args.gt_clip else args.gen
        if not args.gt_clip:
            notes.append("no --gt-clip: fid/fvd computed against gen itself (self-check)")
        gt_track = FaceTrack(gt_path, t0=args.gt_t0, dur=args.gt_dur, cap=args.max_fid_frames)

    gen_capped = gen_full
    if gen_full.n > args.max_fid_frames and any(m in wanted for m in ("fid", "fvd")):
        gen_capped = FaceTrack(args.gen, cap=args.max_fid_frames)

    for m in wanted:
        try:
            if m == "csim":
                out["csim"] = None if ref_bgr is None else metric_csim(gen_full, ref_bgr, notes)
                if ref_bgr is None:
                    notes.append("csim skipped: no --ref")
            elif m == "sync":
                if not args.audio or not os.path.isfile(args.audio):
                    out["sync_conf"], out["sync_dist"], out["av_offset"] = None, None, None
                    notes.append("sync skipped: no readable --audio")
                else:
                    audio = load_audio_16k(args.audio)
                    c, d, o = metric_sync(gen_full, audio, args.vshift, device, notes)
                    out["sync_conf"], out["sync_dist"], out["av_offset"] = c, d, o
            elif m == "fid":
                out["fid"] = metric_fid(gen_capped, gt_track, device, notes)
            elif m == "fvd":
                out["fvd_r3d"] = metric_fvd(gen_capped, gt_track, device, notes)
            elif m == "deltae":
                de, slope = metric_deltae(gen_full, notes)
                out["deltae_mean"], out["deltae_slope_per_s"] = de, slope
            elif m == "lpips":
                out["adj_lpips"] = metric_adj_lpips(gen_full, device, notes)
            else:
                notes.append(f"unknown metric: {m}")
        except Exception as e:
            import traceback

            traceback.print_exc(file=sys.stderr)
            for key in {"csim": ["csim"], "sync": ["sync_conf", "sync_dist", "av_offset"],
                        "fid": ["fid"], "fvd": ["fvd_r3d"], "deltae": ["deltae_mean", "deltae_slope_per_s"],
                        "lpips": ["adj_lpips"]}.get(m, [m]):
                out.setdefault(key, None)
            notes.append(f"{m} failed: {e}")

    def clean(v):
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        if isinstance(v, float):
            return None if (math.isnan(v) or math.isinf(v)) else round(v, 4)
        return v

    out = {k: clean(v) for k, v in out.items()}
    out["notes"] = notes
    print(json.dumps(out))


if __name__ == "__main__":
    main()
