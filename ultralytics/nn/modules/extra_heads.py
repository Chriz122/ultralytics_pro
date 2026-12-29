"""Additional detection and pose heads from Ultralytics Ultra."""
from __future__ import annotations

import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.utils import NOT_MACOS14
from ultralytics.utils.tal import dist2bbox, dist2rbox, make_anchors
from .conv import Conv, DWConv
from .block import DFL, RealNVP, Residual, SwiGLUFFN
from .head import Detect

EPS = 1e-8

class Scale(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale, dtype=torch.float32))

    def forward(self, x):
        # 確保 scale 與 x 處於同一型別 (Float32 / Float16)
        return x * self.scale.to(x.dtype)


class SinePositionalEncoding(nn.Module):
    def __init__(self, out_channels: int, temperature: float = 300.0):
        super().__init__()
        self.out_channels = out_channels
        self.temperature = temperature
        dim_t = torch.arange(self.out_channels // 2, dtype=torch.float32)
        dim_t = self.temperature ** (2 * (dim_t // 2) / (self.out_channels // 2))
        self.register_buffer('dim_t', dim_t)

    def forward(self, position: torch.Tensor) -> torch.Tensor:
        # 確保 dim_t 轉換為與 position 一致的 dtype 以防報錯
        freq = position.unsqueeze(-1) / self.dim_t.to(position.device).to(position.dtype)
        return torch.cat((freq.cos(), freq.sin()), dim=-1)


class GAUEncoder(nn.Module):
    def __init__(self, in_token_dims, out_token_dims, s=128, expansion_factor=2, **kwargs):
        super().__init__()
        self.e = int(in_token_dims * expansion_factor)
        self.s = s
        self.uv = nn.Linear(in_token_dims, 2 * self.e + self.s)
        self.o = nn.Linear(self.e, out_token_dims)
        self.gamma = nn.Parameter(torch.randn(2, s))
        self.beta = nn.Parameter(torch.randn(2, s))
        self.act_fn = nn.SiLU()
        self.ln = nn.LayerNorm(in_token_dims)

    def forward(self, x, pos_enc=None):
        shortcut = x
        x = self.ln(x)
        uv = self.act_fn(self.uv(x))
        u, v, base = torch.split(uv, [self.e, self.e, self.s], dim=-1)

        q = base * self.gamma[0] + self.beta[0]
        k = base * self.gamma[1] + self.beta[1]
        if pos_enc is not None:
            q = q + pos_enc
            k = k + pos_enc

        qk = torch.matmul(q, k.transpose(-1, -2))
        kernel = torch.square(torch.nn.functional.relu(qk / (self.s ** 0.5)))
        x = u * torch.matmul(kernel, v)
        return self.o(x) + shortcut


class DCC(nn.Module):
    """Dynamic Coordinate Classifier for One-stage Pose Estimation."""
    def __init__(self, in_channels: int, num_keypoints: int, feat_channels: int,
                 num_bins: Tuple[int, int], spe_channels: int = 128, spe_temperature: float = 300.0,
                 gau_cfg: Optional[dict] = dict(s=128, expansion_factor=2)):
        super().__init__()
        self.in_channels = in_channels
        self.num_keypoints = num_keypoints
        self.feat_channels = feat_channels
        self.num_bins = num_bins
        self.gau_cfg = gau_cfg

        self.spe = SinePositionalEncoding(out_channels=spe_channels, temperature=spe_temperature)
        self.spe_feat_channels = spe_channels

        self._build_layers()
        self._build_basic_bins()

    def _build_layers(self):
        if self.gau_cfg is not None:
            gau_cfg = self.gau_cfg.copy()
            gau_cfg['in_token_dims'] = self.feat_channels
            gau_cfg['out_token_dims'] = self.feat_channels
            self.gau = GAUEncoder(**gau_cfg)
            self.pos_enc = nn.Parameter(torch.randn(self.num_keypoints, gau_cfg['s']))

        self.pose_to_kpts = nn.Sequential(
            nn.Linear(self.in_channels, self.feat_channels * self.num_keypoints),
            nn.BatchNorm1d(self.feat_channels * self.num_keypoints)
        )

        self.x_fc = nn.Linear(self.spe_feat_channels, self.feat_channels)
        self.y_fc = nn.Linear(self.spe_feat_channels, self.feat_channels)

        self.sigma_fc = nn.Sequential(
            nn.Linear(self.in_channels, self.num_keypoints), nn.Sigmoid(), Scale(0.1)
        )

    def _build_basic_bins(self):
        self.register_buffer('y_bins', torch.linspace(-0.5, 0.5, self.num_bins[1]))
        self.register_buffer('x_bins', torch.linspace(-0.5, 0.5, self.num_bins[0]))

    def _apply_softmax(self, x_hms, y_hms):
        x_hms = x_hms.clamp(min=-5e4, max=5e4)
        y_hms = y_hms.clamp(min=-5e4, max=5e4)
        pred_x = x_hms - x_hms.max(dim=-1, keepdims=True).values.detach()
        pred_y = y_hms - y_hms.max(dim=-1, keepdims=True).values.detach()
        exp_x, exp_y = pred_x.exp(), pred_y.exp()
        prob_x = exp_x / (exp_x.sum(dim=-1, keepdims=True) + EPS)
        prob_y = exp_y / (exp_y.sum(dim=-1, keepdims=True) + EPS)
        return prob_x, prob_y

    def _get_bin_enc(self, bbox_cs, grids):
        center, scale = bbox_cs.split(2, dim=-1)
        center = center - grids
        # 確保 x_bins, y_bins 強制轉型為與輸入同級別的 dtype (例如 Float16)
        x_bins = self.x_bins.to(scale.dtype).view(*((1,) * (scale.ndim-1)), -1) * scale[..., 0:1] + center[..., 0:1]
        y_bins = self.y_bins.to(scale.dtype).view(*((1,) * (scale.ndim-1)), -1) * scale[..., 1:2] + center[..., 1:2]
        x_bins_enc = self.x_fc(self.spe(position=x_bins))
        y_bins_enc = self.y_fc(self.spe(position=y_bins))
        return x_bins_enc, y_bins_enc

    def _pose_feats_to_heatmaps(self, pose_feats, x_bins_enc, y_bins_enc):
        if pose_feats.dim() == 3:
            bs, n_anchors, _ = pose_feats.shape
            kpt_feats = self.pose_to_kpts(pose_feats.reshape(-1, self.in_channels))
            kpt_feats = kpt_feats.view(bs, n_anchors, self.num_keypoints, self.feat_channels)
        else:
            kpt_feats = self.pose_to_kpts(pose_feats)
            kpt_feats = kpt_feats.reshape(*kpt_feats.shape[:-1], self.num_keypoints, self.feat_channels)

        if hasattr(self, 'gau'):
            kpt_feats = self.gau(kpt_feats, pos_enc=getattr(self, 'pos_enc', None))

        x_hms = torch.matmul(kpt_feats, x_bins_enc.transpose(-1, -2).contiguous())
        y_hms = torch.matmul(kpt_feats, y_bins_enc.transpose(-1, -2).contiguous())
        return x_hms, y_hms

    def _decode_xy_heatmaps(self, x_hms, y_hms, bbox_cs):
        center, scale = bbox_cs.split(2, dim=-1)
        x_bins = self.x_bins.to(scale.dtype).view(*((1,) * (scale.ndim-1)), -1) * scale[..., 0:1] + center[..., 0:1]
        y_bins = self.y_bins.to(scale.dtype).view(*((1,) * (scale.ndim-1)), -1) * scale[..., 1:2] + center[..., 1:2]
        x = (x_hms * x_bins.unsqueeze(-2)).sum(dim=-1)
        y = (y_hms * y_bins.unsqueeze(-2)).sum(dim=-1)
        return torch.stack((x, y), dim=-1)

    def generate_target_heatmap(self, kpt_targets, bbox_cs, sigmas, areas):
        center, scale = bbox_cs.split(2, dim=-1)
        x_bins = self.x_bins.to(scale.dtype).view(*((1,) * (scale.ndim-1)), -1) * scale[..., 0:1] + center[..., 0:1]
        y_bins = self.y_bins.to(scale.dtype).view(*((1,) * (scale.ndim-1)), -1) * scale[..., 1:2] + center[..., 1:2]
        dist_x = torch.abs(kpt_targets.narrow(-1, 0, 1) - x_bins.unsqueeze(-2))
        dist_y = torch.abs(kpt_targets.narrow(-1, 1, 1) - y_bins.unsqueeze(-2))
        areas = areas.pow(0.5).clip(min=1).view(*((1,) * (scale.ndim-1)), -1, 1, 1) if areas.dim() > 1 else areas.pow(0.5).clip(min=1).reshape(-1, 1, 1)
        sigmas = sigmas.clip(min=1e-3).unsqueeze(-1)
        dist_x = dist_x / areas / sigmas
        dist_y = dist_y / areas / sigmas
        hm_x = torch.exp(-dist_x / 2) / sigmas
        hm_y = torch.exp(-dist_y / 2) / sigmas
        return hm_x, hm_y

    def forward_train(self, pose_feats, bbox_cs, grids):
        sigmas = self.sigma_fc(pose_feats)
        x_bins_enc, y_bins_enc = self._get_bin_enc(bbox_cs, grids)
        x_hms, y_hms = self._pose_feats_to_heatmaps(pose_feats, x_bins_enc, y_bins_enc)
        x_hms, y_hms = self._apply_softmax(x_hms, y_hms)
        pose_preds = self._decode_xy_heatmaps(x_hms, y_hms, bbox_cs)
        return pose_preds, (x_hms, y_hms), sigmas

    @torch.no_grad()
    def forward_test(self, pose_feats, bbox_cs, grids):
        x_bins_enc, y_bins_enc = self._get_bin_enc(bbox_cs, grids)
        x_hms, y_hms = self._pose_feats_to_heatmaps(pose_feats, x_bins_enc, y_bins_enc)
        x_hms, y_hms = self._apply_softmax(x_hms, y_hms)
        pose_preds = self._decode_xy_heatmaps(x_hms, y_hms, bbox_cs)
        return pose_preds


class RTMOPose(Detect):
    """YOLO Pose head integrated with RTMO Dynamic Coordinate Classifier."""

    def __init__(self, nc: int = 80, kpt_shape: tuple = (17, 3), reg_max=16, end2end=False, ch: tuple = (), pose_vec_channels=256, dcc_cfg=None):
        super().__init__(nc, reg_max, end2end, ch)
        self.kpt_shape = kpt_shape
        self.nk = kpt_shape[0] * kpt_shape[1]
        self.num_keypoints = kpt_shape[0]
        self.pose_vec_channels = pose_vec_channels

        out_channels = self.pose_vec_channels + self.num_keypoints if kpt_shape[1] == 3 else self.pose_vec_channels
        c4 = max(ch[0] // 4, out_channels)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, out_channels, 1)) for x in ch)

        # Proxy Branch
        self.proxy_head = nn.ModuleList(nn.Conv2d(out_channels, self.num_keypoints * 2, 1) for _ in ch)

        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)

        if dcc_cfg is None:
            dcc_cfg = dict(in_channels=self.pose_vec_channels, feat_channels=128, num_bins=(192, 256))
        self.dcc = DCC(num_keypoints=self.num_keypoints, **dcc_cfg)

    @property
    def one2many(self):
        return dict(box_head=self.cv2, cls_head=self.cv3, pose_head=self.cv4)

    @property
    def one2one(self):
        return dict(box_head=self.one2one_cv2, cls_head=self.one2one_cv3, pose_head=self.one2one_cv4)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        # 1. 獲取基礎預測 (bs, 4+nc, anchors)
        preds = super()._inference(x)

        # 2. 解析 bbox cs 與準備特徵
        cxcy = preds[:, :2, :]
        wh = preds[:, 2:4, :]
        bbox_cs = torch.cat([cxcy, wh * 1.25], dim=1).permute(0, 2, 1) # (bs, anchors, 4)
        kpts_raw = x["kpts"].permute(0, 2, 1) # (bs, anchors, out_channels)

        bs, anchors, _ = bbox_cs.shape

        # 3. 準備 Grid 與 Stride
        if isinstance(self.anchors, tuple):
            anchors_tensor = torch.stack(self.anchors, dim=-1)
        else:
            anchors_tensor = self.anchors
        if anchors_tensor.shape[0] == 2 and anchors_tensor.dim() == 2:
            anchors_tensor = anchors_tensor.transpose(0, 1)

        anchors_tensor = anchors_tensor.view(1, -1, 2).to(bbox_cs.device).to(bbox_cs.dtype)
        strides = self.strides.view(1, -1, 1).to(bbox_cs.device).to(bbox_cs.dtype) if isinstance(self.strides, torch.Tensor) else self.strides
        grids = (anchors_tensor * strides).expand(bs, -1, -1)

        # 4. 準備輸出的佔位符
        decoded_kpts = torch.zeros((bs, anchors, self.nk), device=preds.device, dtype=preds.dtype)

        # 5. 分數過濾邏輯
        scores = preds[:, 4:4+self.nc, :]
        max_scores, _ = scores.max(dim=1) # (bs, anchors)
        score_thr = 0.01

        for i in range(bs):
            # ★ 僅使用分數閾值過濾網格 (Grid Filtering) ★
            valid_mask = max_scores[i] > score_thr
            valid_idxs = torch.where(valid_mask)[0]

            if len(valid_idxs) == 0:
                continue

            # 提取通過閾值的網格數據
            f_bbox_cs = bbox_cs[i:i+1, valid_idxs, :]
            f_kpts_raw = kpts_raw[i:i+1, valid_idxs, :]
            f_grids = grids[i:i+1, valid_idxs, :]

            # 6. 僅針對高分網格執行 DCC 解碼 (與原代碼邏輯一致)
            f_decoded = self.kpts_decode(f_kpts_raw, f_bbox_cs, f_grids)

            # 填回結果
            # decoded_kpts[i, valid_idxs, :] = f_decoded.squeeze(0)
            decoded_kpts[i, valid_idxs, :] = f_decoded.squeeze(0).to(
                device=decoded_kpts.device,
                dtype=decoded_kpts.dtype,
            )

        return torch.cat([preds, decoded_kpts.permute(0, 2, 1)], dim=1)

    def forward_head(self, x: list[torch.Tensor], box_head: torch.nn.Module, cls_head: torch.nn.Module, pose_head: torch.nn.Module) -> torch.Tensor:
        preds = super().forward_head(x, box_head, cls_head)
        if pose_head is not None:
            bs = x[0].shape[0]
            out_channels = self.pose_vec_channels + self.num_keypoints if self.kpt_shape[1] == 3 else self.pose_vec_channels
            pose_feats = [pose_head[i](x[i]) for i in range(self.nl)]
            preds["kpts"] = torch.cat([p.view(bs, out_channels, -1) for p in pose_feats], 2)
            preds["proxy_kpts"] = torch.cat([self.proxy_head[i](pose_feats[i]).view(bs, self.num_keypoints * 2, -1) for i in range(self.nl)], 2)
        return preds

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        # 這裡 YOLO 的 postprocess 會執行最終的 BBox NMS
        boxes, scores, kpts = preds.split([4, self.nc, self.nk], dim=-1)
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        boxes = boxes.gather(dim=1, index=idx.repeat(1, 1, 4))
        kpts = kpts.gather(dim=1, index=idx.repeat(1, 1, self.nk))
        return torch.cat([boxes, scores, conf, kpts], dim=-1)

    def fuse(self) -> None:
        self.cv2 = self.cv3 = self.cv4 = None

    def kpts_decode(self, kpts: torch.Tensor, bbox_cs: torch.Tensor, grids: torch.Tensor) -> torch.Tensor:
        bs = kpts.shape[0]
        pose_vecs = kpts[..., :self.pose_vec_channels]
        pose_preds = self.dcc.forward_test(pose_vecs, bbox_cs, grids)
        if self.kpt_shape[1] == 3:
            kpt_vis = kpts[..., self.pose_vec_channels:].sigmoid()
            pose_preds = torch.cat((pose_preds, kpt_vis.unsqueeze(-1)), dim=-1)
        return pose_preds.view(bs, pose_preds.shape[1], -1)

class RLEPose(Detect):
    """YOLO Pose head for keypoints models.

    This class extends the Detect head to include keypoint prediction capabilities for pose estimation tasks.

    Attributes:
        kpt_shape (tuple): Number of keypoints and dimensions (2 for x,y or 3 for x,y,visible).
        nk (int): Total number of keypoint values.
        cv4 (nn.ModuleList): Convolution layers for keypoint prediction.

    Methods:
        forward: Perform forward pass through YOLO model and return predictions.
        kpts_decode: Decode keypoints from predictions.

    Examples:
        Create a pose detection head
        >>> pose = Pose(nc=80, kpt_shape=(17, 3), ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = pose(x)
    """

    def __init__(self, nc: int = 80, kpt_shape: tuple = (17, 3), reg_max=16, end2end=False, ch: tuple = ()):
        """Initialize YOLO network with default parameters and Convolutional Layers.

        Args:
            nc (int): Number of classes.
            kpt_shape (tuple): Number of keypoints, number of dims (2 for x,y or 3 for x,y,visible).
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__(nc, reg_max, end2end, ch)
        self.kpt_shape = kpt_shape  # number of keypoints, number of dims (2 for x,y or 3 for x,y,visible)
        self.nk = kpt_shape[0] * kpt_shape[1]  # number of keypoints total

        self.flow_model = RealNVP()
        c4 = max(ch[0] // 4, kpt_shape[0] * (kpt_shape[1] + 2))

        # 使用 cv4 作為特徵提取器
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3)) for x in ch)

        # 建立針對 one2many 的迴歸分支
        self.cv4_kpts = nn.ModuleList(nn.Conv2d(c4, self.nk, 1) for _ in ch)
        self.nk_sigma = kpt_shape[0] * 2  # sigma_x, sigma_y for each keypoint
        self.cv4_sigma = nn.ModuleList(nn.Conv2d(c4, self.nk_sigma, 1) for _ in ch)

        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)
            self.one2one_cv4_kpts = copy.deepcopy(self.cv4_kpts)
            self.one2one_cv4_sigma = copy.deepcopy(self.cv4_sigma)

    @property
    def one2many(self):
        """保持原有的簽名，不將 rle_head 加入其中以避免 forward_head 報錯"""
        return dict(box_head=self.cv2, cls_head=self.cv3, pose_head=self.cv4)


    @property
    def one2one(self):
        """Returns the one-to-one head components."""
        return dict(box_head=self.one2one_cv2, cls_head=self.one2one_cv3, pose_head=self.one2one_cv4)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode predicted bounding boxes and class probabilities, concatenated with keypoints."""
        preds = super()._inference(x)
        return torch.cat([preds, self.kpts_decode(x["kpts"])], dim=1)

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module, cls_head: torch.nn.Module, pose_head: torch.nn.Module
    ) -> torch.Tensor:
        """Concatenates and returns predicted bounding boxes, class probabilities, and keypoints."""
        preds = super().forward_head(x, box_head, cls_head)
        if pose_head is not None:
            bs = x[0].shape[0]  # batch size
            features = [pose_head[i](x[i]) for i in range(self.nl)]
            # 在內部動態判斷，不依賴 **kwargs 傳參
            is_one2one = getattr(self, "end2end", False) and pose_head is getattr(self, "one2one_cv4", None)
            kpts_head = self.one2one_cv4_kpts if is_one2one else self.cv4_kpts
            sigma_head = self.one2one_cv4_sigma if is_one2one else self.cv4_sigma

            preds["kpts"] = torch.cat([kpts_head[i](features[i]).view(bs, self.nk, -1) for i in range(self.nl)], 2)
            if self.training:
                preds["kpts_sigma"] = torch.cat(
                    [sigma_head[i](features[i]).view(bs, self.nk_sigma, -1) for i in range(self.nl)], 2
                )
        return preds

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        """Post-process YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc + nk) with last dimension
                format [x, y, w, h, class_probs, keypoints].

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 6 + self.nk) and
                last dimension format [x, y, w, h, max_class_prob, class_index, keypoints].
        """
        boxes, scores, kpts = preds.split([4, self.nc, self.nk], dim=-1)
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        boxes = boxes.gather(dim=1, index=idx.repeat(1, 1, 4))
        kpts = kpts.gather(dim=1, index=idx.repeat(1, 1, self.nk))
        return torch.cat([boxes, scores, conf, kpts], dim=-1)

    def fuse(self) -> None:
        """Remove the one2many head for inference optimization."""
        self.cv2 = self.cv3 = self.cv4 = None
        self.cv4_kpts = self.cv4_sigma = self.flow_model = self.one2one_cv4_sigma = None

    def kpts_decode(self, kpts: torch.Tensor) -> torch.Tensor:
        """Decode keypoints from predictions."""
        ndim = self.kpt_shape[1]
        bs = kpts.shape[0]
        if self.export:
            y = kpts.view(bs, *self.kpt_shape, -1)
            a = (y[:, :, :2] + self.anchors) * self.strides
            if ndim == 3:
                a = torch.cat((a, y[:, :, 2:3].sigmoid()), 2)
            return a.view(bs, self.nk, -1)
        else:
            y = kpts.clone()
            if ndim == 3:
                if NOT_MACOS14:
                    y[:, 2::ndim].sigmoid_()
                else:  # Apple macOS14 MPS bug https://github.com/ultralytics/ultralytics/pull/21878
                    y[:, 2::ndim] = y[:, 2::ndim].sigmoid()
            y[:, 0::ndim] = (y[:, 0::ndim] + self.anchors[0]) * self.strides
            y[:, 1::ndim] = (y[:, 1::ndim] + self.anchors[1]) * self.strides
            return y

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (RMSNorm)
    論文要求在計算 Attention Keys 之前使用 RMSNorm，以防止數值過大的特徵主導 Softmax。
    """
    def __init__(self, d, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x):
        # x shape: (B, C)
        norm_x = torch.mean(x ** 2, dim=-1, keepdim=True)
        return x * torch.rsqrt(norm_x + self.eps) * self.scale


class AttentionResidualsCNN(nn.Module):
    """
    論文中的 Attention Residuals 機制 (CNN 適配版)。
    透過一個可學習的 pseudo-query (初始為 0)，對多個歷史特徵圖進行深度方向 (Depth-wise) 的 Softmax 注意力加權。
    """
    def __init__(self, channels):
        super().__init__()
        # 論文強調：pseudo-query 必須初始化為 0，確保訓練初期等價於均值池化，維持穩定。
        self.query = nn.Parameter(torch.zeros(channels))
        self.norm = RMSNorm(channels)
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, history: list[torch.Tensor]) -> torch.Tensor:
        """
        history: 包含多個 (B, C, H, W) 歷史特徵的列表
        """
        B, C, H, W = history[0].shape
        num_src = len(history)

        if num_src == 1:
            return history[0]

        # 1. 產生 Keys: 將特徵圖 GAP 壓縮後做 RMSNorm
        keys = []
        for v in history:
            k = self.gap(v).view(B, C)  # (B, C)
            k = self.norm(k)            # (B, C)
            keys.append(k)

        keys_tensor = torch.stack(keys, dim=1) # (B, num_src, C)

        # 2. 計算 Attention Logits (Query 和 Keys 的內積)
        # keys_tensor: (B, num_src, C), query: (C,) -> logits: (B, num_src)
        logits = torch.einsum('b s c, c -> b s', keys_tensor, self.query)

        # 3. Softmax 獲得注意力權重
        attn_weights = torch.softmax(logits, dim=1) # (B, num_src)

        # 4. 對歷史特徵進行加權聚合
        # 將權重 reshape 為 (B, num_src, 1, 1, 1) 以廣播至 (B, num_src, C, H, W)
        history_tensor = torch.stack(history, dim=1)
        attn_weights = attn_weights.view(B, num_src, 1, 1, 1)

        out = torch.sum(history_tensor * attn_weights, dim=1) # (B, C, H, W)
        return out


class AttnResBoxHead(nn.Module):
    """基於 Attention Residuals 改良的 YOLOv8 Box 預測分支"""
    def __init__(self, in_ch, out_ch, hidden_ch):
        super().__init__()
        self.conv1 = Conv(in_ch, hidden_ch, 3)
        self.conv2 = Conv(hidden_ch, hidden_ch, 3)
        # 動態聚合 conv1 和 conv2 的特徵
        self.attn_res = AttentionResidualsCNN(hidden_ch)
        self.pred = nn.Conv2d(hidden_ch, out_ch, 1)

    def forward(self, x):
        h1 = self.conv1(x)
        h2 = self.conv2(h1)
        h_attn = self.attn_res([h1, h2]) # 深度特徵回顧
        return self.pred(h_attn)


class AttnResClsHead(nn.Module):
    """基於 Attention Residuals 改良的 YOLOv8 Cls 預測分支"""
    def __init__(self, in_ch, out_ch, hidden_ch, legacy=False):
        super().__init__()
        if legacy:
            self.conv1 = Conv(in_ch, hidden_ch, 3)
            self.conv2 = Conv(hidden_ch, hidden_ch, 3)
        else:
            self.conv1 = nn.Sequential(DWConv(in_ch, in_ch, 3), Conv(in_ch, hidden_ch, 1))
            self.conv2 = nn.Sequential(DWConv(hidden_ch, hidden_ch, 3), Conv(hidden_ch, hidden_ch, 1))

        # 動態聚合 conv1 和 conv2 的特徵
        self.attn_res = AttentionResidualsCNN(hidden_ch)
        self.pred = nn.Conv2d(hidden_ch, out_ch, 1)

    def forward(self, x):
        h1 = self.conv1(x)
        h2 = self.conv2(h1)
        h_attn = self.attn_res([h1, h2]) # 深度特徵回顧
        return self.pred(h_attn)

class AttnResOBBHead(nn.Module):
    """基於 Attention Residuals 改良的 YOLOv8 OBB 係數預測分支 (cv4)"""
    def __init__(self, in_ch, out_ch, hidden_ch):
        super().__init__()
        self.conv1 = Conv(in_ch, hidden_ch, 3)
        self.conv2 = Conv(hidden_ch, hidden_ch, 3)
        # 動態聚合 conv1 和 conv2 的特徵
        self.attn_res = AttentionResidualsCNN(hidden_ch)
        self.pred = nn.Conv2d(hidden_ch, out_ch, 1)

    def forward(self, x):
        h1 = self.conv1(x)
        h2 = self.conv2(h1)
        h_attn = self.attn_res([h1, h2]) # 深度特徵回顧
        return self.pred(h_attn)


class AttnResPoseHead(nn.Module):
    """基於 Attention Residuals 改良的 YOLOv8 Pose 係數預測分支 (cv4)"""
    def __init__(self, in_ch, out_ch, hidden_ch):
        super().__init__()
        self.conv1 = Conv(in_ch, hidden_ch, 3)
        self.conv2 = Conv(hidden_ch, hidden_ch, 3)
        # 動態聚合 conv1 和 conv2 的特徵
        self.attn_res = AttentionResidualsCNN(hidden_ch)
        self.pred = nn.Conv2d(hidden_ch, out_ch, 1)

    def forward(self, x):
        h1 = self.conv1(x)
        h2 = self.conv2(h1)
        h_attn = self.attn_res([h1, h2]) # 深度特徵回顧
        return self.pred(h_attn)


class AttnResDetect(Detect):
    """YOLO Detect head enhanced with Attention Residuals."""
    dynamic = False
    export = False
    format = None
    max_det = 300
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)
    legacy = False
    xyxy = False

    def __init__(self, nc: int = 80, reg_max=16, end2end=False, ch: tuple = ()):
        nn.Module.__init__(self)
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = reg_max
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))

        # 使用 AttnResBoxHead 和 AttnResClsHead 替換原來的 nn.Sequential
        self.cv2 = nn.ModuleList(
            AttnResBoxHead(x, 4 * self.reg_max, c2) for x in ch
        )

        self.cv3 = nn.ModuleList(
            AttnResClsHead(x, self.nc, c3, legacy=self.legacy) for x in ch
        )

        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

        if end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

    @property
    def one2many(self):
        return dict(box_head=self.cv2, cls_head=self.cv3)

    @property
    def one2one(self):
        return dict(box_head=self.one2one_cv2, cls_head=self.one2one_cv3)

    @property
    def end2end(self):
        return hasattr(self, "one2one")

    def forward_head(self, x: list[torch.Tensor], box_head: nn.Module = None, cls_head: nn.Module = None):
        if box_head is None or cls_head is None:
            return dict()
        bs = x[0].shape[0]
        boxes = torch.cat([box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
        scores = torch.cat([cls_head[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
        return dict(boxes=boxes, scores=scores, feats=x)

    def forward(self, x: list[torch.Tensor]):
        preds = self.forward_head(x, **self.one2many)
        if self.end2end:
            x_detach = [xi.detach() for xi in x]
            one2one = self.forward_head(x_detach, **self.one2one)
            preds = {"one2many": preds, "one2one": one2one}
        if self.training:
            return preds
        y = self._inference(preds["one2one"] if self.end2end else preds)
        if self.end2end:
            y = self.postprocess(y.permute(0, 2, 1))
        return y if self.export else (y, preds)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        dbox = self._get_decode_boxes(x)
        return torch.cat((dbox, x["scores"].sigmoid()), 1)

    def _get_decode_boxes(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        shape = x["feats"][0].shape
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (a.transpose(0, 1) for a in make_anchors(x["feats"], self.stride, 0.5))
            self.shape = shape
        dbox = self.decode_bboxes(self.dfl(x["boxes"]), self.anchors.unsqueeze(0)) * self.strides
        return dbox

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        for i, (a, b) in enumerate(zip(self.one2many["box_head"], self.one2many["cls_head"])):
            # 因為把最後一層卷積命名為了 self.pred，所以此處需要從 a[-1] 改為 a.pred
            a.pred.bias.data[:] = 2.0
            b.pred.bias.data[: self.nc] = math.log(5 / self.nc / (640 / self.stride[i]) ** 2)

        if self.end2end:
            for i, (a, b) in enumerate(zip(self.one2one["box_head"], self.one2one["cls_head"])):
                a.pred.bias.data[:] = 2.0
                b.pred.bias.data[: self.nc] = math.log(5 / self.nc / (640 / self.stride[i]) ** 2)

    def decode_bboxes(self, bboxes, anchors, xywh: bool = True):
        return dist2bbox(bboxes, anchors, xywh=xywh and not self.end2end and not self.xyxy, dim=1)

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        boxes, scores = preds.split([4, self.nc], dim=-1)
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        boxes = boxes.gather(dim=1, index=idx.repeat(1, 1, 4))
        return torch.cat([boxes, scores, conf], dim=-1)

    def get_topk_index(self, scores, max_det):
        batch_size, anchors, nc = scores.shape
        k = max_det if self.export else min(max_det, anchors)
        ori_index = scores.max(dim=-1)[0].topk(k)[1].unsqueeze(-1)
        scores = scores.gather(dim=1, index=ori_index.repeat(1, 1, nc))
        scores, index = scores.flatten(1).topk(k)
        idx = ori_index[torch.arange(batch_size)[..., None], index // nc]
        return scores[..., None], (index % nc)[..., None].float(), idx

    def fuse(self):
        self.cv2 = self.cv3 = None

class AttnResOBB(AttnResDetect):
    """YOLO OBB detection head for detection with rotation models.

    This class extends the Detect head to include oriented bounding box prediction with rotation angles.

    Attributes:
        ne (int): Number of extra parameters.
        cv4 (nn.ModuleList): Convolution layers for angle prediction.
        angle (torch.Tensor): Predicted rotation angles.

    Methods:
        forward: Concatenate and return predicted bounding boxes and class probabilities.
        decode_bboxes: Decode rotated bounding boxes.

    Examples:
        Create an OBB detection head
        >>> obb = OBB(nc=80, ne=1, ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = obb(x)
    """

    def __init__(self, nc: int = 80, ne: int = 1, reg_max=16, end2end=False, ch: tuple = ()):
        """Initialize OBB with number of classes `nc` and layer channels `ch`.

        Args:
            nc (int): Number of classes.
            ne (int): Number of extra parameters.
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__(nc, reg_max, end2end, ch)
        self.ne = ne  # number of extra parameters

        c4 = max(ch[0] // 4, self.ne)
        # 【修改 2】: 將原來的 nn.Sequential 替換為 AttnResOBBHead
        # 原代碼: self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.ne, 1)) for x in ch)
        self.cv4 = nn.ModuleList(
            AttnResOBBHead(x, self.ne, c4) for x in ch
        )
        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)

    @property
    def one2many(self):
        """Returns the one-to-many head components, here for backward compatibility."""
        return dict(box_head=self.cv2, cls_head=self.cv3, angle_head=self.cv4)

    @property
    def one2one(self):
        """Returns the one-to-one head components."""
        return dict(box_head=self.one2one_cv2, cls_head=self.one2one_cv3, angle_head=self.one2one_cv4)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode predicted bounding boxes and class probabilities, concatenated with rotation angles."""
        # For decode_bboxes convenience
        self.angle = x["angle"]  # TODO: need to test obb
        preds = super()._inference(x)
        return torch.cat([preds, x["angle"]], dim=1)

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module, cls_head: torch.nn.Module, angle_head: torch.nn.Module
    ) -> torch.Tensor:
        """Concatenates and returns predicted bounding boxes, class probabilities, and angles."""
        preds = super().forward_head(x, box_head, cls_head)
        if angle_head is not None:
            bs = x[0].shape[0]  # batch size
            angle = torch.cat(
                [angle_head[i](x[i]).view(bs, self.ne, -1) for i in range(self.nl)], 2
            )  # OBB theta logits
            angle = (angle.sigmoid() - 0.25) * math.pi  # [-pi/4, 3pi/4]
            preds["angle"] = angle
        return preds

    def decode_bboxes(self, bboxes: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """Decode rotated bounding boxes."""
        return dist2rbox(bboxes, self.angle, anchors, dim=1)

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        """Post-process YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc + ne) with last dimension
                format [x, y, w, h, class_probs, angle].

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 7) and last
                dimension format [x, y, w, h, max_class_prob, class_index, angle].
        """
        boxes, scores, angle = preds.split([4, self.nc, self.ne], dim=-1)
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        boxes = boxes.gather(dim=1, index=idx.repeat(1, 1, 4))
        angle = angle.gather(dim=1, index=idx.repeat(1, 1, self.ne))
        return torch.cat([boxes, scores, conf, angle], dim=-1)

    def fuse(self) -> None:
        """Remove the one2many head for inference optimization."""
        self.cv2 = self.cv3 = self.cv4 = None


class AttnResPose(AttnResDetect):
    """YOLO Pose head for keypoints models.

    This class extends the Detect head to include keypoint prediction capabilities for pose estimation tasks.

    Attributes:
        kpt_shape (tuple): Number of keypoints and dimensions (2 for x,y or 3 for x,y,visible).
        nk (int): Total number of keypoint values.
        cv4 (nn.ModuleList): Convolution layers for keypoint prediction.

    Methods:
        forward: Perform forward pass through YOLO model and return predictions.
        kpts_decode: Decode keypoints from predictions.

    Examples:
        Create a pose detection head
        >>> pose = Pose(nc=80, kpt_shape=(17, 3), ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = pose(x)
    """

    def __init__(self, nc: int = 80, kpt_shape: tuple = (17, 3), reg_max=16, end2end=False, ch: tuple = ()):
        """Initialize YOLO network with default parameters and Convolutional Layers.

        Args:
            nc (int): Number of classes.
            kpt_shape (tuple): Number of keypoints, number of dims (2 for x,y or 3 for x,y,visible).
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__(nc, reg_max, end2end, ch)
        self.kpt_shape = kpt_shape  # number of keypoints, number of dims (2 for x,y or 3 for x,y,visible)
        self.nk = kpt_shape[0] * kpt_shape[1]  # number of keypoints total

        c4 = max(ch[0] // 4, self.nk)
        # 【修改 2】: 將原來的 nn.Sequential 替換為 AttnResOBBHead
        # 原代碼: self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nk, 1)) for x in ch)
        self.cv4 = nn.ModuleList(
            AttnResPoseHead(x, self.nk, c4) for x in ch
        )
        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)

    @property
    def one2many(self):
        """Returns the one-to-many head components, here for backward compatibility."""
        return dict(box_head=self.cv2, cls_head=self.cv3, pose_head=self.cv4)

    @property
    def one2one(self):
        """Returns the one-to-one head components."""
        return dict(box_head=self.one2one_cv2, cls_head=self.one2one_cv3, pose_head=self.one2one_cv4)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode predicted bounding boxes and class probabilities, concatenated with keypoints."""
        preds = super()._inference(x)
        return torch.cat([preds, self.kpts_decode(x["kpts"])], dim=1)

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module, cls_head: torch.nn.Module, pose_head: torch.nn.Module
    ) -> torch.Tensor:
        """Concatenates and returns predicted bounding boxes, class probabilities, and keypoints."""
        preds = super().forward_head(x, box_head, cls_head)
        if pose_head is not None:
            bs = x[0].shape[0]  # batch size
            preds["kpts"] = torch.cat([pose_head[i](x[i]).view(bs, self.nk, -1) for i in range(self.nl)], 2)
        return preds

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        """Post-process YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc + nk) with last dimension
                format [x, y, w, h, class_probs, keypoints].

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 6 + self.nk) and
                last dimension format [x, y, w, h, max_class_prob, class_index, keypoints].
        """
        boxes, scores, kpts = preds.split([4, self.nc, self.nk], dim=-1)
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        boxes = boxes.gather(dim=1, index=idx.repeat(1, 1, 4))
        kpts = kpts.gather(dim=1, index=idx.repeat(1, 1, self.nk))
        return torch.cat([boxes, scores, conf, kpts], dim=-1)

    def fuse(self) -> None:
        """Remove the one2many head for inference optimization."""
        self.cv2 = self.cv3 = self.cv4 = None

    def kpts_decode(self, kpts: torch.Tensor) -> torch.Tensor:
        """Decode keypoints from predictions."""
        ndim = self.kpt_shape[1]
        bs = kpts.shape[0]
        if self.export:
            y = kpts.view(bs, *self.kpt_shape, -1)
            a = (y[:, :, :2] * 2.0 + (self.anchors - 0.5)) * self.strides
            if ndim == 3:
                a = torch.cat((a, y[:, :, 2:3].sigmoid()), 2)
            return a.view(bs, self.nk, -1)
        else:
            y = kpts.clone()
            if ndim == 3:
                if NOT_MACOS14:
                    y[:, 2::ndim].sigmoid_()
                else:  # Apple macOS14 MPS bug https://github.com/ultralytics/ultralytics/pull/21878
                    y[:, 2::ndim] = y[:, 2::ndim].sigmoid()
            y[:, 0::ndim] = (y[:, 0::ndim] * 2.0 + (self.anchors[0] - 0.5)) * self.strides
            y[:, 1::ndim] = (y[:, 1::ndim] * 2.0 + (self.anchors[1] - 0.5)) * self.strides
            return y
