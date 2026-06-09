import torch
import torch.nn as nn
import torchvision.models as models

TEMPLATE_SIZE = 128
SEARCH_SIZE = 256
STRIDE = 16
FEATURE_DIM = 256
BACKBONE_CHANNELS = 1024
TEMPLATE_FEAT = TEMPLATE_SIZE // STRIDE   # 8
SEARCH_FEAT = SEARCH_SIZE // STRIDE       # 16
NUM_TEMPLATE_TOKENS = TEMPLATE_FEAT ** 2  # 64
NUM_SEARCH_TOKENS = SEARCH_FEAT ** 2      # 256


class RGBT_Tracking_Transformer(nn.Module):
    def __init__(self, pretrained_backbone=True, use_gate=True, use_centerness=True):
        super().__init__()
        self.use_gate = use_gate
        self.use_centerness = use_centerness

        weights = models.ResNet50_Weights.DEFAULT if pretrained_backbone else None

        resnet_rgb = models.resnet50(weights=weights)
        self.backbone_rgb = nn.Sequential(
            resnet_rgb.conv1, resnet_rgb.bn1, resnet_rgb.relu, resnet_rgb.maxpool,
            resnet_rgb.layer1, resnet_rgb.layer2, resnet_rgb.layer3,
        )
        resnet_thermal = models.resnet50(weights=weights)
        self.backbone_thermal = nn.Sequential(
            resnet_thermal.conv1, resnet_thermal.bn1, resnet_thermal.relu, resnet_thermal.maxpool,
            resnet_thermal.layer1, resnet_thermal.layer2, resnet_thermal.layer3,
        )

        self.rgb_reduce = nn.Conv2d(BACKBONE_CHANNELS, FEATURE_DIM, kernel_size=1)
        self.thermal_reduce = nn.Conv2d(BACKBONE_CHANNELS, FEATURE_DIM, kernel_size=1)

        self.template_pos = nn.Parameter(torch.randn(1, NUM_TEMPLATE_TOKENS, FEATURE_DIM) * 0.02)
        self.search_pos = nn.Parameter(torch.randn(1, NUM_SEARCH_TOKENS, FEATURE_DIM) * 0.02)

        grid_y, grid_x = torch.meshgrid(
            torch.arange(SEARCH_FEAT), torch.arange(SEARCH_FEAT), indexing="ij"
        )
        self.register_buffer("grid_x", grid_x.reshape(1, -1).float())
        self.register_buffer("grid_y", grid_y.reshape(1, -1).float())

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=FEATURE_DIM, nhead=8, dim_feedforward=2048, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        self.gate_net = nn.Sequential(
            nn.Linear(FEATURE_DIM * 2, FEATURE_DIM),
            nn.LayerNorm(FEATURE_DIM),
            nn.GELU(),
            nn.Linear(FEATURE_DIM, FEATURE_DIM),
            nn.Sigmoid(),
        ) if use_gate else None
        self.fusion_refine = nn.Sequential(
            nn.Linear(FEATURE_DIM * 3, FEATURE_DIM),
            nn.LayerNorm(FEATURE_DIM),
            nn.GELU(),
        ) if use_gate else None
        self.simple_fuse = nn.Sequential(
            nn.Linear(FEATURE_DIM * 2, FEATURE_DIM),
            nn.LayerNorm(FEATURE_DIM),
            nn.GELU(),
        ) if not use_gate else None

        self.cls_head = nn.Sequential(
            nn.Linear(FEATURE_DIM, FEATURE_DIM),
            nn.LayerNorm(FEATURE_DIM),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(FEATURE_DIM, 1),
        )
        self.box_head = nn.Sequential(
            nn.Linear(FEATURE_DIM, FEATURE_DIM),
            nn.LayerNorm(FEATURE_DIM),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(FEATURE_DIM, 4),
        )
        self.centerness_head = nn.Sequential(
            nn.Linear(FEATURE_DIM, FEATURE_DIM // 2),
            nn.GELU(),
            nn.Linear(FEATURE_DIM // 2, 1),
        ) if use_centerness else None

    def _extract_and_reduce(self, img, backbone, reduce):
        feat = backbone(img)
        feat = reduce(feat)
        return feat.flatten(2).permute(0, 2, 1)

    def forward(self, template_rgb, template_thermal, search_rgb, search_thermal):
        t_rgb = self._extract_and_reduce(template_rgb, self.backbone_rgb, self.rgb_reduce)
        t_thr = self._extract_and_reduce(template_thermal, self.backbone_thermal, self.thermal_reduce)
        s_rgb = self._extract_and_reduce(search_rgb, self.backbone_rgb, self.rgb_reduce)
        s_thr = self._extract_and_reduce(search_thermal, self.backbone_thermal, self.thermal_reduce)

        t_rgb = t_rgb + self.template_pos
        t_thr = t_thr + self.template_pos
        s_rgb = s_rgb + self.search_pos
        s_thr = s_thr + self.search_pos

        rgb_tokens = torch.cat([t_rgb, s_rgb], dim=1)
        thr_tokens = torch.cat([t_thr, s_thr], dim=1)

        rgb_out = self.transformer(rgb_tokens)
        thr_out = self.transformer(thr_tokens)

        s_rgb_out = rgb_out[:, NUM_TEMPLATE_TOKENS:, :]
        s_thr_out = thr_out[:, NUM_TEMPLATE_TOKENS:, :]

        if self.use_gate:
            gate = self.gate_net(torch.cat([s_rgb_out, s_thr_out], dim=-1))
            fused = gate * s_rgb_out + (1.0 - gate) * s_thr_out
            refined = self.fusion_refine(
                torch.cat([fused, torch.abs(s_rgb_out - s_thr_out), gate], dim=-1)
            )
            gate_strength = gate.mean(dim=-1)
        else:
            refined = self.simple_fuse(torch.cat([s_rgb_out, s_thr_out], dim=-1))
            gate_strength = torch.zeros(refined.shape[0], refined.shape[1], device=refined.device)

        box_logits = self.box_head(refined)
        tx = torch.sigmoid(box_logits[..., 0])
        ty = torch.sigmoid(box_logits[..., 1])
        tw = torch.sigmoid(box_logits[..., 2])
        th = torch.sigmoid(box_logits[..., 3])

        x_abs = (tx + self.grid_x) / float(SEARCH_FEAT)
        y_abs = (ty + self.grid_y) / float(SEARCH_FEAT)

        cls_logits = self.cls_head(refined).squeeze(-1)

        if self.use_centerness:
            centerness_logits = self.centerness_head(refined).squeeze(-1)
            quality_scores = torch.sigmoid(cls_logits) * torch.sigmoid(centerness_logits)
        else:
            centerness_logits = torch.zeros_like(cls_logits)
            quality_scores = torch.sigmoid(cls_logits)

        return {
            "boxes": torch.stack([x_abs, y_abs, tw, th], dim=-1),
            "cls_logits": cls_logits,
            "centerness_logits": centerness_logits,
            "quality_scores": quality_scores,
            "gate_strength": gate_strength,
        }
