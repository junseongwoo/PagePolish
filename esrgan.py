"""RRDBNet (Real-ESRGAN x2plus) inference, tiled. CUDA (fp16) when available, else CPU."""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf, gc=32):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = RDB(nf, gc), RDB(nf, gc), RDB(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, scale=4, num_in_ch=3, nf=64, nb=23, gc=32):
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch *= 4
        self.conv_first = nn.Conv2d(num_in_ch, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        if self.scale == 2:
            x = F.pixel_unshuffle(x, 2)
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def load(path, scale):
    net = RRDBNet(scale=scale)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = sd.get("params_ema", sd.get("params", sd))
    net.load_state_dict(sd, strict=True)
    return net.eval()


@torch.no_grad()
def upscale(net, bgr: np.ndarray, tile: int = 256, pad: int = 12, device: str = "cpu", half: bool = False) -> np.ndarray:
    s = net.scale
    H0, W0 = bgr.shape[:2]
    bgr = cv2.copyMakeBorder(bgr, 0, H0 % 2, 0, W0 % 2, cv2.BORDER_REPLICATE)
    img = torch.from_numpy(bgr[..., ::-1].copy()).permute(2, 0, 1).float()[None] / 255.0
    _, _, h, w = img.shape
    out = np.empty((h * s, w * s, 3), np.uint8)
    dtype = torch.float16 if half else torch.float32
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(0, y - pad), max(0, x - pad)
            y1, x1 = min(h, y + tile + pad), min(w, x + tile + pad)
            o = net(img[..., y0:y1, x0:x1].to(device, dtype)).float().clamp(0, 1)
            ty, tx = (y - y0) * s, (x - x0) * s
            hh, ww = (min(h, y + tile) - y) * s, (min(w, x + tile) - x) * s
            piece = o[0, :, ty:ty + hh, tx:tx + ww].permute(1, 2, 0).cpu().numpy()
            out[y * s:y * s + hh, x * s:x * s + ww] = (piece[..., ::-1] * 255).round().astype(np.uint8)
    return out[:H0 * s, :W0 * s]
