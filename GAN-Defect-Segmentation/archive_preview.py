"""从 ModelScope 读取配对图片与历史权重，生成单张对照图。"""

import hashlib
import io
import zipfile
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


DATASET = "SindreYang/SindreVision"
HASHES = {
    "images.zip": "4d5edd1129b22268d02c2a850eb3c4deb8b8a2fd564693535df9f9061244a9e7",
    "last_model.pt": "07997590a09d65a3aa9e261f694ccf64169111ea555cd56da6b65384f8583ebe",
}


def resource(name: str) -> Path:
    """下载或复用 SDK 缓存，在读取图片或加载权重前验证 SHA-256。"""
    from modelscope import dataset_file_download

    path = Path(dataset_file_download(
        DATASET, f"GAN-Defect-Segmentation/{name}", revision="master"
    ))
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != HASHES[name]:
            raise ValueError(f"资源校验失败，请检查缓存或远端版本：{path}")
    return path


class ImagePairs(torch.utils.data.Dataset):
    """按需从已校验的压缩包读取左右拼接图，返回与 ImageFolder 相同的二元组。"""

    def __init__(self, transform=None):
        self.path = resource("images.zip")
        self.transform = transform
        with zipfile.ZipFile(self.path) as archive:
            self.names = sorted(archive.namelist())
        if len(set(self.names)) != 300 or len(self.names) != 300:
            raise ValueError("历史数据集应包含 300 张图片")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        with zipfile.ZipFile(self.path) as archive:
            image = Image.open(io.BytesIO(archive.read(self.names[index]))).convert("RGB")
        if image.size != (512, 256):
            raise ValueError(f"拼接图尺寸不符：{self.names[index]}")
        return (self.transform(image) if self.transform else image), 0


class ArchiveGenerator(nn.Module):
    """根据检查点参数名和形状重建八层 Pix2Pix U-Net，仅用于推理。"""

    def __init__(self):
        super().__init__()
        channels = (3, 64, 128, 256, 512, 512, 512, 512, 512)
        for i in range(1, 9):
            self.add_module(f"conv{i}", nn.Conv2d(channels[i-1], channels[i], 4, 2, 1))
            if 1 < i < 8:
                self.add_module(f"conv{i}_bn", nn.BatchNorm2d(channels[i]))
        for i in range(1, 9):
            inputs = channels[9-i] * (1 if i == 1 else 2)
            outputs = channels[8-i]
            self.add_module(f"deconv{i}", nn.ConvTranspose2d(inputs, outputs, 4, 2, 1))
            if i < 8:
                self.add_module(f"deconv{i}_bn", nn.BatchNorm2d(outputs))

    def forward(self, x):
        """将归一化至 [-1, 1] 的 RGB 图转换为同尺寸的三通道预测。"""
        skips = []
        for i in range(1, 9):
            x = getattr(self, f"conv{i}")(x if i == 1 else F.leaky_relu(x, 0.2))
            if 1 < i < 8:
                x = getattr(self, f"conv{i}_bn")(x)
            skips.append(x)
        for i in range(1, 9):
            x = getattr(self, f"deconv{i}")(F.relu(x))
            if i < 8:
                x = getattr(self, f"deconv{i}_bn")(x)
                x = torch.cat((x, skips[-i-1]), dim=1)
        return x.tanh()


@torch.inference_mode()
def preview(index: int = 0) -> Path:
    """自动获取数据与模型，在 CPU 上生成原图、预测、标注对照图。"""
    from torchvision.transforms.functional import to_pil_image, to_tensor

    pairs = ImagePairs()
    image, _ = pairs[index]
    source = image.crop((256, 0, 512, 256))
    model = ArchiveGenerator().eval()
    state = torch.load(resource("last_model.pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(state["net"], strict=True)
    del state
    result = model(to_tensor(source).unsqueeze(0) * 2 - 1)[0]
    if not torch.isfinite(result).all():
        raise ValueError("模型输出含有非有限值")
    panel = Image.new("RGB", (768, 256))
    panel.paste(source)
    panel.paste(to_pil_image((result + 1) / 2), (256, 0))
    panel.paste(image.crop((0, 0, 256, 256)), (512, 0))
    path = Path("outputs") / f"preview-{index}.png"
    path.parent.mkdir(exist_ok=True)
    panel.save(path)
    return path


if __name__ == "__main__":
    print(preview())
