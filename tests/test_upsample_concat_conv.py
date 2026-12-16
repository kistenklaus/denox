from helpers import run_denox
from images import create_random_png
from inference import onnx_infer, load_output_image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


class UpsampleConcatNet(nn.Module):
    def __init__(self, a_channels, b_channels, relu):
        super().__init__()
        torch.manual_seed(0)
        self.relu = relu
        self.conv0 = nn.Conv2d(3, b_channels, 3, padding=1)
        self.conv1 = nn.Conv2d(b_channels, a_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(a_channels + b_channels, 3, 3, padding=1)
        with torch.no_grad():
            self.conv2.bias.fill_(0.5)

    def forward(self, x):
        h = x.size(2)
        w = x.size(3)
        x = F.pad(x, (0, (2 - w % 2) % 2, 0, (2 - h % 2) % 2), mode="replicate")
        b = self.conv0(x)
        a = self.conv1(F.max_pool2d(b, 2))
        a = F.interpolate(a, scale_factor=2, mode="nearest")
        y = self.conv2(torch.cat((a, b), 1))
        y = F.relu(y) if self.relu else y
        return y[:, :, :h, :w]


@pytest.mark.parametrize("a_channels,b_channels", [(16, 16), (32, 16), (8, 24)])
@pytest.mark.parametrize("width,height", [(64, 64), (78, 46), (37, 21)])
@pytest.mark.parametrize("relu", [False, True])
def test_upsample_concat_conv(tmp_path, a_channels, b_channels, width, height, relu):
    onnx_path = tmp_path / "net.onnx"
    dnx_path = tmp_path / "net.dnx"
    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"

    dyn = torch.export.Dim.DYNAMIC
    with torch.no_grad():
        onnx = torch.onnx.export(
            UpsampleConcatNet(a_channels, b_channels, relu).half().eval(),
            (torch.ones(1, 3, 64, 64, dtype=torch.float16),),
            input_names=["input"],
            output_names=["output"],
            dynamic_shapes={"x": {2: dyn, 3: dyn}},
            dynamo=True,
        )
    onnx.save(onnx_path)
    output = run_denox("compile", onnx_path, "-o", dnx_path)
    assert output.returncode == 0
    create_random_png(input_path, width, height)
    output = run_denox("infer", dnx_path, "-i", input_path, "-o", output_path)
    assert output.returncode == 0

    ref = onnx_infer(onnx, input_path).clamp(0, 1)
    image = load_output_image(onnx, output_path)
    torch.testing.assert_close(image.float(), ref.float(), rtol=0, atol=0.02)
