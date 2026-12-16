from helpers import run_denox
from images import create_random_png
from inference import onnx_infer, load_output_image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


class UpsampleConcatNet(nn.Module):
    def __init__(self, a_channels, b_channels, relu, upsampled_first=True):
        super().__init__()
        torch.manual_seed(0)
        self.relu = relu
        self.upsampled_first = upsampled_first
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
        y = self.conv2(torch.cat((a, b) if self.upsampled_first else (b, a), 1))
        y = F.relu(y) if self.relu else y
        return y[:, :, :h, :w]


@pytest.mark.parametrize("a_channels,b_channels", [(16, 16), (32, 16), (8, 24)])
@pytest.mark.parametrize("width,height", [(64, 64), (78, 46), (37, 21)])
@pytest.mark.parametrize("relu", [False, True])
@pytest.mark.parametrize("upsampled_first", [True, False])
def test_upsample_concat_conv(
    tmp_path, a_channels, b_channels, width, height, relu, upsampled_first
):
    onnx_path = tmp_path / "net.onnx"
    dnx_path = tmp_path / "net.dnx"
    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"

    dyn = torch.export.Dim.DYNAMIC
    with torch.no_grad():
        onnx = torch.onnx.export(
            UpsampleConcatNet(a_channels, b_channels, relu, upsampled_first)
            .half()
            .eval(),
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


class UpsampleConvNet(nn.Module):
    def __init__(self, channels, kernel, padding, stride, relu):
        super().__init__()
        torch.manual_seed(0)
        self.relu = relu
        self.conv0 = nn.Conv2d(3, channels, 3, padding=1)
        self.conv1 = nn.Conv2d(channels, 3, kernel, padding=padding, stride=stride)
        with torch.no_grad():
            self.conv1.bias.fill_(0.5)

    def forward(self, x):
        x = F.interpolate(self.conv0(x), scale_factor=2, mode="nearest")
        y = self.conv1(x)
        return F.relu(y) if self.relu else y


@pytest.mark.parametrize(
    "kernel,padding,stride",
    [(3, 1, 1), (3, 0, 1), (5, 2, 1), (1, 0, 1), (2, 0, 1), (3, 1, 2)],
)
@pytest.mark.parametrize("channels", [16, 32])
@pytest.mark.parametrize("width,height", [(32, 32), (37, 21)])
@pytest.mark.parametrize("relu", [False, True])
def test_upsample_conv(tmp_path, kernel, padding, stride, channels, width, height, relu):
    onnx_path = tmp_path / "net.onnx"
    dnx_path = tmp_path / "net.dnx"
    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"

    dyn = torch.export.Dim.DYNAMIC
    with torch.no_grad():
        onnx = torch.onnx.export(
            UpsampleConvNet(channels, kernel, padding, stride, relu).half().eval(),
            (torch.ones(1, 3, 32, 32, dtype=torch.float16),),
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
