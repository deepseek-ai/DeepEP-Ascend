import torch

from deep_ep.utils.math import per_token_cast_back, per_token_cast_to_fp8


def test_empty_fp8_rows():
    for hidden in (0, 128, 129, 7168):
        x = torch.empty((0, hidden), dtype=torch.bfloat16)
        data, scales = per_token_cast_to_fp8(x)
        assert data.shape == x.shape and data.dtype == torch.float8_e4m3fn
        assert scales.shape == (0, (hidden + 127) // 128) and scales.dtype == torch.float32
        assert scales.view(torch.int16).shape == (0, 2 * scales.size(1))
        restored = per_token_cast_back(data, scales)
        assert restored.shape == x.shape and restored.dtype == x.dtype


def test_padded_fp8_blocks():
    x = torch.ones((2, 129), dtype=torch.bfloat16)
    x[:, -1] = 4
    data, scales = per_token_cast_to_fp8(x)
    torch.testing.assert_close(scales, torch.tensor([[1., 4.], [1., 4.]]) / 448)
    torch.testing.assert_close(per_token_cast_back(data, scales), x)


if __name__ == '__main__':
    test_empty_fp8_rows()
    test_padded_fp8_blocks()
