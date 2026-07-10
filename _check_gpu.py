print("=" * 50)
print("Environment Check")
print("=" * 50)

# PyTorch first (to avoid DLL conflicts with Paddle)
try:
    import torch
    print(f"PyTorch version: {torch.__version__}")
    print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
except Exception as e:
    print(f"PyTorch: FAILED - {e}")

# PaddlePaddle
try:
    import paddle
    p_device = paddle.device.get_device()
    print(f"PaddlePaddle version: {paddle.version.full_version}")
    print(f"PaddlePaddle device: {p_device}")
    print(f"Paddle compiled with CUDA: {paddle.device.is_compiled_with_cuda()}")
except Exception as e:
    print(f"PaddlePaddle: FAILED - {e}")

print("Done.")
