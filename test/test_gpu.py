import time
import torch

# ============================================================
# 1. CONFIGURATION
# ============================================================

MATRIX_SIZE = 2048
SEED = 42

# ============================================================
# 2. GPU ENVIRONMENT VERIFICATION
# ============================================================

def verify_gpu_environment():
    print("\nGPU Environment Verification:")
    print("=" * 40)

    assert torch.cuda.is_available(), "CUDA is unavailable."

    properties = torch.cuda.get_device_properties(0)

    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")
    print(f"GPU: {properties.name}")

    print(
        f"Total VRAM: "
        f"{properties.total_memory / (1024 ** 3):.2f} GiB"
    )

    print(
        f"BF16 supported: "
        f"{torch.cuda.is_bf16_supported()}"
    )

    print("GPU environment verification: PASSED")

# ============================================================
# 3. MATRIX MULTIPLICATION TEST
# ============================================================

def test_matrix_multiplication():
    print("\nMatrix Multiplication Test:")
    print("=" * 40)

    torch.manual_seed(SEED)

    # Create matrices on the CPU
    matrix_a = torch.randn(MATRIX_SIZE, MATRIX_SIZE)
    matrix_b = torch.randn(MATRIX_SIZE, MATRIX_SIZE)

    # Perform CPU computation
    start_time = time.perf_counter()

    cpu_result = torch.matmul(matrix_a, matrix_b)

    cpu_time = time.perf_counter() - start_time

    # Transfer matrices to the GPU
    gpu_a = matrix_a.to("cuda")
    gpu_b = matrix_b.to("cuda")

    # Warm up the GPU
    torch.matmul(gpu_a, gpu_b)
    torch.cuda.synchronize()

    # Perform GPU computation
    start_time = time.perf_counter()

    gpu_result = torch.matmul(gpu_a, gpu_b)

    torch.cuda.synchronize()

    gpu_time = time.perf_counter() - start_time

    # Compare CPU and GPU results
    max_difference = (
        cpu_result - gpu_result.cpu()
    ).abs().max().item()

    assert torch.allclose(
        cpu_result,
        gpu_result.cpu(),
        rtol = 1e-3,
        atol = 1e-2
    )

    print(f"Matrix dimensions: {MATRIX_SIZE} x {MATRIX_SIZE}")
    print(f"CPU computation time: {cpu_time:.6f} seconds")
    print(f"GPU computation time: {gpu_time:.6f} seconds")
    print(f"Observed GPU speedup: {cpu_time / gpu_time:.2f}x")
    print(f"Maximum numerical difference: {max_difference:.6f}")
    print(f"Result device: {gpu_result.device}")

    print("Matrix multiplication test: PASSED")


# ============================================================
# 4. BF16 PRECISION TEST
# ============================================================

def test_bf16_precision():
    print("\nBF16 Precision Test:")
    print("=" * 40)

    assert torch.cuda.is_bf16_supported()

    matrix_a = torch.randn(
        MATRIX_SIZE,
        MATRIX_SIZE,
        device = "cuda",
        dtype = torch.bfloat16
    )

    matrix_b = torch.randn(
        MATRIX_SIZE,
        MATRIX_SIZE,
        device = "cuda",
        dtype = torch.bfloat16
    )

    result = torch.matmul(matrix_a, matrix_b)

    torch.cuda.synchronize()

    assert result.dtype == torch.bfloat16
    assert result.is_cuda
    assert torch.isfinite(result).all().item()

    print(f"Result precision: {result.dtype}")
    print(f"Result device: {result.device}")
    print("Numerical stability: PASSED")

    print("BF16 precision test: PASSED")


# ============================================================
# 5. BACKPROPAGATION TEST
# ============================================================

def test_backpropagation():
    print("\nGPU Backpropagation Test:")
    print("=" * 40)

    # Create a small neural network on the GPU
    model = torch.nn.Sequential(
        torch.nn.Linear(128, 256),
        torch.nn.ReLU(),
        torch.nn.Linear(256, 10)
    ).to("cuda")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr = 0.001
    )

    loss_function = torch.nn.MSELoss()

    # Generate synthetic training data
    inputs = torch.randn(
        32, 128, device="cuda"
    )

    targets = torch.randn(
        32, 10, device="cuda"
    )

    # Perform several training iterations
    for step in range(5):
        optimizer.zero_grad()
        predictions = model(inputs)
        loss = loss_function(predictions, targets)
        loss.backward()

        assert torch.isfinite(loss).item()

        for parameter in model.parameters():
            assert parameter.grad is not None
            assert parameter.grad.is_cuda
            assert torch.isfinite(parameter.grad).all().item()

        optimizer.step()

        print(f"Training step {step + 1}: Loss = {loss.item():.6f}")

    print("Gradient computation: PASSED")
    print("Optimizer updates: PASSED")
    print("GPU backpropagation test: PASSED")


# ============================================================
# 6. MAIN PROGRAM
# ============================================================

def main():
    print("PyTorch GPU Computation Tests")
    print("=" * 40)

    torch.cuda.reset_peak_memory_stats()

    verify_gpu_environment()

    test_matrix_multiplication()

    test_bf16_precision()

    test_backpropagation()

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
    )

    print(f"\nPeak allocated GPU memory: {peak_memory:.2f} MiB")

    print("\nAll GPU computation tests passed!")

if __name__ == "__main__":
    main()