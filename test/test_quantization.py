import torch
import bitsandbytes as bnb

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
INPUT_FEATURES = 1024
OUTPUT_FEATURES = 1024
BATCH_SIZE = 16

# ============================================================
# 2. QUANTIZATION TEST
# ============================================================

def test_4bit_quantization():
    print("\n4-Bit NF4 Quantization Test:")
    print("=" * 40)

    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()

    torch.manual_seed(SEED)

    # Create a standard BF16 linear layer
    original_layer = torch.nn.Linear(
        INPUT_FEATURES,
        OUTPUT_FEATURES,
        bias=False,
        dtype=torch.bfloat16
    )

    original_bytes = (
        original_layer.weight.numel()
        * original_layer.weight.element_size()
    )

    # Create a 4-bit quantized linear layer
    quantized_layer = bnb.nn.Linear4bit(
        INPUT_FEATURES,
        OUTPUT_FEATURES,
        bias=False,
        compute_dtype=torch.bfloat16,
        compress_statistics=True,
        quant_type="nf4"
    )

    # Copy the original weights
    quantized_layer.load_state_dict(
        original_layer.state_dict()
    )

    # Moving the layer to CUDA triggers quantization
    quantized_layer = quantized_layer.to("cuda")

    torch.cuda.synchronize()

    # Verify that quantization occurred
    assert quantized_layer.weight.is_cuda

    assert quantized_layer.weight.quant_state is not None

    assert quantized_layer.weight.dtype == torch.uint8

    assert not quantized_layer.weight.requires_grad

    quantized_bytes = (
        quantized_layer.weight.numel()
        * quantized_layer.weight.element_size()
    )

    compression_ratio = original_bytes / quantized_bytes

    print("Quantization type: NF4")
    print(f"Compute dtype: {quantized_layer.compute_dtype}")
    print(f"Storage dtype: {quantized_layer.weight.dtype}")
    print(f"Weight device: {quantized_layer.weight.device}")

    print(
        f"Original weight storage: "
        f"{original_bytes / (1024 ** 2):.2f} MiB"
    )

    print(
        f"Quantized weight storage: "
        f"{quantized_bytes / (1024 ** 2):.2f} MiB"
    )

    print(f"Weight compression ratio: {compression_ratio:.2f}x")

    print("4-bit quantization: PASSED")

    return quantized_layer

# ============================================================
# 3. FORWARD AND BACKWARD PROPAGATION
# ============================================================

def test_quantized_computation(quantized_layer):
    print("\nQuantized Computation Test:")
    print("=" * 40)

    inputs = torch.randn(
        BATCH_SIZE,
        INPUT_FEATURES,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True
    )

    # Forward propagation
    outputs = quantized_layer(inputs)

    torch.cuda.synchronize()

    assert outputs.is_cuda

    assert outputs.shape == (
        BATCH_SIZE,
        OUTPUT_FEATURES
    )

    assert torch.isfinite(outputs).all().item()

    print(f"Output shape: {outputs.shape}")
    print(f"Output dtype: {outputs.dtype}")
    print(f"Output device: {outputs.device}")
    print("Quantized forward propagation: PASSED")

    # Calculate a synthetic loss
    loss = outputs.float().square().mean()

    # Backward propagation through quantized weights
    loss.backward()

    torch.cuda.synchronize()

    assert torch.isfinite(loss).item()

    assert inputs.grad is not None
    assert inputs.grad.is_cuda
    assert torch.isfinite(inputs.grad).all().item()

    # Confirm that base weights remain frozen
    assert quantized_layer.weight.grad is None

    print(f"Loss: {loss.item():.6f}")
    print("Input gradient computation: PASSED")
    print("Frozen quantized weights: PASSED")
    print("Quantized backward propagation: PASSED")


# ============================================================
# 4. MAIN PROGRAM
# ============================================================

def main():
    print("Bitsandbytes GPU Quantization Tests")
    print("=" * 40)

    print(f"Bitsandbytes version: {bnb.__version__}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")

    assert torch.cuda.is_available()

    torch.cuda.reset_peak_memory_stats()

    quantized_layer = test_4bit_quantization()

    test_quantized_computation(quantized_layer)

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
    )

    print(f"\nPeak allocated GPU memory: {peak_memory:.2f} MiB")

    print("\nAll quantization tests passed!")


if __name__ == "__main__":
    main()
