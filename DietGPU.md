The DietGPU library currently contains two primary APIs, a C++ API that operates on raw device pointers, and a Python / PyTorch API that operates on PyTorch tensors.

- C++ API
- [Python API](https://github.com/facebookresearch/dietgpu/wiki/Python---PyTorch-API)

# Common API information

## Batching

The library takes an arbitrary batch of arrays (required contiguous memory layout; multi-dimensional PyTorch tensors are just interpreted as 1-d structure) to compress. Each tensor in the batch can be of a different size.

For the PyTorch API and the float compressor, all tensors in the batch must have the same dtype.

## Output size

Compressed data is written into a matrix on the device or into a collection of output arrays, where each matrix row or output array must be sized at least as large as `max_float_compressed_output_size` (float compressor) or `max_any_compressed_output_size` (byte-wise ANS compressor) in bytes, otherwise a memory access violation may occur.

Only the device knows the actual compressed length (the act of compressing determines the compressed length), and the host, if it wishes to truncate or copy the data elsewhere, needs to copy this information back to the host. To be fully asynchronous (and to allow the d2h sync to be deferred to the point when it is needed), the destination of the memcpy on the host may want to be pinned memory.

