# GPU Memory Hierarchy

Modern GPUs run thousands of threads in parallel, and their performance is very often limited by how quickly data can be moved rather than by arithmetic. Understanding the memory hierarchy is essential for writing fast kernels and for sizing machine learning workloads.

## Levels of the Hierarchy

Each thread has registers, the fastest storage, private to that thread. Threads in the same block share a small amount of on-chip shared memory, which is explicitly managed by the programmer and is far faster than off-chip memory. There is also an L1 cache per streaming multiprocessor and a larger L2 cache shared by the whole chip. Global memory, the large off-chip high bandwidth memory known as HBM on data center GPUs, has the most capacity but the highest latency.

## Coalescing and Arithmetic Intensity

Global memory is accessed in transactions. When the threads of a warp, a group of 32 threads, read consecutive addresses, the hardware coalesces their reads into a few wide transactions. Scattered access patterns waste bandwidth.

Arithmetic intensity is the number of floating point operations performed per byte moved from memory. The roofline model says that a kernel with low arithmetic intensity is memory bound, and one with high intensity is compute bound. Large matrix multiplications are compute bound, while elementwise operations and attention over long sequences are frequently memory bound. Kernel fusion raises arithmetic intensity by keeping intermediate results in registers or shared memory instead of writing them back to global memory.

## Memory During Inference

During large language model inference, GPU memory holds the model weights and the key-value cache. The KV cache stores the attention keys and values for every previous token so they are not recomputed, and it grows linearly with both sequence length and batch size. Techniques such as paged attention allocate the KV cache in fixed-size blocks to reduce fragmentation, which lets an inference server batch more concurrent requests.
