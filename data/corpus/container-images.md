# Container Images

A container image is a packaged filesystem plus metadata describing how to run a process. Images follow the Open Container Initiative image specification, which allows images built by one tool to run under another runtime.

## Layers and Union Filesystems

An image is made of an ordered stack of read-only layers. Each layer is a tarball recording the files added, changed or deleted relative to the layer beneath it. At run time, a union filesystem such as overlayfs stacks the layers and adds a thin writable layer on top for the container. Files deleted in an upper layer are hidden using whiteout markers, but their bytes still exist in the lower layer, so deleting a large file in a later build step does not shrink the image.

Layers are identified by the SHA-256 digest of their content. Because identical layers have identical digests, they are stored once and shared between images on the same host and in the registry.

## Build Cache and Multi-stage Builds

Each instruction in a Dockerfile can produce a layer, and the builder reuses a cached layer when the instruction and its inputs are unchanged. Ordering matters: copying the dependency manifest and installing dependencies before copying the application source lets code changes reuse the expensive dependency layer.

Multi-stage builds use several FROM statements in one Dockerfile. Compilers and build tools live in an early stage, and only the finished artifacts are copied into a small final stage. This produces smaller images with a reduced attack surface.

## Registries and Tags

Images are distributed through registries. A tag such as latest is a mutable pointer that can be moved to a different image at any time. A digest reference is immutable, so production deployments that need reproducibility should pin images by digest rather than by tag.
