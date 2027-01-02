# Pyroclast on Linux in a container, for an AMD Radeon card. See docs/DOCKER.md.
# AMD's ROCm image is large (about 23 GB on disk). It is needed to build. The image that runs holds only the
# libraries the server uses.
ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04:10.2.0-full@sha256:21801c0ba1bc4aba31f81ab11fe576c43daa7f2c7f42bac7baaa4d2f75273f86
ARG BASE_IMAGE=ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09

FROM ${ROCM_IMAGE} AS base
ENV PYROCLAST_ROCM=/opt/rocm/core-10.2

FROM base AS build
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
# build.rs finds ccache by itself. It keeps the GPU code from one build to the next, so that much of it need not be compiled again.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ccache ca-certificates && rm -rf /var/lib/apt/lists/*
ENV CCACHE_DIR=/ccache
RUN curl -fsSL https://sh.rustup.rs -o /tmp/rustup-init.sh && sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain none && rm /tmp/rustup-init.sh
WORKDIR /build
# The Rust version the project names, in a layer of its own so that source changes do not fetch it again.
COPY rust-toolchain.toml ./
RUN rustup toolchain install
COPY . .
# Optional: build the GPU code for your chip only, for example --build-arg CHIPS=gfx1100
ARG CHIPS=
# If there is a folder `code` with finished GPU code, as in .github/workflows/release.yml, that is taken instead.
RUN --mount=type=cache,target=/ccache if [ -n "$CHIPS" ]; then export PYROCLAST_CHIPS="$CHIPS"; fi; if [ -d code ]; then export PYROCLAST_CODE=/build/code; fi; \
    ccache -z; cargo build --release && ccache -s

# Only the GPU code, for release.yml: --target code --output code
FROM build AS compiled
RUN mkdir /code && find target/release/build -name "*.co" -exec cp {} /code/ \; && ls /code/*.co
FROM scratch AS code
COPY --from=compiled /code/ /

# The whole ROCm image with Pyroclast in it, in case the small one lacks something: --target full
FROM base AS full
# On Linux, Python with Pillow opens the pictures of a chat. The page downloads models with curl.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-pil curl ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=build /build/target/release/pyroclast /usr/local/bin/pyroclast
# a new volume takes over these rights, whoever PUID is
RUN mkdir -m 1777 /notes /data
ENTRYPOINT ["pyroclast"]

# The HIP runtime and what it loads, without compilers and headers.
FROM base AS rocm-runtime
RUN set -e; mkdir -p /runtime$PYROCLAST_ROCM/lib; cd $PYROCLAST_ROCM/lib; \
    cp -a libamdhip64.so* libhsa-runtime64.so* libamd_comgr.so* libhsa-amd-aqlprofile64.so* \
          librocprofiler-register.so* librocm_kpack.so* rocm_sysdeps /runtime$PYROCLAST_ROCM/lib/

FROM ${BASE_IMAGE} AS runtime
ENV PYROCLAST_ROCM=/opt/rocm/core-10.2
# On Linux, Python with Pillow opens the pictures of a chat. The page downloads models with curl.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-pil curl ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=rocm-runtime /runtime/ /
COPY --from=build /build/target/release/pyroclast /usr/local/bin/pyroclast
# a new volume takes over these rights, whoever PUID is
RUN mkdir -m 1777 /notes /data
ENTRYPOINT ["pyroclast"]
