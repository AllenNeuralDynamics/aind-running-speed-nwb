# hash:sha256:8109b635229b148a8f1974dd274e9ad4f59a1218216a360d2997a34f2957bb03
ARG REGISTRY_HOST
FROM $REGISTRY_HOST/codeocean/code-server-python-extensions-pack:code-server4.129.0python3.12.4codeocean-mcp-serveruvpyreflyetc

ARG DEBIAN_FRONTEND=noninteractive
ARG GIT_ASKPASS
COPY git-ask-pass /

ENV VERSION=1.0

RUN pip install -U --no-cache-dir \
    aind-data-schema==2.9.2 \
    aind-nwb-utils==0.2.11 \
    h5py==3.11.0 \
    hdmf-zarr==0.13.0 \
    matplotlib==3.10.9 \
    pandas==2.2.2 \
    pynwb==4.2.0 \
    scipy==1.13.1
