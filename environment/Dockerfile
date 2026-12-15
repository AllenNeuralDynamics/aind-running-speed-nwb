# hash:sha256:7774ddfc965b0e2768d3af97ea455ffdce87d241599731bb15ed5c84c413c693
ARG REGISTRY_HOST
FROM $REGISTRY_HOST/codeocean/code-server-python-extensions-pack:code-server4.129.0python3.12.4codeocean-mcp-serveruvpyreflyetc

ARG DEBIAN_FRONTEND=noninteractive
ARG GIT_ASKPASS
COPY git-ask-pass /

ENV VERSION=1.0

RUN --mount=type=secret,id=git-access-token \
    GIT_ACCESS_TOKEN="$(cat /run/secrets/git-access-token)" \
    pip install -U --no-cache-dir \
    aind-data-schema==2.9.2 \
    aind-nwb-utils==0.2.11 \
    h5py==3.11.0 \
    hdmf-zarr==0.13.0 \
    matplotlib==3.10.9 \
    pandas==2.2.2 \
    pynwb==4.2.0 \
    scipy==1.13.1 \
    watchtower==3.4.0 \
    -e git+https://github.com/AllenNeuralDynamics/log-schema.git@f09685e#egg=log-schema\&subdirectory=python
