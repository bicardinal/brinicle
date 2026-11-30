# syntax=docker/dockerfile:1
# brinicle-server: the vector engine over HTTP, no Python in the image.
#
#   docker build -t brinicle .
#   docker run -p 1984:1984 -v brinicle_data:/data brinicle
#
# Build arguments:
#   BRINICLE_MARCH  -march for the engine (default x86-64-v3 = AVX2 + FMA;
#                   x86-64-v4 for AVX-512 hosts). SIMD is chosen at compile
#                   time, so the image runs only on CPUs with these features.
#   BUILD_IMAGE / RUN_IMAGE  base images, e.g. to use a registry mirror.
#   APT_MIRROR      replaces http://deb.debian.org in apt sources,
#                   e.g. --build-arg APT_MIRROR=https://mirror.example.org
#
# The Debian base images have no CA certificates, so an HTTPS apt mirror needs
# the host's bundle. It is mounted only while apt runs and is not kept:
#   --secret id=ca,src=/etc/ssl/certs/ca-certificates.crt

ARG BUILD_IMAGE=debian:trixie
ARG RUN_IMAGE=debian:trixie-slim

FROM ${BUILD_IMAGE} AS build
ARG APT_MIRROR=
ARG BRINICLE_MARCH=x86-64-v3
RUN --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt,required=false \
    set -eux; \
    if [ -n "$APT_MIRROR" ]; then \
        sed -i "s|http://deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi; \
    apt-get -o APT::Update::Error-Mode=any update; \
    apt-get install -y --no-install-recommends g++ cmake make; \
    rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY brinicle/src brinicle/src
COPY server server
RUN set -eux; \
    cmake -S server -B build -DBRINICLE_MARCH="${BRINICLE_MARCH}"; \
    cmake --build build -j"$(nproc)"; \
    strip build/brinicle-server; \
    mkdir /out; \
    cp build/brinicle-server /out/; \
    cp "$(g++ -print-file-name=libgomp.so.1)" /out/

# The runtime stage needs only libgomp from the toolchain, taken from the
# build stage above, so it runs no apt and needs no network.
FROM ${RUN_IMAGE}
COPY --from=build /out/libgomp.so.1 /usr/local/lib/
COPY --from=build /out/brinicle-server /usr/local/bin/
RUN set -eux; \
    ldconfig; \
    useradd --system --uid 10001 --no-create-home brinicle; \
    mkdir /data; \
    chown brinicle /data

USER brinicle
ENV BRINICLE_DATA_DIR=/data \
    BRINICLE_PORT=1984
VOLUME /data
EXPOSE 1984
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD ["brinicle-server", "healthcheck"]
ENTRYPOINT ["brinicle-server"]
