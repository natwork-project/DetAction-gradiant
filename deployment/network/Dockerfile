FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y \
      software-properties-common && \
    add-apt-repository -y ppa:ettusresearch/uhd && \
    apt-get update && \
    apt-get install -y \
      git \
      cmake \
      make \
      gcc \
      g++ \
      pkg-config \
      libmbedtls-dev \
      libsctp-dev \
      libyaml-cpp-dev \
      libgtest-dev \
      libfftw3-dev \
      libuhd-dev \
      uhd-host \
      libzmq3-dev \
      patch \
      tar \
      mawk && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /src

# Clonar OCUDU
RUN git clone https://gitlab.com/ocudu/ocudu.git

# Copiar el parche y permisos de ejecución
COPY apply_ocudu_phy_metrics.sh /src/apply_ocudu_phy_metrics.sh
RUN chmod +x /src/apply_ocudu_phy_metrics.sh
# Aplicar el parche sobre el código fuente de OCUDU
RUN /src/apply_ocudu_phy_metrics.sh /src/ocudu
# Compilar OCUDU
WORKDIR /src/ocudu/build

RUN cmake .. && \
    make -j"$(nproc)"

RUN make DESTDIR=/install install


FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y \
        software-properties-common && \
    add-apt-repository -y ppa:ettusresearch/uhd && \
    apt-get update && \
    apt-get install -y \
        libmbedtls14 \
        libsctp1 \
        libyaml-cpp0.8 \
        libfftw3-double3 \
        libuhd-dev \
        uhd-host \
        libzmq5 && \
    rm -rf /var/lib/apt/lists/* && \
    uhd_images_downloader

COPY --from=builder /install/ /

WORKDIR /etc/ocudu

CMD ["/bin/bash"]