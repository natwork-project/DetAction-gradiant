FROM ubuntu:20.04
ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends software-properties-common && \
    add-apt-repository ppa:ettusresearch/uhd --yes && \
    apt-get update && \
    apt-get install -y --no-install-recommends uhd-host python3-uhd python3-numpy && \
    rm -rf /var/lib/apt/lists/*

# Bake the B2xx (B200/B210/B200mini) FPGA/firmware images into the image so no
# internet access is needed on the server at run time.
RUN uhd_images_downloader -t b2xx

WORKDIR /opt/jammer
COPY entrypoint.sh jam_waveform.py ./
RUN chmod +x entrypoint.sh

ENTRYPOINT ["/opt/jammer/entrypoint.sh"]
