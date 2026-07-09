FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    gnuradio \
    uhd-host \
    libuhd-dev \
    python3 \
    python3-pip \
    python3-numpy \
    python3-matplotlib \
    xfce4 \
    xfce4-goodies \
    xfce4-terminal \
    tigervnc-standalone-server \
    novnc \
    websockify \
    dbus-x11 \
    x11-xserver-utils \
    usbutils \
    net-tools \
    iproute2 \
    && rm -rf /var/lib/apt/lists/*

# UHD firmware
RUN uhd_images_downloader

WORKDIR /root

# VNC server
RUN mkdir ~/.vnc && \
    echo "detaction" | vncpasswd -f > ~/.vnc/passwd && \
    chmod 600 ~/.vnc/passwd

# Script de arranque
COPY start.sh /start.sh
USER root
RUN chmod +x /start.sh

EXPOSE 5901 6080

CMD ["/start.sh"]