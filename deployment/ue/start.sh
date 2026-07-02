#!/bin/bash

export USER=root
export DISPLAY=:1

rm -rf /tmp/.X1-lock /tmp/.X11-unix/X1
service dbus start
mkdir -p /root/.vnc

cat << EOF > /root/.vnc/xstartup
#!/bin/sh
unset SESSION_MANAGER
unset DBUS_SESSION_BUS_ADDRESS
exec startxfce4
EOF

chmod +x /root/.vnc/xstartup

# init VNC server
vncserver :1 -geometry 1280x800 -depth 24
websockify --web=/usr/share/novnc/ 6080 localhost:5901 &
# mantain container up
tail -f /dev/null