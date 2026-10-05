#!/bin/bash
# Modes:
#   headless  (default)  run races back to back without graphics, as fast as the clients allow.
#                        The race file is /shared/race.xml if present (the host rewrites it to
#                        change track / laps / number of drivers), else a 1-lap g-track-1 race.
#   gui                  TORCS with its 3D view on a virtual display, streamed to the browser
#                        with noVNC at http://localhost:6080/vnc.html
#   <anything else>      run that command
set -e
MODE="${1:-headless}"
TIMEOUT_US="${TORCS_TIMEOUT_US:-900000}"   # wait up to 0.9 s for each client action: lock-step
DEFAULT_RACE=/opt/torcs/share/games/torcs/config/raceman/quickrace.xml

race_file() {
    if [ -f /shared/race.xml ]; then echo /shared/race.xml; else echo "$DEFAULT_RACE"; fi
}

case "$MODE" in
  headless)
    while true; do
        torcs -r "$(race_file)" -nofuel -nodamage -nolaptime -t "$TIMEOUT_US" > /tmp/torcs.log 2>&1 || true
        sleep 0.1
    done
    ;;
  gui)
    Xvfb :1 -screen 0 1280x720x24 +extension GLX &
    export DISPLAY=:1
    sleep 1
    x11vnc -display :1 -forever -shared -nopw -quiet &
    websockify --web /usr/share/novnc 6080 localhost:5900 > /tmp/novnc.log 2>&1 &
    cp "$(race_file)" /root/.torcs/config/raceman/quickrace.xml 2>/dev/null || true
    exec torcs -nofuel -nodamage -nolaptime -t "$TIMEOUT_US"
    ;;
  *)
    exec "$@"
    ;;
esac
