#!/bin/bash
# Modes:
#   headless  (default)  run races back to back without graphics, as fast as the clients allow.
#                        The race file is /shared/race.xml if present (the host rewrites it to
#                        change track / laps / number of drivers), else a 1-lap g-track-1 race.
#   racer                headless TORCS + the in-container Python race worker (TCP 7000)
#   gui                  TORCS with its 3D view on a virtual display, streamed to the browser
#                        with noVNC at http://localhost:6080/vnc.html; /gui_race.sh (re)starts
#                        TORCS and clicks through the menus into the race (see below)
#   <anything else>      run that command
set -e
MODE="${1:-headless}"
TIMEOUT_US="${TORCS_TIMEOUT_US:-30000000}"  # wait up to 30 s for each client action: true lock-step (needs the patched build)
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
  racer)
    # headless TORCS loop in the background + the Python race worker (simulation/racer.py)
    ( while true; do
        torcs -r "$(race_file)" -nofuel -nodamage -nolaptime -t "$TIMEOUT_US" > /tmp/torcs.log 2>&1 || true
        sleep 0.05
      done ) &
    cd /work && exec python -m simulation.racer
    ;;
  gui)
    # Virtual display (GUI_W x GUI_H) streamed to the browser by noVNC on port 6080. TORCS itself is
    # (re)started by /gui_race.sh, which also drives its menus into a quick race on /shared/race.xml;
    # with GUI_AUTOSTART=0 the display comes up empty and the host calls
    # `docker exec <name> /gui_race.sh` for every race (that's what simulation/viewer.py does).
    export GUI_W="${GUI_W:-1280}" GUI_H="${GUI_H:-720}" DISPLAY=:1
    Xvfb :1 -screen 0 "${GUI_W}x${GUI_H}x24" +extension GLX -nolisten tcp > /tmp/xvfb.log 2>&1 &
    for _ in $(seq 50); do [ -e /tmp/.X11-unix/X1 ] && break; sleep 0.1; done
    # -wait/-defer 5 ms (default 20): poll and send screen changes sooner = less video lag
    x11vnc -display :1 -forever -shared -nopw -quiet -wait 5 -defer 5 -nonap > /tmp/x11vnc.log 2>&1 &
    websockify --web /usr/share/novnc 6080 localhost:5900 > /tmp/novnc.log 2>&1 &
    if [ "${GUI_AUTOSTART:-1}" = 1 ]; then /gui_race.sh > /tmp/gui_race.log 2>&1 & fi
    trap 'exit 0' TERM INT
    while true; do sleep 3600 & wait $!; done
    ;;
  *)
    exec "$@"
    ;;
esac
