#!/bin/bash
# (Re)start TORCS on the GUI container's virtual display and drive its menus into a quick race.
#
#   gui_race.sh [race.xml]        default race file: /shared/race.xml (else the built-in quick race)
#
# Exits 0 once the SCR server is waiting for its client on UDP 3001 (inside the container), so the
# caller can connect immediately; exits 1 if that did not happen after several attempts.
# Each attempt kills any running TORCS, rewrites the user config (resolution, camera, on-screen
# boards), launches TORCS (stdout -> /tmp/torcs.log) and clicks the button that sits at the same
# place in the main, race and quick-race menus (Race -> Quick Race -> New Race) whenever the screen
# has settled, until the SCR port is bound. Extra clicks are harmless: each one that lands advances
# exactly one menu, and the loading screen has no buttons.
#
# Environment: GUI_W / GUI_H (window size = Xvfb size, default 1280x720), TORCS_CAM_HEAD / TORCS_CAM (camera:
# head list 0 = F2 chase cams, cam 1 = 10 m behind the car), TORCS_TIMEOUT_US, GUI_ATTEMPTS,
# GUI_ATTEMPT_S, GUI_STABLE_MS.
export DISPLAY="${DISPLAY:-:1}"
RACE="${1:-/shared/race.xml}"
[ -f "$RACE" ] || RACE=/opt/torcs/share/games/torcs/config/raceman/quickrace.xml
TIMEOUT_US="${TORCS_TIMEOUT_US:-900000}"
CAM_HEAD="${TORCS_CAM_HEAD:-0}"
CAM="${TORCS_CAM:-1}"
ATTEMPTS="${GUI_ATTEMPTS:-3}"
ATTEMPT_S="${GUI_ATTEMPT_S:-40}"     # give up on an attempt (and restart TORCS) after this long
STABLE_MS="${GUI_STABLE_MS:-700}"    # click when the screen has not changed for this long
CFG=/root/.torcs/config
LOG=/tmp/torcs.log

GUI_W="${GUI_W:-1280}"; GUI_H="${GUI_H:-720}"
# the menu button, given in TORCS's 640x480 menu coordinates, scaled to the window
BTN_X=$(( 320 * GUI_W / 640 )); BTN_Y=$(( 87 * GUI_H / 480 ))

log() { echo "[gui_race $(date +%T.%N | cut -c1-12)] $*"; }

now_ms() { echo $(( $(date +%s%N) / 1000000 )); }
screen_hash() { xwd -root -silent 2>/dev/null | md5sum | cut -c1-32; }   # ~30 ms

scr_port_bound() { grep -qi ':0BB9 ' /proc/net/udp; }   # 0x0BB9 = 3001

stop_torcs() {
    pkill -9 -x torcs-bin 2>/dev/null   # nothing to save: the config is rewritten every time
    for _ in $(seq 50); do pgrep -x torcs-bin >/dev/null || return 0; sleep 0.1; done
    pkill -9 -x torcs-bin 2>/dev/null; sleep 0.3
}

write_config() {
    # first run in this container: let TORCS's own setup script create ~/.torcs
    [ -f "$CFG/screen.xml" ] || (mkdir -p /root/.torcs && cd /opt/torcs/share/games/torcs \
        && bash /opt/torcs/lib/torcs/setup_linux.sh /root/.torcs > /dev/null 2>&1)
    mkdir -p "$CFG/raceman"
    # resolution: TORCS reads x/y (+ window width/height) from screen.xml
    sed -i -E \
        -e 's|(<attnum name="x" val=")[0-9]+|\1'"$GUI_W"'|' \
        -e 's|(<attnum name="y" val=")[0-9]+|\1'"$GUI_H"'|' \
        -e 's|(<attstr name="fullscreen" in="yes,no" val=")[a-z]+|\1no|' \
        "$CFG/screen.xml"
    grep -q '"window width"' "$CFG/screen.xml" || sed -i -E \
        's|(<attnum name="y" val="[0-9]+"/>)|\1\n    <attnum name="window width" val="'"$GUI_W"'"/>\n    <attnum name="window height" val="'"$GUI_H"'"/>|' \
        "$CFG/screen.xml"
    sed -i -E \
        -e 's|(<attnum name="window width" val=")[0-9]+|\1'"$GUI_W"'|' \
        -e 's|(<attnum name="window height" val=")[0-9]+|\1'"$GUI_H"'|' \
        "$CFG/screen.xml"
    # camera + on-screen boards for screen 0 (TORCS rewrites this file when the camera changes,
    # so it is regenerated every time): chase cam, no fps/debug text, no G-graph, no leader board
    python3 - "$CFG/graph.xml" "$CAM_HEAD" "$CAM" <<'EOF' 2>/dev/null || true
import re, sys
path, head, cam = sys.argv[1:]
xml = open(path).read()
mode = f'''<section name="Display Mode">
    <section name="0">
      <attnum name="camera head list" val="{head}"/>
      <attnum name="camera" val="{cam}"/>
      <attnum name="enable mirror" val="0"/>
      <attnum name="debug info" val="0"/>
      <attnum name="driver board" val="1"/>
      <attnum name="leader board" val="0"/>
      <attnum name="driver counter" val="1"/>
      <attnum name="G graph" val="0"/>
      <attnum name="arcade" val="0"/>
      <attnum name="fovy-{head}-{cam}" val="40"/>
    </section>
  </section>'''
# Performance (software rendering): no smoke or skid marks, simple wheels, shorter view distances.
for name, val in (("smoke value", "0"), ("skid value", "0"), ("Level Factor", "0.7"), ("Map Factor", "0.7")):
    xml = re.sub(r'(<attnum name="%s" val=")[^"]*' % re.escape(name), r"\g<1>" + val, xml)
xml = re.sub(r'(<attstr name="wheel rendering" val=")[^"]*', r"\g<1>simple", xml)
i = xml.find('<section name="Display Mode">')
xml = (xml[:i] if i >= 0 else xml.replace('</params>', '')) + mode + '\n\n</params>\n'
open(path, "w").write(xml)
EOF
    cp "$RACE" "$CFG/raceman/quickrace.xml"
}

start_torcs() {
    : > "$LOG"
    # detached, own session, all fds on the log (so callers piping our output don't wait for TORCS)
    (cd /root && exec setsid stdbuf -oL -eL torcs -nofuel -nodamage -nolaptime -t "$TIMEOUT_US") \
        >> "$LOG" 2>&1 < /dev/null &
}

for attempt in $(seq "$ATTEMPTS"); do
    stop_torcs
    write_config
    start_torcs
    log "attempt $attempt: TORCS started (${GUI_W}x${GUI_H}, race $(grep -o 'name="name" val="[^"]*"' "$RACE" | sed -n 2p))"
    # wait for the TORCS window to be mapped
    for _ in $(seq 100); do xdotool search --onlyvisible --name torcs >/dev/null 2>&1 && break; sleep 0.1; done
    xdotool mousemove "$BTN_X" "$BTN_Y" 2>/dev/null
    # Click whenever the screen has been still for STABLE_MS (menu drawn, nothing loading) and the
    # SCR port is not bound yet: each click that lands advances one menu; a click that gets lost
    # (menu not ready yet) or lands on the loading screen is harmless and simply repeated.
    start=$(now_ms); last_change=$start; last_click=0; clicks=0; prev=""
    while [ $(( $(now_ms) - start )) -lt $(( ATTEMPT_S * 1000 )) ]; do
        if scr_port_bound; then
            xdotool mousemove "$((GUI_W - 1))" "$((GUI_H - 1))" 2>/dev/null   # park the pointer
            log "SCR server waiting on port 3001 after $clicks clicks"
            exit 0
        fi
        pgrep -x torcs-bin >/dev/null || { log "TORCS exited"; break; }
        h=$(screen_hash); t=$(now_ms)
        if [ "$h" != "$prev" ]; then prev=$h; last_change=$t; fi
        if [ $(( t - last_change )) -ge "$STABLE_MS" ] && [ $(( t - last_click )) -ge "$STABLE_MS" ]; then
            xdotool mousemove "$BTN_X" "$BTN_Y" click 1 2>/dev/null
            clicks=$((clicks + 1)); last_click=$t
        fi
        sleep 0.1
    done
    log "attempt $attempt failed; last log lines:"; tail -n 5 "$LOG"
done
exit 1
