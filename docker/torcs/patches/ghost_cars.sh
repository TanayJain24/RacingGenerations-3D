#!/bin/bash
# Ghost-car mode for evolutionary training (enabled at runtime with TORCS_GHOST_CARS=1):
#   * car-to-car collisions are ignored (walls and track borders still work), and
#   * every car starts from the same grid spot, so N drivers race the same race "on top of
#     each other" and can be evaluated in one TORCS process.
set -e
cd /torcs-src

# 1) collide.cpp: the default SOLID response is only used for car-car pairs (walls register
#    their own response), so returning early there disables car-car collisions only.
perl -0pi -e 's|(static void SimCarCollideResponse\(void \* /\*dummy\*/, DtObjectRef obj1, DtObjectRef obj2, const DtCollData \*collData\)\n\{)|$1\n\tstatic const int ghostCars = getenv("TORCS_GHOST_CARS") != NULL;\n\tif (ghostCars) return;|' src/modules/simu/simuv2/collide.cpp
perl -0pi -e 's|(#include "sim.h")|#include <stdlib.h>\n$1|' src/modules/simu/simuv2/collide.cpp

# 1b) Skip the SOLID collision pass entirely in ghost mode: with every car overlapping every
#     other car, SOLID would compute contacts for all pairs at every physics step (slow).
#     Track barriers are handled separately (SimCarCollideXYScene) and still work.
perl -0pi -e 's|(SimCarCollideCars\(tSituation \*s\)\n\{\n\ttCar \*car;\n\ttCarElt \*carElt;\n\tint i;\n)|$1\n\tstatic const int ghostSkip = getenv("TORCS_GHOST_CARS") != NULL;\n\tif (ghostSkip) return;\n|' src/modules/simu/simuv2/collide.cpp

# 1c) aero.cpp: no slipstream / dirty air between ghost cars (otherwise identical drivers
#     racing on top of each other still influence each other's drag).
perl -0pi -e 's|(\#include "sim.h")|#include <stdlib.h>\n$1|' src/modules/simu/simuv2/aero.cpp
perl -0pi -e 's|if \(airSpeed > 10\.0f\) \{|static const int ghostAero = getenv("TORCS_GHOST_CARS") != NULL;\n    if (airSpeed > 10.0f \&\& !ghostAero) {|' src/modules/simu/simuv2/aero.cpp

# 2) raceinit.cpp: put the whole grid on one spot (centre of the track) in ghost mode.
perl -0pi -e 's|(\tif \(rows < 1\) \{\n\t\trows = 1;\n\t\})|$1\n\tif (getenv("TORCS_GHOST_CARS") != NULL) {\n\t\trows = 1; d2 = 0; d3 = 0;\n\t}|' src/libs/raceengineclient/raceinit.cpp

# 3) scr_server.cpp: the per-car wait for the client's action is capped at < 1 s (tv_usec only).
#    Split the -t value into seconds + microseconds so it can be much longer: true lock-step even
#    when the Python driver is briefly starved of CPU (otherwise TORCS moves on and desyncs).
perl -0pi -e 's|timeVal\.tv_sec = 0;\n(\s*)timeVal\.tv_usec = UDP_TIMEOUT;|timeVal.tv_sec = UDP_TIMEOUT / 1000000;\n$1timeVal.tv_usec = UDP_TIMEOUT % 1000000;|' src/drivers/scr_server/scr_server.cpp
grep -q 'UDP_TIMEOUT / 1000000' src/drivers/scr_server/scr_server.cpp

grep -q 'TORCS_GHOST_CARS' src/modules/simu/simuv2/collide.cpp
grep -q 'TORCS_GHOST_CARS' src/libs/raceengineclient/raceinit.cpp
grep -q 'include <stdlib.h>' src/modules/simu/simuv2/collide.cpp
grep -q 'ghostSkip' src/modules/simu/simuv2/collide.cpp
grep -q 'ghostAero' src/modules/simu/simuv2/aero.cpp
echo "ghost-car patch applied"
