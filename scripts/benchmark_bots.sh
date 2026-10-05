#!/bin/bash
# Benchmark TORCS's built-in expert robots on the training track, to see how far the evolved
# drivers are from hand-written controllers. Each bot races alone, in
# the same car (car1-trb1) the AI drives. base.xml races 2 laps: lap 1 is the standing-start lap
# (what the AI's lap time is), lap 2 the flying lap.
#
#   scripts/benchmark_bots.sh                 # olethros, bt, berniw, berniw2
#   scripts/benchmark_bots.sh bt berniw       # just these
#
# Edit scripts/bench/base.xml to change the track or number of laps.
set -euo pipefail
cd "$(dirname "$0")/.."
BOTS=("$@"); [ ${#BOTS[@]} -eq 0 ] && BOTS=(olethros bt berniw berniw2)
NAME=evo-bench
docker rm -f $NAME >/dev/null 2>&1 || true
docker run -d --name $NAME --entrypoint sleep -v "$PWD/scripts/bench:/bench:ro" evo-torcs:dev infinity >/dev/null
trap 'docker rm -f $NAME >/dev/null' EXIT
for M in "${BOTS[@]}"; do
  docker exec $NAME bash -c '
    M='"$M"'
    sed "s|val=\"scr_server\"|val=\"$M\"|g; s|<attnum name=\"idx\" val=\"0\"/>|<attnum name=\"idx\" val=\"2\"/>|" /bench/base.xml > /tmp/race.xml
    rm -rf /root/.torcs/results
    timeout 300 torcs -r /tmp/race.xml -nofuel -nodamage -nolaptime >/tmp/t.log 2>&1 || true
    f=$(ls -t /root/.torcs/results/*/*.xml 2>/dev/null | head -1)
    best=$(grep -o "name=\"best lap time\" val=\"[^\"]*\"" "$f" | head -1 | grep -o "[0-9.]*\"$" | tr -d \")
    total=$(grep -o "name=\"time\" val=\"[^\"]*\"" "$f" | head -1 | grep -o "[0-9.]*\"$" | tr -d \")
    printf "%-10s standing-start lap %7.3f s   flying lap %7.3f s\n" "$M" "$(awk "BEGIN{print $total - $best}")" "$best"'
done
