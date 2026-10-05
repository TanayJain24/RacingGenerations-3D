# Evo Racing Sim

Evolutionary AI drivers in **TORCS** (The Open Racing Car Simulator), a full 3D racing simulator.

Successor to [racecar-simulator](https://github.com/TanayJain24/racecar-simulator), the
highway-env prototype where populations of neural-network drivers evolve (GA, MAP-Elites,
NEAT, layer evolution) and a curriculum of random tracks makes them generalise.

## Status: proof of concept ✅

| Check | Result (Apple M1, 8 cores) |
|---|---|
| TORCS 1.3.7 + SCR patch builds natively for arm64 in Docker | ✅ (`docker/torcs/`) |
| Python driver completes a lap headless | ✅ g-track-1 (2.1 km) in 68.9 s race time |
| Headless speed | ~5,600 steps/s from the Mac, ~7,200 inside the container (≈110× real time) |
| Restart between races | 0.12 s |
| Throughput, 6 containers in parallel | **0.28 s per full lap** → ~30 s per generation of 100 full laps |
| Deterministic | identical lap time (68.934 s) on every run |
| 3D view in the browser | ✅ noVNC at <http://localhost:6080/vnc.html> |

## How it works

```
 Mac (Python)                                Docker containers (arm64 Linux)
 ┌─────────────────────────┐   UDP 3001+10k  ┌───────────────────────────────┐
 │ evolution / drivers     │ ──────────────▶ │ TORCS + SCR server, headless  │ × N
 │ evoracing.torcs.client  │ ◀────────────── │ races back to back            │
 └─────────────────────────┘   sensors       └───────────────────────────────┘
```

- **SCR protocol** (`evoracing/torcs/client.py`): every 20 ms of race time TORCS sends the car's
  sensors — 19 track-edge rangefinders (−90…90°), speed, angle to the track axis, position
  across the track, rpm, gear, lap times, 36 opponent sensors — and waits for the action
  (steer, accel, brake, gear, clutch). TORCS is started with a long UDP timeout, so the race
  runs in lock-step with Python and is reproducible.
- **Race files** (`evoracing/torcs/race_config.py`): quick race with N `scr_server` drivers on any of
  the 38 built-in tracks (road / oval / dirt). The host rewrites `shared/torcs-k/race.xml` to
  change track.
- **Pool** (`evoracing/torcs/pool.py`): starts N headless containers; container k exposes host
  UDP ports 3001+10k … 3010+10k.

## Run it

```bash
# 1. build the TORCS image (once, ~15 min)
docker build -t evo-torcs:dev docker/torcs

# 2. Python env
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 3. one headless TORCS + the hand-written demo driver
.venv/bin/python -c "from evoracing.torcs import pool; pool.start(1, track='g-track-1')"
.venv/bin/python -m scripts.drive_demo --port 3001

# 4. throughput benchmark
.venv/bin/python -m scripts.benchmark --containers 6 --laps-each 8

# 5. watch in 3D (real time, 1280x720 chase cam) — starts the GUI container, picks the track,
#    clicks through TORCS's menus and prints the URL:
#    http://localhost:6080/vnc.html?autoconnect=true&resize=scale&reconnect=true&view_only=true
.venv/bin/python -m scripts.watch_3d --track forza          # several: --track g-track-1 forza a-speedway
.venv/bin/python -m scripts.watch_3d --stop                 # remove the GUI container
```

From Python, any driver: `from simulation.viewer import watch; watch(lambda s, c: my_action(s), track="forza")`
(`drive_step(sensors, client) -> Action`; returns lap times, distance, ...). `Viewer3D` gives the
lower-level steps: `start()`, `race(track, laps) -> udp_port`, `screenshot(path)`, `stop()`.
Each race restarts TORCS (its in-place restart segfaults); `docker/torcs/gui_race.sh` does that and
clicks Race → Quick Race → New Race until the SCR server listens (~5-7 s). The browser tab stays
connected across races.

## Benchmark: evolved AI vs TORCS's expert bots

g-track-1, car1-trb1, one car alone (`scripts/benchmark_bots.sh`). The AI's lap is from a standing
start, so compare it with the standing-start column.

| driver | standing-start lap | flying lap |
|---|---|---|
| olethros (bot) | 44.58 s | 41.41 s |
| bt (bot) | 46.72 s | 42.69 s |
| berniw (bot) | 46.82 s | 43.12 s |
| **evolved AI (gen 157)** | **46.91 s** | — |
| berniw2 (bot) | 50.41 s | 46.40 s |

To get past the plateau, training uses: a gearbox that shifts near the 9,000 rpm limiter, adaptive
mutation (smaller steps when stuck), a population of 100, and a sector-time reward (credit for
reaching every 100 m checkpoint early, so a faster corner pays even if the lap isn't a record yet).

## Porting notes (what it took to build TORCS on Apple Silicon)

- Source: [fmirus/torcs-1.3.7](https://github.com/fmirus/torcs-1.3.7) (TORCS 1.3.7 with the SCR
  patch), pinned commit, shallow clone (~1.3 GB of track/car data).
- The 2000s-era `config.guess` doesn't know aarch64 → replaced with the system's.
- Needs `libxxf86vm-dev`, and `-fcommon` for modern GCC.
- The makefiles export headers as they go, so `make -j` fails → serial `make`.
- Restarting a race in place (`meta=1`) segfaults this build; instead each race ends and the
  container relaunches TORCS (~50 ms), which is just as fast.

## Next

1. Port the evolution core (GA / MAP-Elites / NEAT / layer evolution) from racecar-simulator,
   with fitness from SCR telemetry (distance raced, lap time, damage / off-track).
2. Parallel evaluation of a generation across the container pool.
3. Training curriculum across TORCS tracks; held-out tracks for generalisation tests.
4. Dashboard: live telemetry, generation browser, and the 3D view of any replay.
