# RacingGenerations-3D

Neural-network drivers that evolve inside **TORCS**, a real 3D racing simulator. After 912 generations
the best one laps g-track-1 in **44.77 s** from a standing start, which beats three of TORCS's four
hand-coded expert bots and is 0.19 s off the fastest one.

![The generation-912 driver in TORCS, with its sensor rays and network](docs/replay.gif)

<sub>Generation 912, replayed from a real TORCS race. The lines are its 19 rangefinders, and the panel on the right is its network firing in real time.
You can orbit it and follow any generation on <a href="https://etanayjain.com/projects/racing-generations">my site</a>.</sub>

This is the sequel to **[RacingGenerations](https://github.com/TanayJain24/RacingGenerations)**, a 2D
simulator I built first to figure out the evolution side (GA, MAP-Elites, NEAT, networks that grow and
shrink their own layers). Once that worked I wanted to see if the same thing holds up with real car physics:
weight transfer, grip, gears, elevation and banking.

## Results

g-track-1 (2 km road course), one car alone on track, standing-start lap:

| Driver | Lap |
|---|---|
| olethros (TORCS bot) | 44.58 s |
| **evolved AI, gen 912** | **44.77 s** |
| bt (TORCS bot) | 46.72 s |
| berniw (TORCS bot) | 46.82 s |
| evolved AI, gen 157 | 46.91 s |
| berniw2 (TORCS bot) | 50.41 s |

The bots are hand-written by people who know racing. Nobody told the AI anything except "go far, go fast,
don't crash".

It sat stuck at ~46.9 s for a long time. Four things got it moving again:
1. **Let the network shift gears itself** (it sees rpm + current gear and gets a 4th output), instead of using my hand-written gearbox
2. **Sector rewards.** Credit for reaching every 100 m checkpoint early, so a faster corner pays off even if the whole lap isn't a record yet
3. **Adaptive mutation.** Smaller mutations once progress stalls, so it can fine-tune instead of thrashing
4. A bigger population (100)

![TORCS on Forza](data/screenshots/01-forza.png)

## How it works

```
 Mac (Python: evolution + dashboard)          Docker containers (arm64 Linux), × 6
 ┌──────────────────────────────┐    TCP     ┌───────────────────────────────────┐
 │ GA / MAP-Elites / NEAT       │ ─────────▶ │ race worker  ──UDP──▶  TORCS + SCR │
 │ dashboard on localhost:8000  │ ◀───────── │ (Python)     ◀──────  (headless)   │
 └──────────────────────────────┘  results   └───────────────────────────────────┘
```

- **TORCS runs headless in Docker**, 6 containers in parallel. A race worker runs inside each container
  and talks to TORCS over localhost UDP, so the Mac only sends one message per race. That works out to
  ~110× real time and **about 30 s for a full generation of 100 laps**.
- **Ghost cars.** I patched TORCS (`docker/torcs/patches/ghost_cars.sh`) so cars pass through each
  other and all start from the same spot. That means 100 drivers can race the same lap at once in a single
  TORCS process and every one gets identical conditions.
- **It's deterministic.** TORCS runs in lock-step with Python, so the same driver always produces the
  same lap time, down to the millisecond. That's what made the browser replay above possible. I re-raced
  saved drivers and logged everything every 20 ms.
- **What a driver sees:** 19 rangefinders to the track edge, speed, angle to the track, position
  across the track, rpm and gear. Network is `25 → 16 → 16 → 4` (steer, throttle, brake, gear shift).
- **The evolution core** is ported from RacingGenerations, so GA, MAP-Elites, NEAT and layer evolution all work here too.

### The dashboard

`python main.py` opens a dashboard with a live 2D/3D map of the track (rebuilt from TORCS's track files
with elevation and banking), replays of any generation, and a car inspector. Click **Watch in 3D** and
it starts a TORCS GUI container and streams the real 3D view to your browser through noVNC.

There's also a **"Race the AI"** mode where you drive a car yourself with the keyboard, in the TORCS 3D view, against a ghost of the best evolved driver.

## Getting TORCS to run on an M1

- Source is [fmirus/torcs-1.3.7](https://github.com/fmirus/torcs-1.3.7) (TORCS + the SCR patch), pinned to a commit.
- Its 2000s-era `config.guess` doesn't know what aarch64 is, so I swapped in the system one.
- Needs `libxxf86vm-dev`, plus `-fcommon` for modern GCC.
- The makefiles export headers as they go, so `make -j` breaks. It has to build serially (~15 min).
- Restarting a race in place segfaults this build, and the SCR restart sometimes hung for 30 s.
  Relaunching TORCS after every race turned out to take ~50 ms, so that's what it does now.

## Running it

You need Docker and Python 3.12.

```bash
# build the images (once; the first one takes ~15 min)
docker build -t evo-torcs:dev docker/torcs
docker build -t evo-torcs:evo -f docker/torcs/Dockerfile.evo docker/torcs

python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python main.py                                   # train on g-track-1, dashboard on localhost:8000
.venv/bin/python main.py --track forza --population 60
.venv/bin/python main.py --track-mode rotate --algorithm neat
```

Other scripts:

```bash
.venv/bin/python -m scripts.watch_3d --track forza          # watch a race in 3D in the browser
.venv/bin/python -m scripts.benchmark --containers 6 --laps-each 8
bash scripts/benchmark_bots.sh                               # lap times for TORCS's own bots
.venv/bin/python -m pytest tests -q
```

Ctrl+C on the dashboard also removes its TORCS containers.

## Layout

```
main.py            starts the dashboard
config.py          every tunable number
docker/torcs/      TORCS build for arm64, ghost-car patch, GUI race script
simulation/        SCR client, container pool, race worker, track geometry, 3D viewer
evolution/         GA, MAP-Elites, NEAT, layer evolution, trainer
ai/                networks and the driver
visualization/     dashboard server + frontend, "Race the AI"
scripts/           benchmarks, demos
data/              TORCS track files, screenshots
```

## What's next

- Train across a rotation of tracks and test on held-out ones, like the 2D version. So far the headline runs are all on g-track-1
- Turn collisions back on and see if they learn to overtake

## License

MIT. TORCS itself is GPL and is downloaded and built inside the Docker image, not included here.
