"""Central configuration. Every tunable number in the project lives here.

The UI edits a copy of these dataclasses at runtime; experiments build their own
copies with `dataclasses.replace`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class PhysicsConfig:
    dt: float = 1 / 15                 # highway-env racetrack simulation_frequency = 15 Hz
    max_steering: float = 0.785398     # rad, highway-env ContinuousAction STEERING_RANGE (pi/4)
    max_acceleration: float = 5.0      # m/s^2, highway-env ContinuousAction ACCELERATION_RANGE
    max_braking: float = 8.0           # m/s^2
    max_speed: float = 30.0            # m/s (highway-env Vehicle.MAX_SPEED is 40)
    drag: float = 0.02                 # 1/s, linear rolling resistance so coasting slows down
    # Grip limit (m/s^2). highway-env's kinematic bicycle model has infinite grip, which
    # means braking is never needed. Capping lateral acceleration makes cars run wide
    # when they enter a corner too fast. Set to None for the exact highway-env model.
    max_lateral_accel: float | None = 9.0


@dataclass
class SensorConfig:
    ray_angles_deg: tuple = (-90, -50, -25, -10, 0, 10, 25, 50, 90)
    ray_length: float = 50.0
    lookahead: tuple = (8.0, 20.0, 40.0)   # m ahead on the centre line, for curvature preview


@dataclass
class NetworkConfig:
    hidden: tuple = (16, 16)
    # inputs are derived from SensorConfig; outputs: steering, throttle, brake


@dataclass
class FitnessConfig:
    progress: float = 1.0          # per metre of forward progress along the track
    lap_bonus: float = 500.0       # per completed lap
    time_bonus: float = 15.0       # per second left on the clock when the race is finished
    avg_speed: float = 3.0         # per m/s of average speed while alive
    crash_penalty: float = 60.0    # leaving the track
    stuck_penalty: float = 60.0    # not making progress / driving the wrong way
    steering_penalty: float = 30.0 # x mean |change in steering| (normalised, per step)
    brake_penalty: float = 10.0    # x mean brake input


@dataclass
class EvolutionConfig:
    algorithm: str = "ga"          # "ga" | "map_elites" | "neat" | "layers"
    population: int = 100
    elite: int = 5                 # copied unchanged into the next generation
    survivor_frac: float = 0.2     # top fraction allowed to reproduce
    tournament: int = 3
    mutation_rate: float = 0.10    # probability that each weight is perturbed
    mutation_strength: float = 0.25  # std-dev of the gaussian perturbation
    crossover_rate: float = 0.25   # probability a child has two parents (uniform crossover)
    seed: int | None = None


@dataclass
class RaceConfig:
    track: str = "racetrack"
    track_seed: int = 0            # only used by the "random" track
    laps: int = 1
    max_time: float = 60.0         # seconds of simulated time per generation
    stuck_time: float = 3.0        # must gain `stuck_distance` metres within this window
    stuck_distance: float = 4.0
    wrong_way_distance: float = 8.0
    offtrack_margin: float = 0.0   # metres of tolerance beyond the edge (car centre)
    start_jitter: float = 0.0      # random lateral start offset (m) for robustness training
    # Which track(s) each generation races on:
    #   "fixed"  - always `track`
    #   "random" - `tracks_per_gen` brand-new procedurally generated tracks every generation
    #   "poet"   - a curriculum of generated tracks that gets harder as the drivers improve
    track_mode: str = "random"
    tracks_per_gen: int = 1
    random_difficulty: float = 0.4   # 0 = gentle, 1 = tight & twisty (random mode)


@dataclass
class MapElitesConfig:
    # Behaviour space: average speed (m/s) x average distance from the centre line
    # (fraction of the half-width; 0 = hugs the centre, 1 = rides the edges)
    bins: tuple = (12, 8)
    speed_range: tuple = (0.0, 16.0)
    offset_range: tuple = (0.0, 0.8)
    random_init: int = 100         # size of the first, fully random batch


@dataclass
class NeatConfig:
    compat_threshold: float = 3.0  # genomes closer than this share a species
    c_excess: float = 1.0
    c_disjoint: float = 1.0
    c_weight: float = 0.4
    weight_mutate_rate: float = 0.8
    weight_perturb_strength: float = 0.5
    weight_replace_rate: float = 0.1
    add_connection_rate: float = 0.08
    add_node_rate: float = 0.03
    toggle_rate: float = 0.01
    crossover_rate: float = 0.75
    interspecies_rate: float = 0.01
    stagnation: int = 15           # generations without improvement before a species is culled
    species_elite: int = 1         # champions copied unchanged (species with >= 5 members)
    survival_threshold: float = 0.2
    max_nodes: int = 64
    initial_connection_prob: float = 0.3


@dataclass
class LayersConfig:
    # Layer evolution: a layered network whose depth and widths evolve
    initial_hidden: tuple = (8,)   # every generation-1 driver starts with this shape
    min_layers: int = 0            # hidden layers (0 lets evolution drop to a direct sensors -> controls brain)
    max_layers: int = 5            # hidden layers
    max_neurons: int = 32          # per hidden layer
    add_neuron_rate: float = 0.10  # per child
    remove_neuron_rate: float = 0.10
    add_layer_rate: float = 0.03
    remove_layer_rate: float = 0.03
    # Selection pressure towards small brains: fitness used for ranking minus this x parameters.
    # (The fitness shown everywhere else is unchanged.)
    complexity_penalty: float = 0.02


@dataclass
class PoetConfig:
    max_active: int = 4            # tracks trained on at once
    start_difficulty: float = 0.1
    check_every: int = 5           # generations between curriculum updates
    solved_completion: float = 0.25  # an active track counts as "solved" at this completion rate
    mc_low: float = 0.15           # minimal criterion: a new track must be neither impossible ...
    mc_high: float = 0.95          # ... nor trivial for the current best drivers (best progress)
    difficulty_step: tuple = (0.05, 0.15)
    candidates: int = 6
    eval_top: int = 10
    # True: each active track is a difficulty level and every generation races a fresh layout
    # at that difficulty (generalises far better). False: the exact same tracks every generation.
    fresh_tracks: bool = True


@dataclass
class Config:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    fitness: FitnessConfig = field(default_factory=FitnessConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    race: RaceConfig = field(default_factory=RaceConfig)
    map_elites: MapElitesConfig = field(default_factory=MapElitesConfig)
    neat: NeatConfig = field(default_factory=NeatConfig)
    layers: LayersConfig = field(default_factory=LayersConfig)
    poet: PoetConfig = field(default_factory=PoetConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        c = cls()
        for section, values in d.items():
            if not hasattr(c, section):
                continue
            target = getattr(c, section)
            for k, v in values.items():
                if hasattr(target, k):
                    setattr(target, k, tuple(v) if isinstance(v, list) else v)
        return c
