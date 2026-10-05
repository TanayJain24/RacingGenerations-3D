"""Central configuration. Every tunable number in the project lives here.

Ported from racecar-simulator; the simulator-specific parts (physics, sensors, tracks) are
replaced by TORCS settings. The UI edits a live copy; experiments use `dataclasses.replace`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class TorcsConfig:
    image: str = "evo-torcs:evo"     # docker image: TORCS 1.3.7 + SCR + ghost-car patch + Python race worker
    containers: int = 6              # TORCS processes running races in parallel
    cars_per_race: int = 10          # ghost cars driven together in one race (SCR allows up to 10)
    ghost_cars: bool = True          # no car-car collisions, everyone starts on the same spot
    first_container: int = 0        # container index range (lets several pools coexist)


@dataclass
class SensorConfig:
    # SCR track-edge rangefinders, degrees relative to the car's heading (max 200 m each)
    ray_angles_deg: tuple = (-90, -75, -60, -45, -30, -20, -15, -10, -5, 0, 5, 10, 15, 20, 30, 45, 60, 75, 90)
    ray_range: float = 200.0


@dataclass
class NetworkConfig:
    hidden: tuple = (16, 16)
    # inputs are derived from SensorConfig; outputs: steering, throttle, brake
    # gear_control: the brain also sees engine rpm + current gear and has a 4th output, gear shift
    # (up / hold / down). Off = the hand-written automatic gearbox picks the gear.
    gear_control: bool = True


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
    # Sector timing: checkpoints every RaceConfig.checkpoint_spacing metres; for each checkpoint a car
    # reaches, the seconds it is ahead of a steady pace that would use the whole time limit, averaged
    # over the race's checkpoints. Gives credit for fast driving even on a lap that ends in a crash.
    sector_bonus: float = 0.0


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
    # Adaptive mutation size: after `adapt_patience` generations without a new best fitness the
    # mutation strength shrinks (x adapt_shrink, not below min_mutation_strength) so evolution can
    # fine-tune; every new best grows it back (x adapt_grow) towards the configured value.
    adaptive_mutation: bool = True
    min_mutation_strength: float = 0.02
    adapt_patience: int = 5
    adapt_shrink: float = 0.7
    adapt_grow: float = 1.5


@dataclass
class RaceConfig:
    track: str = "g-track-1"
    # "fixed": always `track`; "rotate": a different training track every generation
    track_mode: str = "fixed"
    training_tracks: tuple = ("g-track-1", "g-track-2", "e-track-1", "e-track-3", "aalborg", "alpine-1",
                              "ruudskogen", "street-1", "wheel-1", "forza")
    heldout_tracks: tuple = ("g-track-3", "e-track-2", "e-track-4", "brondehach", "corkscrew", "spring")
    laps: int = 1
    max_time: float = 150.0        # seconds of race time per car
    stuck_time: float = 5.0        # must gain `stuck_distance` metres within this window
    stuck_distance: float = 25.0   # i.e. slower than 5 m/s on average = stuck (crawling cars hold up the race)
    wrong_way_angle: float = 1.7   # |angle to the track axis| (rad) that counts as turned around
    offtrack_margin: float = 0.0   # |trackPos| beyond 1 + margin = left the track
    checkpoint_spacing: float = 100.0  # metres between sector-timing checkpoints


@dataclass
class MapElitesConfig:
    # Behaviour space: average speed (m/s) x average distance from the centre line
    # (fraction of the half-width; 0 = hugs the centre, 1 = rides the edges)
    bins: tuple = (12, 8)
    speed_range: tuple = (0.0, 50.0)
    offset_range: tuple = (0.0, 1.0)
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
class Config:
    torcs: TorcsConfig = field(default_factory=TorcsConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    fitness: FitnessConfig = field(default_factory=FitnessConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    race: RaceConfig = field(default_factory=RaceConfig)
    map_elites: MapElitesConfig = field(default_factory=MapElitesConfig)
    neat: NeatConfig = field(default_factory=NeatConfig)
    layers: LayersConfig = field(default_factory=LayersConfig)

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
        if "gear_control" not in d.get("network", {"gear_control": True}):
            c.network.gear_control = False       # runs saved before the option drove an automatic gearbox
        return c
