"""Write TORCS race configuration files (quick race with N SCR drivers)."""
from __future__ import annotations

# TORCS 1.3.7 built-in tracks, by category
TRACKS = {
    "road": ["aalborg", "alpine-1", "alpine-2", "brondehach", "corkscrew", "e-track-1", "e-track-2",
             "e-track-3", "e-track-4", "e-track-6", "eroad", "forza", "g-track-1", "g-track-2", "g-track-3",
             "ole-road-1", "ruudskogen", "spring", "street-1", "wheel-1", "wheel-2"],
    "oval": ["a-speedway", "b-speedway", "c-speedway", "d-speedway", "e-speedway", "e-track-5",
             "f-speedway", "g-speedway", "michigan"],
    "dirt": ["dirt-1", "dirt-2", "dirt-3", "dirt-4", "dirt-5", "dirt-6", "mixed-1", "mixed-2"],
}
CATEGORY = {t: c for c, ts in TRACKS.items() for t in ts}


def race_xml(track: str = "g-track-1", laps: int = 1, drivers: int = 1) -> str:
    category = CATEGORY.get(track, "road")
    driver_sections = "\n".join(
        f'      <section name="{i + 1}"><attnum name="idx" val="{i}"/><attstr name="module" val="scr_server"/></section>'
        for i in range(drivers))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE params SYSTEM "params.dtd">
<params name="Quick Race">
  <section name="Header">
    <attstr name="name" val="Quick Race"/>
    <attstr name="description" val="Evo Racing Sim"/>
    <attnum name="priority" val="10"/>
  </section>
  <section name="Tracks">
    <attnum name="maximum number" val="1"/>
    <section name="1">
      <attstr name="name" val="{track}"/>
      <attstr name="category" val="{category}"/>
    </section>
  </section>
  <section name="Races">
    <section name="1"><attstr name="name" val="Quick Race"/></section>
  </section>
  <section name="Quick Race">
    <attnum name="distance" unit="km" val="0"/>
    <attstr name="type" val="race"/>
    <attstr name="starting order" val="drivers list"/>
    <attstr name="restart" val="yes"/>
    <attnum name="laps" val="{laps}"/>
    <section name="Starting Grid">
      <attnum name="rows" val="2"/>
      <attnum name="distance to start" val="25"/>
      <attnum name="distance between columns" val="20"/>
      <attnum name="offset within a column" val="10"/>
      <attnum name="initial speed" val="0"/>
      <attnum name="initial height" val="0.2"/>
    </section>
  </section>
  <section name="Drivers">
    <attnum name="maximum number" val="40"/>
    <attnum name="focused idx" val="0"/>
    <attstr name="focused module" val="scr_server"/>
{driver_sections}
  </section>
</params>
"""
