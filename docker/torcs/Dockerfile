# TORCS 1.3.7 + SCR patch (Simulated Car Racing), built natively for arm64 (Apple Silicon) or amd64.
# Python drivers connect over UDP (port 3001 + driver index). Training runs headless ("text mode");
# the 3D view can be streamed to a browser via noVNC (entrypoint.sh gui + gui_race.sh).
FROM ubuntu:20.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git ca-certificates autoconf automake libtool \
        libglib2.0-dev libgl1-mesa-dev libglu1-mesa-dev freeglut3-dev libplib-dev \
        libopenal-dev libalut-dev libxi-dev libxmu-dev libxrender-dev libxrandr-dev \
        libpng-dev libvorbis-dev zlib1g-dev \
        xvfb x11vnc novnc websockify xdotool mesa-utils \
    && rm -rf /var/lib/apt/lists/*

# TORCS 1.3.7 with the SCR patch already applied (pinned commit)
ARG TORCS_REPO=https://github.com/fmirus/torcs-1.3.7
ARG TORCS_COMMIT=8134c27be99bc2039f51fd821129e1ddf7514f64
# shallow clone (the repo is ~1.3 GB of track/car data); fail loudly if main moved off the pinned commit
RUN git clone --depth 1 --branch main ${TORCS_REPO} /torcs-src && cd /torcs-src \
    && test "$(git rev-parse HEAD)" = "${TORCS_COMMIT}" && rm -rf .git
WORKDIR /torcs-src
# The 2000s-era autoconf scripts don't know aarch64: use the system's config.guess/config.sub.
RUN for f in config.guess config.sub; do \
        find . -name "$f" -exec cp /usr/share/misc/$f {} \; ; \
        [ -f "$f" ] || cp /usr/share/misc/$f . ; \
    done
# extra build deps discovered while porting (kept as a separate layer so the big clone stays cached)
RUN apt-get update && apt-get install -y --no-install-recommends libxxf86vm-dev && rm -rf /var/lib/apt/lists/*
ENV CFLAGS="-fPIC -fcommon" CPPFLAGS="-fPIC -fcommon" CXXFLAGS="-fPIC -fcommon"
# Patches for evolution (see patches/ghost_cars.sh): ghost cars (no car-car collisions or
# slipstream, shared start spot) when TORCS_GHOST_CARS=1, and SCR waits longer than 1 s.
COPY patches/ghost_cars.sh /tmp/ghost_cars.sh
RUN bash /tmp/ghost_cars.sh
# TORCS's makefiles export headers as they go, so a parallel make races ahead of them: build serially
RUN ./configure --prefix=/opt/torcs && make && make install && make datainstall

ENV PATH=/opt/torcs/bin:$PATH
# GUI mode extras: screenshots of the virtual display (import / xwd)
RUN apt-get update && apt-get install -y --no-install-recommends imagemagick x11-apps \
    && rm -rf /var/lib/apt/lists/*
COPY entrypoint.sh gui_race.sh /
RUN chmod +x /entrypoint.sh /gui_race.sh
ENTRYPOINT ["/entrypoint.sh"]
