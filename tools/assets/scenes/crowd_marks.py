"""Where a place's crowd stands for one still (stdlib; used by the editor job and by the tests).

A place's crowd is a few standing figures the set builder puts on its free floor (place_build.with_crowd), once, before
any shot of the place is staged: where they stand has nothing to do with where a camera will look. On a ship's deck
with twelve of them, 35 of 55 stills had none in the frame, and the key's drawing, told "the place is crowded", drew
what the still showed: 28 of 48 crowd shots had nobody but the story's own people (12-20). So for each still of a
shot the plan gives a crowd, the figures are stood where its camera looks: behind the people of the shot and to both
sides of them, never between them and the camera, and put back after it.

Frame: the set frame (metres, X east, Y north, Z up, the room centred on the origin)."""

import math

WANTED = {"wide": 10, "full": 8, "medium": 5}     # figures in the frame, by the shot's framing (a close has none)
HEAD_M = 1.6            # a standing figure's head, the point that must be in the frame
STEP_M = 0.5            # the floor is tried on a grid this fine
WALL_M = 0.5            # ... no nearer a wall (or the edge of an open floor) than this
APART_M = 0.75          # two figures of the crowd stand no nearer than this
FROM_NAMED_M = 1.0      # ... and none this near one of the shot's own people
BESIDE_M = 0.3          # no nearer the camera than the shot's own nearest person, and this much farther
BEHIND_M = 1.5          # ... best this far behind them, where there is floor there
DEEP_M = 7.0            # ... and no farther behind them than this (a speck is nobody)
HALF_W_M = 0.28         # half a person's width: who stands straight behind one of the shot's people is not seen
FRAME_U = (0.04, 0.96)  # the head's place in the frame, from its left
FRAME_V = (0.03, 0.90)  # ... and from its top


def _seen(project, cam, res, x, y):
    """A standing figure's head in a camera's frame: (u, v, depth), or None when it is out of it."""
    p = project(cam, [x, y, HEAD_M], res)
    if p is None or not (FRAME_U[0] <= p[0] <= FRAME_U[1] and FRAME_V[0] <= p[1] <= FRAME_V[1]):
        return None
    return p


def marks(project, cam, kind, named, crowd, room, res=(1152, 640), free=None, shown=None):
    """One still's crowd. `project` is framing.project; `cam` the still's camera; `named` everyone staged in the
    scene ([x, y, eye_z] each) and `shown` those of them the shot is of (all of them when None); `crowd` the set's
    figures ({"name", "position": [x, y], "facing", "asset"?}); `room` the floor's [width, depth]; `free(x, y)` says
    whether a figure can stand there (the engine's own answer: floor under it and nothing on it), every spot when
    None.
    -> {"move": {name: {"position": [x, y], "facing": [dx, dy]}}, "hide": [names], "stay": [names]}: the figures
    stood somewhere else for this still, those in the camera's way with nowhere to go, those well where they are."""
    out = {"move": {}, "hide": [], "stay": []}
    want = WANTED.get(kind, 0)
    if not want or not crowd or not room:
        return out

    def at(n):
        return project(cam, list(n[:2]) + [n[2] if len(n) > 2 else HEAD_M], res)
    c, t = cam["position"], cam["target"]
    seen = [(n, p) for n, p in ((n, at(n)) for n in named) if p is not None and -0.1 <= p[0] <= 1.1]
    of = [(n, p) for n, p in ((n, at(n)) for n in (named if shown is None else shown)) if p is not None]
    # (the people the shot is of stand where they were sent, often at a wall with no floor behind them: the crowd
    # is behind them where there is floor and beside them where there is none, never nearer the camera)
    near = min([p[2] for _, p in of] or [math.dist(c, t)])
    lo = near + BESIDE_M

    def wide(z):
        """Half a person's width in the frame, at a depth."""
        return HALF_W_M * cam["focal_mm"] / (max(z, 0.1) * 36.0)

    def well(x, y):
        """Whether a figure standing here is of this still's crowd: in the frame, no nearer than the shot's people,
        clear of everyone staged and neither hiding one of them nor hidden by one. -> its place in the frame."""
        p = _seen(project, cam, res, x, y)
        if p is None or not (lo <= p[2] <= near + BEHIND_M + DEEP_M):
            return None
        if any(math.dist((x, y), n[:2]) < FROM_NAMED_M for n in named):
            return None
        for _, q in seen:
            if abs(p[0] - q[0]) < 0.9 * (wide(p[2]) + wide(q[2])):
                return None
        return p

    def in_the_way(x, y):
        """A figure in the frame nearer the camera than the shot's people, or standing over one of them in it."""
        for z in (HEAD_M, 0.9, 0.1):
            p = project(cam, [x, y, z], res)
            if p is not None and 0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0 and \
                    (p[2] < lo or any(abs(p[0] - q[0]) < 0.9 * (wide(p[2]) + wide(q[2])) for _, q in of)):
                return True
        return False

    stay, front, rest = [], [], []
    for b in sorted(crowd, key=lambda b: b["name"]):
        x, y = b["position"][:2]
        (stay if well(x, y) else front if in_the_way(x, y) else rest).append(b)
    stay, spare = stay[:want], stay[want:]      # (more than the frame wants are left where they stand)
    out["stay"] = [b["name"] for b in stay + spare]
    movers = front + _mixed(rest)
    most = min(len(movers), max(0, want - len(stay)))
    # (where nobody of the crowd is stood: on one who stays, or on one left out of the frame where it is)
    taken = [tuple(b["position"][:2]) for b in stay + spare + [m for m in movers[most:] if m not in front]]
    # the spots: the floor's grid, where a figure is of the crowd and can stand
    W, D = float(room[0]), float(room[1])
    nx, ny = int((W - 2 * WALL_M) // STEP_M), int((D - 2 * WALL_M) // STEP_M)
    spots = []
    for i in range(nx + 1):
        for j in range(ny + 1):
            x, y = round(-W / 2 + WALL_M + i * STEP_M, 3), round(-D / 2 + WALL_M + j * STEP_M, 3)
            p = well(x, y)
            if p is not None and all(math.dist((x, y), q) >= APART_M for q in taken):
                spots.append((x, y, p[2]))
    # picked one at a time: the spot farthest from those picked and from the shot's people, the nearer the camera
    # the better (a crowd stands round the people it watches, spread over the frame, not in a knot at the far wall)
    picked = []
    while spots and len(picked) < most:
        near_ = taken + [tuple(n[:2]) for n in named]
        best = max(spots, key=lambda s: (round(min([2.0] + [math.dist(s[:2], q) for q in near_])
                                               - 0.35 * abs(s[2] - near - BEHIND_M), 6), -s[0], -s[1]))
        if free is not None and not free(best[0], best[1]):
            spots.remove(best)
            continue
        picked.append(best)
        taken.append(best[:2])
        spots = [s for s in spots if math.dist(s[:2], best[:2]) >= APART_M]
    aim = [sum(n[0] for n, _ in of) / len(of), sum(n[1] for n, _ in of) / len(of)] if of else list(t[:2])
    for b, s in zip(movers, picked):
        d = [aim[0] - s[0], aim[1] - s[1]]
        if math.hypot(*d) < 0.05:
            d = [c[0] - s[0], c[1] - s[1]]
        k = math.hypot(*d) or 1.0
        out["move"][b["name"]] = {"position": [s[0], s[1]], "facing": [round(d[0] / k, 4), round(d[1] / k, 4)]}
    out["hide"] = [b["name"] for b in front if b["name"] not in out["move"]]
    return out


def _mixed(figures: list) -> list:
    """The figures in an order where those made from one model do not follow one another (the same sailor four
    times in a row reads as one man copied)."""
    by = {}
    for b in figures:
        by.setdefault(b.get("asset") or b["name"], []).append(b)
    rows, out = sorted(by.values(), key=lambda r: (-len(r), r[0]["name"])), []
    while any(rows):
        for r in rows:
            if r:
                out.append(r.pop(0))
    return out
