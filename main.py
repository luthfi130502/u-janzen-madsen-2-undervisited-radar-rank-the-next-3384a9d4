"""Undervisited Radar: rank the games most likely to pass 100k visits.

Reads one snapshot (JSON: snapshot_date + games with 14 daily visit counts)
and writes a ranked list of at most 10 eligible game ids (visits < 25000)
most likely to reach 100,000 total visits within the next 30 days.

Method (fitted by hand on the 12 public practice snapshots):
  * per-game logistic score from recent level, early/late growth slopes,
    favorites share, session length, age, spike shape and how far the game
    still has to go to 100k;
  * hard filters drop fading giants (old, huge recent spike, peak long ago);
  * a platform-drift gate outputs an empty list on a week where nothing
    looks ready to break out (platform totals flat/down and established
    games shrinking);
  * the list length adapts to the week's strength: viral weeks get 10
    picks, normal weeks 6, quiet weeks 5, because the score's denominator
    grows with the number of picks while the number of true breakouts
    does not.

Offline, deterministic, standard library only. Input is read from
$MAKEFUN_INPUT_DIR/<id>.in (in the sandbox: /input/<id>.in, or argv[1])
and the answer written to $MAKEFUN_OUTPUT_DIR/<id>.out (or argv[2]);
with no arguments it scans the input dir for the single .in file.
"""

import json
import math
import os
import sys


def log_slope(daily):
    """Slope of log(daily + 1) against day index (least squares)."""
    n = len(daily)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = (n - 1) / 2.0
    ys = [math.log(v + 1.0) for v in daily]
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 1.0
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def week_features(games):
    """Platform drift: last-day vs first-day totals, and the median
    7-day growth of established games (visits >= 25000)."""
    ndays = max((len(g["daily_visits"]) for g in games), default=0)
    totals = []
    for t in range(ndays):
        totals.append(sum(g["daily_visits"][t] for g in games
                          if t < len(g["daily_visits"])))
    plat_g = totals[-1] / totals[0] if totals and totals[0] else 1.0
    ratios = []
    for g in games:
        if g["visits"] < 25000:
            continue
        d = g["daily_visits"]
        first7 = mean(d[:7])
        last7 = mean(d[-7:])
        if first7 > 0:
            ratios.append(last7 / first7)
    est_g = median(ratios) if ratios else 1.0
    return plat_g, est_g


def game_features(g, plat_g, est_g):
    """All per-game quantities the score uses. Returns None for games
    with no recent visits at all (nothing to grow from)."""
    d = g["daily_visits"]
    n = len(d)
    if n == 0:
        return None
    last3 = mean(d[-3:])
    if last3 <= 0:
        return None
    last7 = mean(d[-7:])
    first7 = mean(d[:7])
    visits = g["visits"]
    need = (100000 - visits) / 30.0
    s1 = log_slope(d[:7])
    s2 = log_slope(d[7:]) if n > 7 else 0.0
    fav = g["favorites"] / visits if visits > 0 else 0.0
    m = mean(d)
    spike = (max(d) / m) if m > 0 else 0.0
    maxidx = 0
    for i, v in enumerate(d):
        if v > d[maxidx]:
            maxidx = i
    if m > 0:
        var = sum((v - m) ** 2 for v in d) / n
        cv = math.sqrt(var) / m
    else:
        cv = 0.0
    nz = sum(1 for v in d if v > 0)
    return {
        "last3": last3,
        "slope1": s1,
        "slope2": s2,
        "grow7": (last7 / first7) if first7 > 0 else 1.0,
        "accel": (last3 / last7) if last7 > 0 else 1.0,
        "fav": fav,
        "sess": g["avg_session_min"],
        "days": g["days_since_release"],
        "visits": visits,
        "req": need / last3,
        "spike": spike,
        "maxidx": maxidx,
        "cv": cv,
        "nz": nz,
        "plat_g": plat_g,
        "est_g": est_g,
    }


# Logistic weights, fitted on the 12 public practice snapshots
# (standardisation folded in: score = BIAS + sum of WEIGHT * feature).
BIAS = -11.984559
WEIGHTS = {
    "log_last3": 0.302200,
    "s1_clip": 7.305424,
    "s1_excess": -2.468944,
    "s1_neg": 1.449166,
    "s2_clip": 2.025002,
    "s2_excess": -0.828303,
    "s2_neg": 1.983871,
    "log_grow7": -0.228962,
    "log_accel": 1.006656,
    "fav": 12.014526,
    "sess10": 0.314943,
    "log_days": -0.193584,
    "days_gt90": -0.710518,
    "log_visits": 0.226000,
    "log_req": -0.257590,
    "spike": -0.150419,
    "new7": 0.225370,
    "plat_g": 0.350070,
    "est_g": 3.803488,
    "maxidx13": 1.171029,
    "cv": -0.104571,
    "nz14": -0.392966,
}


def clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def breakout_prob(f):
    """Logistic breakout probability for one game's feature dict."""
    s1 = f["slope1"]
    s2 = f["slope2"]
    z = BIAS
    z += WEIGHTS["log_last3"] * math.log(f["last3"] + 1.0)
    z += WEIGHTS["s1_clip"] * clip(s1, 0.0, 0.3)
    z += WEIGHTS["s1_excess"] * max(0.0, s1 - 0.3)
    z += WEIGHTS["s1_neg"] * min(s1, 0.0)
    z += WEIGHTS["s2_clip"] * clip(s2, 0.0, 0.3)
    z += WEIGHTS["s2_excess"] * max(0.0, s2 - 0.3)
    z += WEIGHTS["s2_neg"] * min(s2, 0.0)
    z += WEIGHTS["log_grow7"] * math.log(max(f["grow7"], 0.01))
    z += WEIGHTS["log_accel"] * math.log(max(f["accel"], 0.01))
    z += WEIGHTS["fav"] * f["fav"]
    z += WEIGHTS["sess10"] * (f["sess"] / 10.0)
    z += WEIGHTS["log_days"] * math.log(f["days"])
    z += WEIGHTS["days_gt90"] * (1.0 if f["days"] > 90 else 0.0)
    z += WEIGHTS["log_visits"] * math.log(f["visits"])
    z += WEIGHTS["log_req"] * math.log(f["req"])
    z += WEIGHTS["spike"] * min(f["spike"], 8.0)
    z += WEIGHTS["new7"] * (1.0 if f["days"] <= 7 else 0.0)
    z += WEIGHTS["plat_g"] * f["plat_g"]
    z += WEIGHTS["est_g"] * f["est_g"]
    z += WEIGHTS["maxidx13"] * (f["maxidx"] / 13.0)
    z += WEIGHTS["cv"] * min(f["cv"], 3.0)
    z += WEIGHTS["nz14"] * (f["nz"] / 14.0)
    if z > 35.0:
        return 1.0
    if z < -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def is_fading(f):
    """Hard filters: games the practice data says never break out."""
    if f["days"] > 90:
        return True
    if f["last3"] > 2000:
        return True
    # Peak was in the first days and the game is not brand new: fading.
    if f["maxidx"] <= 3 and f["days"] > 14:
        return True
    return False


def rank(snapshot):
    games = snapshot.get("games", [])
    if not games:
        return []
    plat_g, est_g = week_features(games)
    # Quiet week: platform flat/down and established games shrinking.
    # On the practice snapshots the no-breakout weeks sit at plat_g <= 0.99
    # and est_g <= 0.86, while every breakout week has plat_g >= 1.17 and
    # est_g >= 0.92, so the gate below separates them with room to spare.
    if plat_g < 1.05 and est_g < 0.90:
        return []
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        f = game_features(g, plat_g, est_g)
        if f is None or is_fading(f):
            continue
        scored.append((breakout_prob(f), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if plat_g >= 1.7:
        limit = 10
    elif plat_g >= 1.3:
        limit = 6
    else:
        limit = 5
    picks = [gid for p, gid in scored[:limit] if p >= 0.05]
    return picks[:10]


def find_paths(argv):
    """Resolve (input_path, output_path).

    The grader runs the entry with MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
    set (in its docker sandbox those are /input and /output); explicit
    argv paths win when given.
    """
    if len(argv) >= 3:
        return argv[1], argv[2]
    if len(argv) == 2:
        return argv[1], None
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    ins = [n for n in names if n.endswith(".in")]
    if ins:
        stem = ins[0][:-3]
        return os.path.join(in_dir, ins[0]), os.path.join(out_dir, stem + ".out")
    return None, None


def main(argv):
    in_path, out_path = find_paths(argv)
    if in_path is None:
        # No mounted input: read the snapshot from stdin, write to stdout.
        data = json.load(sys.stdin)
        sys.stdout.write(json.dumps({"ranked": rank(data)}) + "\n")
        return 0
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    answer = json.dumps({"ranked": rank(data)})
    if out_path is None:
        sys.stdout.write(answer + "\n")
        return 0
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(answer + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
