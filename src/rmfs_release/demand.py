import numpy as np
import warehouse as wh

def lifelong(layout,wave,seed,rate,p_hot=None,end=None):
    p_hot=(.65 if wave else .32) if p_hot is None else p_hot
    if not 0 <= p_hot <= 1:
        raise ValueError("p_hot outside [0,1]")
    end=(1800 if wave else 1200) if end is None else end
    m = wh.map_info(layout)
    picks = [np.flatnonzero(m["cell_node"] == z) for z in range(m["zones"])]
    stations = m["stations"]
    station_nodes = m["cell_node"][stations]
    banks = [stations[station_nodes == node] for node in np.unique(station_nodes)]
    rng = np.random.default_rng(seed + (0 if wave else 7_000_000))
    records = []
    for t in range(end):
        wave = t // 300
        for _ in range(rng.poisson(rate)):
            z = int(rng.integers(len(picks)))
            target = stations
            if rng.random() < p_hot:
                z = (wave + int(rng.integers(2))) % len(picks)
                target = banks[wave % len(banks)]
            records.append((len(records), rng.choice(picks[z]), rng.choice(target), t, 0, z))
    return np.asarray(records, np.int32).reshape(-1,6), end
