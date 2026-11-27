"""P6: frames carry a contact ID per burst, so the console can colour bursts per
contact and build every per-contact view from one burst table."""

from magnull.api.live import LiveConfig, Pipeline, timing_for
from magnull.api.schemas import Site
from magnull.sources.demo import demo_scene
from magnull.sources.simulated import SimulatorSource
from magnull.tracking.contacts import Tracker

DELHI = Site(lat=28.6139, lon=77.2090, alt_m=216.0)


def test_bursts_carry_the_contact_they_were_assigned_to():
    src = SimulatorSource(sample_rate_hz=20e6, seed=0, demo=demo_scene(seed=0, n_drones=2))
    pipe = Pipeline(LiveConfig(site=DELHI), src, timing_for(src))
    n = int(round(pipe.timing.block_s * src.sample_rate_hz))
    frames = [f for k in range(6) for f in pipe.process(src.read(n), 0.0, k)]
    bursts = [b for f in frames for b in f["bursts"]]
    assert bursts and all(b.contact_id for b in bursts)
    known = {c["id"] for f in frames for c in f["contacts"]} | set(pipe.tracker.merged)
    assert {b.contact_id for b in bursts} <= known | {c.id for c in pipe.tracker.lost}
    # merged IDs are resolved: no burst points at a retired contact
    assert not {b.contact_id for b in bursts} & set(pipe.tracker.merged)


def test_resolve_follows_merge_chains():
    t = Tracker()
    t.merged.update({"C-0003": "C-0002", "C-0002": "C-0001"})
    assert t.resolve("C-0003") == "C-0001" and t.resolve("C-0009") == "C-0009"
