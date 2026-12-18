"""Baselines for demo 2c (two robots cover a floor while spills appear), step 3 of the CoPH plan.

Yi Wang named the baselines on 2026-12-09: MAPPO without communication, a learned-communication
method (CommNet or TarMAC), and a classical coverage planner. All of them run on demo 2c's own
world and are measured by the ladder's own metrics:

- :mod:`.plant`: the world in numpy (CoPH's plant, walls, spills, sensing and coverage), a batch
  of episodes at a time, and the record ``coverage_demo.metrics`` reads.
- :mod:`.classical`: a frontier planner (nearest uncovered block, no messages) and an auction
  planner (the same, with coverage messages and bids), each robot following lanes.
- :mod:`.env`: the floor as a multi-agent environment with PettingZoo's parallel API (PettingZoo
  is not on cvcpkg, so this is a thin equivalent with no dependency), local observations only.
- :mod:`.mappo`: MAPPO with a centralised critic, without communication or with a CommNet
  channel whose messages are counted in bytes.
- :mod:`.ladder`: the classical planners on every floor, reported as the ladder reports CoPH.
"""
