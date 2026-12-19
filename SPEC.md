Read SPEC.md and CLAUDE.md first. We are upgrading this from a basic script into a production-grade, open-source traffic optimization framework tailored specifically for Astana, Kazakhstan (capable of scaling to any city via OpenStreetMap).

Your goal is to design and build a clean, reproducible, scientifically rigorous system that transport engineers (e.g., CTS / city traffic authorities) and journalists can understand immediately.

Use /model opusplan mindset: plan the architecture cleanly first, then implement modular, well-typed Python code. Do NOT over-engineer with heavy databases or unnecessary web servers unless explicitly needed for a static HTML report.

Include the following features (and feel free to add high-impact engineering improvements that make the analysis more credible and visually compelling):

1. **Real-world Astana bottleneck presets:** Support loading real OpenStreetMap intersections/corridors by bounding box or preset coordinates (e.g., Turan Ave, Mangilik El / Uly Dala, or any user-supplied `.osm` file) and converting them to SUMO networks cleanly with proper lane/traffic-light geometry.
2. **Realistic, reproducible traffic demand:** Generate peak-hour flows (morning & evening) with configurable vehicle mix (cars, buses/public transit priority consideration, heavy vehicles) and fixed random seeds so every result is 100% reproducible.
3. **Multiple optimization strategies (not just one):**
   - `baseline`: Original/default fixed-time signal plan.
   - `optimized_fixed`: Grid/random search over green-phase splits and cycle lengths.
   - `adaptive_traci`: Rule-based/queue-aware adaptive control via TraCI (e.g., max-pressure or queue-threshold phase extension with min/max green safety bounds and yellow/all-red clearance phases).
   - Optional: **Bus/public transit priority mode** (if a bus is approaching, extend green slightly within safety limits).
4. **Rich engineering & ESG metrics (beyond just speed):**
   - Average & 95th-percentile waiting time (seconds)
   - Average trip duration & travel speed (km/h)
   - Maximum & average queue length (meters / vehicles)
   - Throughput (vehicles completed per hour)
   - **Estimated CO2 & fuel savings** (using SUMO emissions model or standard HBEFA/idle-fuel estimates — journalists and officials love tangible numbers like "X liters of fuel and Y kg CO2 saved per hour at one intersection")
   - Safety/fairness check: ensure no cross-street starves beyond a max wait threshold.
5. **Publication-ready outputs (works headless in Termux AND generates visuals):**
   - `results.csv` and `summary.json` with exact before/after deltas (%)
   - High-resolution `comparison_charts.png` (matplotlib: wait time, queue length, throughput, and CO2 side-by-side)
   - **Self-contained interactive HTML report (`report.html`)** with clean summary cards, before/after comparison tables, key takeaways, and embedded charts — so it can be opened directly on a phone or attached to an official proposal / eOtinish without running Python.
6. **Documentation & Credibility:**
   - Add a `LIMITATIONS.md` or clear section in `README.md` explaining that demand is synthetic until calibrated with real city sensor/camera data, and exactly what CSV/loop-detector format the city needs to plug in to calibrate it.
   - Include CLI flags (`--preset`, `--mode`, `--seed`, `--steps`) and a `--demo` / dry-run mode that verifies everything works cleanly even on resource-constrained devices.
   - Add `pytest` unit tests for the optimization logic and metrics aggregation.

First, inspect the current environment (check if SUMO, TraCI, Python packages, and memory limits are available). Then present a concise implementation plan (max 10 lines) and start building step by step.
