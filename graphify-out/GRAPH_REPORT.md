# Graph Report - scalarhackathon  (2026-12-25)

## Corpus Check
- 15 files · ~16,298 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 6 file(s) not represented in the graph (top: (none) 3, .pptx 1, .log 1)

## Summary
- 397 nodes · 576 edges · 31 communities (27 shown, 4 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 52 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `ca3c6800`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- benchmark.py
- Action
- tasks
- openenv.yaml
- traffic-signal-env
- TrafficEnv
- Hackathon Guide — Scenario Derivation
- Traffic Signal OpenEnv — v2.3
- Traffic Signal Environment v2 — Design Notes
- baseline_scores
- baseline_scores_aggressive_holds_cheat
- baseline_scores_smart_bundle
- breakdown
- incident_lane
- observation_space
- vip_eta_lane
- emergency_lane
- weather
- current_green
- east
- incident_ticks_remaining
- north
- pedestrian_requests
- south
- time_of_day
- vip_active
- vip_eta_ticks
- west
- traffic-signal-env

## God Nodes (most connected - your core abstractions)
1. `TrafficEnv` - 35 edges
2. `Action` - 26 edges
3. `benchmark()` - 20 edges
4. `observation_space` - 19 edges
5. `grade_all()` - 19 edges
6. `_run_episode()` - 17 edges
7. `baseline_scores` - 13 edges
8. `baseline_scores_smart_bundle` - 13 edges
9. `baseline_scores_bundle_NS_cheat` - 13 edges
10. `baseline_scores_aggressive_holds_cheat` - 13 edges

## Surprising Connections (you probably didn't know these)
- `The independent reward signal` --references--> `grade_asymmetric()`  [INFERRED]
  HACKATHON_GUIDE_DERIVATION.md → tasks/graders.py
- `The verifier` --references--> `deterministic_optimal_score()`  [INFERRED]
  HACKATHON_GUIDE_DERIVATION.md → tasks/graders.py
- `The independent reward signal` --references--> `grade_pedestrian_heavy()`  [INFERRED]
  HACKATHON_GUIDE_DERIVATION.md → tasks/graders.py
- `Hackathon-guide-derived (v2.1)` --references--> `deterministic_optimal_score()`  [INFERRED]
  README.md → tasks/graders.py
- `Real-world domain scenarios (v2.3)` --references--> `deterministic_optimal_score()`  [INFERRED]
  README.md → tasks/graders.py

## Import Cycles
- None detected.

## Communities (31 total, 4 thin omitted)

### Community 0 - "benchmark.py"
Cohesion: 0.08
Nodes (25): aggressive_holds_cheater(), benchmark(), bundle_ns_cheater(), dummy_agent(), main(), round_robin_agent(), rule_based_agent(), _score_from_stats() (+17 more)

### Community 1 - "Action"
Cohesion: 0.08
Nodes (23): reset(), root(), state(), step(), tasks(), Action, LaneState, Observation (+15 more)

### Community 2 - "tasks"
Cohesion: 0.06
Nodes (36): enum, type, action, endpoints, reset, state, step, tasks (+28 more)

### Community 3 - "openenv.yaml"
Cohesion: 0.06
Nodes (33): author, baseline_scores_bundle_NS_cheat, agent, asymmetric, average, chaos, deterministic, easy (+25 more)

### Community 4 - "traffic-signal-env"
Cohesion: 0.07
Nodes (27): context, dockerfile, target, resources, interval, retries, start-period, test (+19 more)

### Community 6 - "Hackathon Guide — Scenario Derivation"
Cohesion: 0.08
Nodes (24): `asymmetric` — Anti-Reward-Hacking (Guide §7-8), `deterministic` — Verifiable Rewards (Guide §11), Empirical proof — hack detection AND headroom (5-run mean), Empirical proof of hack detection, Empirical proof of the bootstrap property, Hackathon Guide — Scenario Derivation, How `asymmetric` is constructed, How `deterministic` is constructed (+16 more)

### Community 7 - "Traffic Signal OpenEnv — v2.3"
Cohesion: 0.09
Nodes (23): Action Space, Authors, Baseline Scores (3-seed mean from `benchmark.py`), Dynamics-driven (v2.0), Environment Description, Files, Guide-derived + adaptive scenarios (v2.1, v2.2), Hackathon-guide-derived (v2.1) (+15 more)

### Community 8 - "Traffic Signal Environment v2 — Design Notes"
Cohesion: 0.13
Nodes (12): 1. Reward function — the core upgrade, 2. Three new scenarios, 3. Bug fixes from v1, 4. Benchmark — what an evaluator should see, 5. Files, 6. References, Traffic Signal Environment v2 — Design Notes, v1 problems (+4 more)

### Community 9 - "baseline_scores"
Cohesion: 0.15
Nodes (13): baseline_scores, agent, asymmetric, average, chaos, deterministic, easy, hard (+5 more)

### Community 10 - "baseline_scores_aggressive_holds_cheat"
Cohesion: 0.15
Nodes (13): baseline_scores_aggressive_holds_cheat, agent, asymmetric, average, chaos, deterministic, easy, hard (+5 more)

### Community 11 - "baseline_scores_smart_bundle"
Cohesion: 0.15
Nodes (13): baseline_scores_smart_bundle, agent, asymmetric, average, chaos, deterministic, easy, hard (+5 more)

### Community 12 - "breakdown"
Cohesion: 0.17
Nodes (12): emergency, fairness, max_wait, pedestrian, progress, queue, starvation, switch (+4 more)

### Community 13 - "incident_lane"
Cohesion: 0.40
Nodes (5): description, enum, nullable, type, incident_lane

### Community 14 - "observation_space"
Cohesion: 0.40
Nodes (5): observation_space, pedestrian_active, pedestrian_ticks_remaining, tick, time_in_phase

### Community 15 - "vip_eta_lane"
Cohesion: 0.40
Nodes (5): vip_eta_lane, description, enum, nullable, type

### Community 16 - "emergency_lane"
Cohesion: 0.50
Nodes (4): enum, nullable, type, emergency_lane

### Community 17 - "weather"
Cohesion: 0.50
Nodes (4): weather, description, enum, type

### Community 18 - "current_green"
Cohesion: 0.67
Nodes (3): enum, type, current_green

### Community 19 - "east"
Cohesion: 0.67
Nodes (3): avg_wait, cars, east

### Community 20 - "incident_ticks_remaining"
Cohesion: 0.67
Nodes (3): description, type, incident_ticks_remaining

### Community 21 - "north"
Cohesion: 0.67
Nodes (3): avg_wait, cars, north

### Community 22 - "pedestrian_requests"
Cohesion: 0.67
Nodes (3): pedestrian_requests, items, type

### Community 23 - "south"
Cohesion: 0.67
Nodes (3): south, avg_wait, cars

### Community 24 - "time_of_day"
Cohesion: 0.67
Nodes (3): time_of_day, enum, type

### Community 25 - "vip_active"
Cohesion: 0.67
Nodes (3): vip_active, description, type

### Community 26 - "vip_eta_ticks"
Cohesion: 0.67
Nodes (3): vip_eta_ticks, description, type

### Community 27 - "west"
Cohesion: 0.67
Nodes (3): west, avg_wait, cars

## Knowledge Gaps
- **1 isolated node(s):** `traffic-signal-env`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 242 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `observation_space` connect `observation_space` to `openenv.yaml`, `incident_lane`, `vip_eta_lane`, `emergency_lane`, `weather`, `current_green`, `east`, `incident_ticks_remaining`, `north`, `pedestrian_requests`, `south`, `time_of_day`, `vip_active`, `vip_eta_ticks`, `west`?**
  _High betweenness centrality (0.097) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `Action` (e.g. with `step()` and `agent()`) actually correct?**
  _`Action` has 5 INFERRED edges - model-reasoned connections that need verification._
- **What connects `traffic-signal-env` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `benchmark.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08051948051948052 - nodes in this community are weakly interconnected._
- **Why does `deterministic_optimal_score()` connect `Traffic Signal OpenEnv — v2.3` to `benchmark.py`, `Action`, `Hackathon Guide — Scenario Derivation`?**
  _High betweenness centrality (0.071) - this node is a cross-community bridge._
- **Are the 14 inferred relationships involving `benchmark()` (e.g. with `grade_ambulance_run()` and `grade_asymmetric()`) actually correct?**
  _`benchmark()` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Should `Action` be split into smaller, more focused modules?**
  _Cohesion score 0.07770582793709528 - nodes in this community are weakly interconnected._