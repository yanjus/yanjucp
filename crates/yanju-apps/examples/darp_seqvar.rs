// YAnJu CP Solver (Yet ANother JUstified) - yanju-apps
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Dial-a-ride (pickup and delivery with time windows, ride times and
//! capacities) on `SeqVar`s (sequence variables of Delecluse, Schaus and
//! Van Hentenryck, CP 2022, <https://doi.org/10.4230/LIPIcs.CP.2022.19>),
//! mirroring MaxiCP's `DARPSeqVar` (<https://github.com/aia-uclouvain/maxicp>): one sequence per
//! vehicle, `TransitionTimes`, `Cumulative` and `Distance` per route, each
//! node visited once, ride-time, pickup-before-delivery and route-duration
//! limits, minimising the total distance.
//!
//! ```text
//! cargo run --release -p yanju-apps --example darp_seqvar -- FILE [TIME_LIMIT_S] [maxicp] [scaled-capacity]
//! ```
//!
//! FILE: a Cordeau (2003) instance (`data/DARP/Cordeau2003` in MaxiCP; J.-F.
//! Cordeau, G. Laporte, "A tabu search heuristic for the static multi-vehicle
//! dial-a-ride problem", Transportation Research Part B, 2003).
//! Times and distances are scaled by 100 and rounded, as MaxiCP.
//! * `maxicp`: MaxiCP's branching score, `d[pred][node] + d[node][succ] -
//!   d[node][succ]` (its typo: only the first leg counts). The default is
//!   the detour `d[pred][node] + d[node][succ] - d[pred][succ]`.
//! * `scaled-capacity`: MaxiCP scales the capacity by 100 but not the
//!   loads, which makes the capacity non-binding; this flag reproduces it.
//!   The default uses the real capacity.

use std::time::Instant;
use yanju_core::seqvar::{SeqStatus, SeqVar, OP_INSERT, OP_REQUIRE};
use yanju_core::variables::{PropId, VarId, Variable, VariableStore};
use yanju_core::{
    BranchingHeuristic, Decision, DecisionKind, Domain, PropagResult, Propagator, SearchControl,
    SolveConfig, Solver, StateManager, TrailingStateManager,
};
use yanju_propagators::constraints::WeightedSum;
use yanju_propagators::seqvar::{
    add_cumulative, add_seq_var, triangle_violation, Distance, TransitionTimes, VisitOnce,
};

const SCALING: i64 = 100;

struct Node {
    x: f64,
    y: f64,
    duration: i64,
    load: i64,
    tw: (i64, i64),
}

struct Instance {
    n_vehicle: usize,
    n_request: usize,
    max_route: i64,
    capacity: i64,
    max_ride: i64,
    depot: Node,
    nodes: Vec<Node>,
}

fn read(path: &str) -> Instance {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1)
    });
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let head: Vec<i64> = lines
        .next()
        .expect("header")
        .split_whitespace()
        .map(|t| t.parse().expect("integer"))
        .collect();
    let node = |l: &str| {
        let f: Vec<&str> = l.split_whitespace().collect();
        let i = |k: usize| f[k].parse::<i64>().expect("integer");
        Node {
            x: f[1].parse().expect("x"),
            y: f[2].parse().expect("y"),
            duration: i(3) * SCALING,
            load: i(4),
            tw: (i(5) * SCALING, i(6) * SCALING),
        }
    };
    let depot = node(lines.next().expect("depot"));
    let nodes: Vec<Node> = lines.map(node).collect();
    Instance {
        n_vehicle: head[0] as usize,
        n_request: nodes.len() / 2,
        max_route: head[2] * SCALING,
        capacity: head[3],
        max_ride: head[4] * SCALING,
        depot,
        nodes,
    }
}

/// `x + c <= y` on bounds.
struct LeqOffset {
    id: PropId,
    scope: [VarId; 2],
    c: i64,
}

impl<S: StateManager> Propagator<S> for LeqOffset {
    fn propagate(&mut self, sm: &mut S, store: &mut VariableStore<S>) -> PropagResult {
        let [x, y] = self.scope;
        let (xmin, ymax) = (store.get_int_var(x).min(), store.get_int_var(y).max());
        let a = store.get_int_var_mut(y).update_min(xmin + self.c, sm);
        if a == PropagResult::Failure {
            return a;
        }
        let b = store.get_int_var_mut(x).update_max(ymax - self.c, sm);
        if b == PropagResult::Failure {
            return b;
        }
        if a == PropagResult::Changed || b == PropagResult::Changed {
            PropagResult::Changed
        } else {
            PropagResult::NoChange
        }
    }

    fn name(&self) -> &'static str {
        "LeqOffset"
    }

    fn id(&self) -> PropId {
        self.id
    }

    fn scope(&self) -> &[VarId] {
        &self.scope
    }

    fn is_idempotent(&self) -> bool {
        true
    }
}

/// MaxiCP's DARP search, binary: the request node with the fewest
/// insertions over all routes (required nodes first), inserted at its
/// best-scored `(route, pred)`; refutation `not_between` there. Once the
/// routes are fixed, the times in route order, earliest first.
struct DarpBranching {
    routes: Vec<VarId>,
    time: Vec<VarId>,
    dist: Vec<Vec<i64>>,
    n_request_nodes: u32,
    maxicp_score: bool,
    buf: Vec<u32>,
}

impl<S: StateManager> BranchingHeuristic<S> for DarpBranching {
    fn next_decision(&mut self, store: &VariableStore<S>, _sm: &S) -> Option<Decision> {
        let route = |x: VarId| store.struct_var::<SeqVar<S>>(x).expect("SeqVar");
        let mut best: Option<(u64, u32)> = None;
        for node in 0..self.n_request_nodes {
            let mut n_insert = 0u64;
            let mut required = false;
            for &x in &self.routes {
                let v = route(x);
                n_insert += v.n_insert(node) as u64;
                required |= v.is_node(node, SeqStatus::Required);
            }
            if !required {
                n_insert *= 10_000;
            }
            if n_insert > 0 && best.is_none_or(|(b, _)| n_insert < b) {
                best = Some((n_insert, node));
            }
        }
        if let Some((_, node)) = best {
            let d = |a: u32, b: u32| self.dist[a as usize][b as usize];
            let mut choice: Option<(i64, VarId, u32)> = None;
            for &x in &self.routes {
                let v = route(x);
                self.buf.resize(v.n_node(), 0);
                let k = v.fill_insert(node, &mut self.buf);
                for &p in &self.buf[..k] {
                    let q = v.member_after(p);
                    let score = if self.maxicp_score {
                        d(p, node)
                    } else {
                        d(p, node) + d(node, q) - d(p, q)
                    };
                    if choice.is_none_or(|(s, _, _)| score < s) {
                        choice = Some((score, x, p));
                    }
                }
            }
            let (_, x, p) = choice.expect("n_insert > 0");
            return Some(Decision {
                var_id: x,
                value: SeqVar::<S>::insert_arg(p, node),
                kind: DecisionKind::Refine(OP_INSERT),
            });
        }
        // Every request node is a member somewhere: settle the rest of the
        // routes (a node left insertable without insertion is excluded).
        for &x in &self.routes {
            let v = route(x);
            if let Some(node) = v.nodes(SeqStatus::Insertable).first() {
                return Some(Decision {
                    var_id: x,
                    value: i64::from(*node),
                    kind: DecisionKind::Refute(OP_REQUIRE),
                });
            }
        }
        // Times along each route.
        for &x in &self.routes {
            for node in route(x).members_ordered() {
                let t = store.get_int_var(self.time[node as usize]);
                if !t.is_fixed() {
                    return Some(Decision {
                        var_id: t.id(),
                        value: t.min(),
                        kind: DecisionKind::Assign,
                    });
                }
            }
        }
        store.int_vars().find(|v| !v.is_fixed()).map(|v| Decision {
            var_id: v.id(),
            value: v.min(),
            kind: DecisionKind::Assign,
        })
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1) else {
        eprintln!("usage: darp_seqvar FILE [TIME_LIMIT_S] [maxicp] [scaled-capacity]");
        std::process::exit(2);
    };
    let limit: u64 = args.get(2).map_or(20, |s| s.parse().expect("seconds"));
    let maxicp_score = args.iter().any(|a| a == "maxicp");
    let scaled_capacity = args.iter().any(|a| a == "scaled-capacity");
    let inst = read(path);
    let (nv, nr) = (inst.n_vehicle, inst.n_request);
    // Nodes: pickups 0..nr, deliveries nr..2nr, start depots 2nr..2nr+nv,
    // end depots after.
    let n = 2 * nr + 2 * nv;
    let node = |i: usize| {
        if i < 2 * nr {
            &inst.nodes[i]
        } else {
            &inst.depot
        }
    };
    let dist: Vec<Vec<i64>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let (a, b) = (node(i), node(j));
                    (((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt() * SCALING as f64).round()
                        as i64
                })
                .collect()
        })
        .collect();
    let service: Vec<i64> = (0..n).map(|i| node(i).duration).collect();
    if let Some((i, j, k)) = triangle_violation(&dist, Some(&service)) {
        println!("note: rounding breaks the triangle inequality ({i}, {j}, {k}), as in MaxiCP");
    }
    let capacity = if scaled_capacity {
        inst.capacity * SCALING
    } else {
        inst.capacity
    };
    let mut s = Solver::<TrailingStateManager>::new();
    let routes: Vec<VarId> = (0..nv)
        .map(|v| add_seq_var(&mut s, n, (2 * nr + v) as u32, (2 * nr + nv + v) as u32))
        .collect();
    let time: Vec<VarId> = (0..n)
        .map(|i| {
            let (a, b) = node(i).tw;
            s.add_int_var(Domain::from_range(a, b))
        })
        .collect();
    let pickups: Vec<u32> = (0..nr as u32).collect();
    let drops: Vec<u32> = (nr as u32..2 * nr as u32).collect();
    let load: Vec<i64> = (0..nr).map(|i| inst.nodes[i].load).collect();
    let mut lengths = Vec::new();
    for &r in &routes {
        let p = TransitionTimes::new(
            s.next_prop_id(),
            r,
            time.clone(),
            dist.clone(),
            Some(service.clone()),
        );
        s.add_constraint(p);
        add_cumulative(&mut s, r, &pickups, &drops, &load, capacity);
        let len = s.add_int_var(Domain::from_range(0, inst.depot.tw.1));
        let p = Distance::new(s.next_prop_id(), r, dist.clone(), len);
        s.add_constraint(p);
        lengths.push(len);
    }
    let leq = |s: &mut Solver<TrailingStateManager>, x: usize, c: i64, y: usize| {
        let p = LeqOffset {
            id: s.next_prop_id(),
            scope: [time[x], time[y]],
            c,
        };
        s.add_constraint(p);
    };
    for i in 0..nr {
        // Ride time, and the delivery after the pickup.
        leq(&mut s, nr + i, -(service[i] + inst.max_ride), i);
        leq(&mut s, i, service[i] + dist[i][nr + i], nr + i);
    }
    for v in 0..nv {
        leq(&mut s, 2 * nr + nv + v, -inst.max_route, 2 * nr + v);
    }
    let p = VisitOnce::new(s.next_prop_id(), routes.clone(), (0..n as u32).collect());
    s.add_constraint(p);
    let total = s.add_int_var(Domain::from_range(0, inst.depot.tw.1 * nv as i64));
    let mut vars = lengths.clone();
    vars.push(total);
    let mut weights = vec![1; nv];
    weights.push(-1);
    let p = WeightedSum::new(s.next_prop_id(), vars, weights, 0);
    s.add_constraint(p);
    s.set_branching(DarpBranching {
        routes: routes.clone(),
        time: time.clone(),
        dist: dist.clone(),
        n_request_nodes: 2 * nr as u32,
        maxicp_score,
        buf: Vec::new(),
    });
    s.set_config(SolveConfig {
        time_limit_ms: Some(limit * 1000),
        ..s.config().clone()
    });
    let t0 = Instant::now();
    let mut best_routes: Vec<Vec<u32>> = Vec::new();
    let r = s.minimize_with(total, |st| {
        best_routes = routes
            .iter()
            .map(|&x| {
                st.struct_var::<SeqVar<TrailingStateManager>>(x)
                    .unwrap()
                    .members_ordered()
            })
            .collect();
        SearchControl::Continue
    });
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "{path}: {nr} requests, {nv} vehicles, capacity {capacity}, score {}: status {:?}, length {}, {} nodes, {} fails, {ms:.0} ms",
        if maxicp_score { "maxicp" } else { "detour" },
        r.status,
        r.objective_value.map_or("-".into(), |v| format!("{:.2}", v as f64 / SCALING as f64)),
        r.stats.nodes,
        r.stats.backtracks
    );
    // Independent check of the best solution, from its routes and times.
    if let Some(sol) = r.solution.as_ref() {
        let t = |i: u32| sol[&time[i as usize]];
        let mut seen = vec![0; n];
        let mut total_len = 0;
        for route in &best_routes {
            let mut on_board = 0;
            for w in route.windows(2) {
                let (a, b) = (w[0] as usize, w[1] as usize);
                total_len += dist[a][b];
                assert!(
                    t(w[0]) + service[a] + dist[a][b] <= t(w[1]),
                    "times along {route:?}"
                );
            }
            for &x in route {
                let i = x as usize;
                seen[i] += 1;
                assert!(
                    node(i).tw.0 <= t(x) && t(x) <= node(i).tw.1,
                    "window of {x}"
                );
                if i < nr {
                    on_board += inst.nodes[i].load;
                    let d = (nr + i) as u32;
                    let (pi, pd) = (
                        route.iter().position(|&y| y == x),
                        route.iter().position(|&y| y == d),
                    );
                    assert!(pi < pd, "delivery {d} after pickup {x}");
                    assert!(t(d) - (t(x) + service[i]) <= inst.max_ride, "ride of {x}");
                } else if i < 2 * nr {
                    on_board -= inst.nodes[i - nr].load;
                }
                assert!(on_board <= capacity, "capacity at {x}");
            }
            let (first, last) = (route[0], *route.last().unwrap());
            assert!(t(last) - t(first) <= inst.max_route, "route duration");
        }
        assert!(seen.iter().all(|&c| c == 1), "each node once");
        assert_eq!(Some(total_len), r.objective_value, "total length");
        println!("solution checked: routes {best_routes:?}");
    }
}
