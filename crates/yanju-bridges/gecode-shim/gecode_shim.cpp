// YAnJu CP Solver (Yet ANother JUstified) - yanju-bridges
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// SPDX-License-Identifier: MIT OR Apache-2.0

// yanju-bridges Gecode shim: a hand-written `extern "C"` facade over Gecode 6.x
// (https://www.gecode.org)
// (feature `gecode-bridge`; compiled by build.rs with the `cc` crate only when
// the Gecode headers are found). bindgen is not used: Gecode's API is C++
// (templates, inheritance, exceptions), which bindgen cannot bind usefully,
// and it would need libclang at build time.
//
// Wire format: see `yanju_bridges::textproto` (model text in, result text out).
// Translation (gecode/int.hh):
//   AllDifferent    -> distinct(x, IPL_DOM)      (repeated var => failure)
//   Sum             -> linear(x, IRT_EQ, rhs)
//   Linear          -> linear(a, x, IRT_EQ, rhs)
//   Element         -> element(IntArgs, idx, result)
//   Table           -> extensional(x, TupleSet)
//   Circuit         -> circuit(x)                (successor encoding, 0-based; repeated var => failure)
//   Cumulative      -> cumulative(cap, s, p, u)  (tasks with p = 0 or u = 0 dropped)
//   Disjunctive     -> unary(s, p)               (tasks with p = 0 dropped)
//   SlidingSequence -> sequence(x, IntSet, q, lo, hi), bounds clamped to [0, q]
//   LessOrEqual / Equal / NotEqual -> linear([1, -1], [x, y], IRT_LQ / EQ / NQ, c)
//   Absolute        -> abs(x, y)
//   Mul             -> mult(x, y, z)
//   Maximum / Minimum -> max / min(xs, y)
//   IsEqual / IsLessOrEqual / IsEqualVar / IsLessOrEqualVar
//                   -> rel(x, IRT_EQ / IRT_LQ, c or y, b') with channel(b', b)
//   Or / IsOr       -> rel(BOT_OR, b'.., 1 / b'), each b' channelled to its variable
//   NegativeTable   -> extensional(x, TupleSet, false)
//   Element2D       -> element(m, j, cols, i, rows, z)   (a[x + w * y] = z, row-major)
//   LexLeq          -> rel(xs, IRT_LQ, ys)                (lexicographic)
//   Inverse         -> channel(f, g)
//   Regular         -> state variables q_0..q_n, q_0 = initial, q_n accepting,
//                      extensional(q_i, x_i, q_i+1) over the transitions (Gecode's
//                      DFA needs a deterministic automaton; CpModel's may not be)
//   BinPacking      -> binpacking(loads, items, sizes)
// unary / cumulative / sequence / extensional and the globals above reject a
// repeated unassigned variable (Int::ArgumentSame), so repeats are replaced by
// fresh equal copies.
// Search: DFS (first solution / enumeration) or BAB (objective) over all
// model variables, INT_VAL_MIN unless RandomVal; a custom Search::Stop
// enforces the time and node limits and the cancel flags.
// Limits: the clock starts when `cpg_solve` is entered, so the time limit
// covers parsing, posting, root propagation and search. The deadline and the
// cancel flags are checked between two posts and at every search node; the
// root propagation (`status()`) and a single node's fix-point cannot be
// interrupted. Gecode's `Int::OutOfLimits` becomes an `I` (invalid model) line.
// Ownership: every heap object is held by a std::unique_ptr, so nothing leaks
// when Gecode throws.

#include <gecode/int.hh>
#include <gecode/search.hh>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace Gecode;

namespace {

const unsigned int SEED = 0x5EED;

struct Rec {
  std::string kind;
  std::vector<int> vars;
  std::vector<int> params;
};

struct Spec {
  std::vector<std::pair<int, int>> dom;
  std::vector<Rec> cons;
  int obj = -1;
  bool minimize = true;
  std::string heuristic = "InputOrder";
};

struct ParseError {
  std::string msg;
};

/// Deadline + cancel flags (Rust `AtomicBool`s, may be null) shared by model
/// posting and the search stop object.
struct Interrupt {
  std::chrono::steady_clock::time_point t0;
  long long time_ms;
  const unsigned char* cancel1;
  const unsigned char* cancel2;
  static bool raised(const unsigned char* f) {
    return f != nullptr && __atomic_load_n(f, __ATOMIC_ACQUIRE) != 0;
  }
  bool cancelled() const { return raised(cancel1) || raised(cancel2); }
  bool time_up() const {
    if (time_ms < 0) return false;
    auto el = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    return el >= time_ms;
  }
};

/// Posting stopped by the deadline or a cancel flag.
struct Interrupted {};

Spec parse(const char* text) {
  std::istringstream in(text);
  Spec s;
  std::string tag;
  auto num = [&in]() {
    long long v;
    if (!(in >> v)) throw ParseError{"truncated model"};
    return static_cast<int>(v);
  };
  while (in >> tag) {
    if (tag == "V") {
      int n = num();
      for (int i = 0; i < n; i++) {
        int lo = num();
        int hi = num();
        s.dom.emplace_back(lo, hi);
      }
    } else if (tag == "C") {
      Rec r;
      if (!(in >> r.kind)) throw ParseError{"truncated model"};
      int k = num();
      for (int i = 0; i < k; i++) r.vars.push_back(num());
      int m = num();
      for (int i = 0; i < m; i++) r.params.push_back(num());
      s.cons.push_back(r);
    } else if (tag == "O") {
      s.obj = num();
      s.minimize = num() == 1;
    } else if (tag == "H") {
      if (!(in >> s.heuristic)) throw ParseError{"truncated model"};
    } else {
      throw ParseError{"bad tag " + tag};
    }
  }
  return s;
}

class Model : public Space {
 public:
  IntVarArray x;
  int obj;
  bool minimize;

  Model(const Spec& s, const Interrupt& irq)
      : x(*this, static_cast<int>(s.dom.size())), obj(s.obj), minimize(s.minimize) {
    for (size_t i = 0; i < s.dom.size(); i++)
      x[static_cast<int>(i)] = IntVar(*this, s.dom[i].first, s.dom[i].second);
    for (const Rec& c : s.cons) {
      if (failed()) break;
      if (irq.cancelled() || irq.time_up()) throw Interrupted{};
      post(c);
    }
    if (failed()) return;
    IntVarArgs all(x);
    Rnd r(SEED);
    const std::string& h = s.heuristic;
    if (h == "FirstFail") branch(*this, all, INT_VAR_SIZE_MIN(), INT_VAL_MIN());
    else if (h == "DomDeg") branch(*this, all, INT_VAR_DEGREE_SIZE_MAX(), INT_VAL_MIN());
    else if (h == "DomWDeg") branch(*this, all, INT_VAR_AFC_SIZE_MAX(), INT_VAL_MIN());
    else if (h == "RandomVar") branch(*this, all, INT_VAR_RND(r), INT_VAL_MIN());
    else if (h == "RandomVal") branch(*this, all, INT_VAR_NONE(), INT_VAL_RND(r));
    else branch(*this, all, INT_VAR_NONE(), INT_VAL_MIN());
  }

  Model(Model& m) : Space(m), obj(m.obj), minimize(m.minimize) { x.update(*this, m.x); }

  Space* copy() override { return new Model(*this); }

  void constrain(const Space& b) override {
    const Model& best = static_cast<const Model&>(b);
    rel(*this, x[obj], minimize ? IRT_LE : IRT_GR, best.x[obj].val());
  }

 private:
  IntVarArgs vars(const std::vector<int>& vs) {
    IntVarArgs a(static_cast<int>(vs.size()));
    for (size_t i = 0; i < vs.size(); i++) a[static_cast<int>(i)] = x[vs[i]];
    return a;
  }

  static bool has_dup(const std::vector<int>& vs) {
    std::set<int> s(vs.begin(), vs.end());
    return s.size() != vs.size();
  }

  /// Replace repeated variables by fresh copies constrained equal.
  IntVarArgs distinct_copies(const std::vector<int>& vs) {
    IntVarArgs a(static_cast<int>(vs.size()));
    std::set<int> seen;
    for (size_t i = 0; i < vs.size(); i++) {
      IntVar v = x[vs[i]];
      if (!seen.insert(vs[i]).second) {
        IntVar c(*this, v.min(), v.max());
        rel(*this, c, IRT_EQ, v);
        v = c;
      }
      a[static_cast<int>(i)] = v;
    }
    return a;
  }

  /// A Boolean channelled to model variable i (so i is 0 or 1).
  BoolVar boolvar(int i) {
    BoolVar b(*this, 0, 1);
    channel(*this, b, x[i]);
    return b;
  }

  void post(const Rec& c) {
    const std::vector<int>& p = c.params;
    const int n = static_cast<int>(c.vars.size());
    if (c.kind == "AllDifferent") {
      if (has_dup(c.vars)) { fail(); return; }
      distinct(*this, vars(c.vars), IPL_DOM);
    } else if (c.kind == "Sum") {
      linear(*this, vars(c.vars), IRT_EQ, p.empty() ? 0 : p[0]);
    } else if (c.kind == "Linear") {
      IntArgs a(n);
      for (int i = 0; i < n; i++) a[i] = p[i];
      linear(*this, a, vars(c.vars), IRT_EQ, p[n]);
    } else if (c.kind == "Element") {
      IntArgs arr(static_cast<int>(p.size()));
      for (size_t i = 0; i < p.size(); i++) arr[static_cast<int>(i)] = p[i];
      element(*this, arr, x[c.vars[0]], x[c.vars[1]]);
    } else if (c.kind == "Table") {
      if (p.empty()) { fail(); return; }
      TupleSet ts(n);
      for (size_t r = 0; r + n <= p.size(); r += n) {
        IntArgs t(n);
        for (int i = 0; i < n; i++) t[i] = p[r + i];
        ts.add(t);
      }
      ts.finalize();
      extensional(*this, distinct_copies(c.vars), ts);
    } else if (c.kind == "Circuit") {
      if (has_dup(c.vars)) { fail(); return; }
      if (n == 1) { rel(*this, x[c.vars[0]], IRT_EQ, 0); return; }
      circuit(*this, vars(c.vars));
    } else if (c.kind == "Cumulative") {
      std::vector<int> keep;
      for (int i = 0; i < n; i++)
        if (p[1 + i] > 0 && p[1 + n + i] > 0) keep.push_back(i);
      if (keep.empty()) return;
      std::vector<int> sv;
      IntArgs d(static_cast<int>(keep.size())), u(static_cast<int>(keep.size()));
      for (size_t k = 0; k < keep.size(); k++) {
        sv.push_back(c.vars[keep[k]]);
        d[static_cast<int>(k)] = p[1 + keep[k]];
        u[static_cast<int>(k)] = p[1 + n + keep[k]];
      }
      cumulative(*this, p[0], distinct_copies(sv), d, u);
    } else if (c.kind == "Disjunctive") {
      std::vector<int> sv;
      std::vector<int> dv;
      for (int i = 0; i < n; i++)
        if (p[i] > 0) { sv.push_back(c.vars[i]); dv.push_back(p[i]); }
      if (sv.size() < 2) return;
      IntArgs d(static_cast<int>(dv.size()));
      for (size_t k = 0; k < dv.size(); k++) d[static_cast<int>(k)] = dv[k];
      unary(*this, distinct_copies(sv), d);
    } else if (c.kind == "SlidingSequence") {
      const int q = p[0];
      const int lo = std::max(p[1], 0), hi = std::min(p[2], q);
      if (lo > hi) { fail(); return; }
      if (p.size() == 3) {  // empty value set: every window counts 0
        if (lo > 0) fail();
        return;
      }
      IntArgs vals(static_cast<int>(p.size()) - 3);
      for (size_t i = 3; i < p.size(); i++) vals[static_cast<int>(i) - 3] = p[i];
      sequence(*this, distinct_copies(c.vars), IntSet(vals), q, lo, hi);
    } else if (c.kind == "LessOrEqual" || c.kind == "Equal" || c.kind == "NotEqual") {
      IntArgs a(2);
      a[0] = 1;
      a[1] = -1;
      IntRelType r = c.kind == "LessOrEqual" ? IRT_LQ : c.kind == "Equal" ? IRT_EQ : IRT_NQ;
      linear(*this, a, vars(c.vars), r, p.empty() ? 0 : p[0]);
    } else if (c.kind == "Absolute") {
      abs(*this, x[c.vars[0]], x[c.vars[1]]);
    } else if (c.kind == "Mul") {
      IntVarArgs v = distinct_copies(c.vars);
      mult(*this, v[0], v[1], v[2]);
    } else if (c.kind == "Maximum" || c.kind == "Minimum") {
      IntVarArgs v = distinct_copies(c.vars);
      IntVarArgs in(n - 1);
      for (int i = 0; i < n - 1; i++) in[i] = v[i];
      if (c.kind == "Maximum") max(*this, in, v[n - 1]);
      else min(*this, in, v[n - 1]);
    } else if (c.kind == "IsEqual" || c.kind == "IsLessOrEqual") {
      rel(*this, x[c.vars[1]], c.kind == "IsEqual" ? IRT_EQ : IRT_LQ, p[0], boolvar(c.vars[0]));
    } else if (c.kind == "IsEqualVar" || c.kind == "IsLessOrEqualVar") {
      rel(*this, x[c.vars[1]], c.kind == "IsEqualVar" ? IRT_EQ : IRT_LQ, x[c.vars[2]],
          boolvar(c.vars[0]));
    } else if (c.kind == "Or" || c.kind == "IsOr") {
      const int from = c.kind == "Or" ? 0 : 1;
      BoolVarArgs bs(n - from);
      for (int i = from; i < n; i++) bs[i - from] = boolvar(c.vars[i]);
      if (c.kind == "Or") rel(*this, BOT_OR, bs, 1);
      else rel(*this, BOT_OR, bs, boolvar(c.vars[0]));
    } else if (c.kind == "NegativeTable") {
      if (p.empty()) return;  // nothing forbidden
      TupleSet ts(n);
      for (size_t r = 0; r + n <= p.size(); r += n) {
        IntArgs t(n);
        for (int i = 0; i < n; i++) t[i] = p[r + i];
        ts.add(t);
      }
      ts.finalize();
      extensional(*this, distinct_copies(c.vars), ts, false);
    } else if (c.kind == "Element2D") {
      const int rows = p[0], cols = p[1];
      IntArgs m(rows * cols);
      for (int i = 0; i < rows * cols; i++) m[i] = p[2 + i];
      IntVarArgs v = distinct_copies(c.vars);
      element(*this, IntSharedArray(m), v[1], cols, v[0], rows, v[2]);
    } else if (c.kind == "LexLeq" || c.kind == "Inverse") {
      IntVarArgs v = distinct_copies(c.vars);
      const int h = n / 2;
      IntVarArgs a(h), b(h);
      for (int i = 0; i < h; i++) {
        a[i] = v[i];
        b[i] = v[h + i];
      }
      if (c.kind == "LexLeq") rel(*this, a, IRT_LQ, b);
      else channel(*this, a, b);
    } else if (c.kind == "Regular") {
      const int states = p[0], init = p[1], k = p[2];
      const int nt = (static_cast<int>(p.size()) - 3 - k) / 3;
      if (k == 0 || nt == 0) { fail(); return; }
      TupleSet tr(3);
      for (int t = 0; t < nt; t++) {
        IntArgs row(3);
        for (int i = 0; i < 3; i++) row[i] = p[3 + k + 3 * t + i];
        tr.add(row);
      }
      tr.finalize();
      IntArgs acc(k);
      for (int j = 0; j < k; j++) acc[j] = p[3 + j];
      IntVar q(*this, init, init);
      for (int i = 0; i < n; i++) {
        IntVar q2(*this, 0, states - 1);
        IntVarArgs row(3);
        row[0] = q;
        row[1] = x[c.vars[i]];
        row[2] = q2;
        extensional(*this, row, tr);
        q = q2;
      }
      dom(*this, q, IntSet(acc));
    } else if (c.kind == "BinPacking") {
      const int items = static_cast<int>(p.size()), m = n - items;
      IntVarArgs v = distinct_copies(c.vars);
      IntVarArgs it(items), loads(m);
      IntArgs sz(items);
      for (int i = 0; i < items; i++) {
        it[i] = v[i];
        sz[i] = p[i];
      }
      for (int b = 0; b < m; b++) loads[b] = v[items + b];
      binpacking(*this, loads, it, sz);
    } else {
      throw ParseError{"unsupported constraint " + c.kind};
    }
  }
};

class Limit : public Search::Stop {
 public:
  const Interrupt& irq;
  long long node_limit;
  bool time_fired = false;
  Limit(const Interrupt& i, long long n) : irq(i), node_limit(n) {}
  bool stop(const Search::Statistics& s, const Search::Options&) override {
    if (irq.time_up()) { time_fired = true; return true; }
    if (irq.cancelled()) return true;
    return node_limit >= 0 && static_cast<long long>(s.node) >= node_limit;
  }
};

char* dup(const std::string& s) {
  char* r = static_cast<char*>(std::malloc(s.size() + 1));
  if (r) std::memcpy(r, s.c_str(), s.size() + 1);
  return r;
}

std::string line(const char* status, unsigned long long nodes, unsigned long long fails,
                 unsigned long long sols, bool completed) {
  std::ostringstream o;
  o << "R " << status << ' ' << nodes << ' ' << fails << ' ' << sols << ' ' << (completed ? 1 : 0) << '\n';
  return o.str();
}

template <template <class> class Engine>
std::string run(Model* root, const Spec& spec, const Interrupt& irq, long long node_limit, long long max_solutions) {
  Limit lim(irq, node_limit);  // not owned by the engine
  Search::Options o;
  o.stop = &lim;
  o.threads = 1;
  std::vector<std::vector<int>> sols;
  unsigned long long found = 0;
  bool cut = false;
  Search::Statistics st;
  bool stopped;
  {
    Engine<Model> e(root, o);
    while (true) {
      std::unique_ptr<Model> s(e.next());
      if (!s) break;
      std::vector<int> v(spec.dom.size());
      for (int i = 0; i < s->x.size(); i++) v[static_cast<size_t>(i)] = s->x[i].val();
      if (spec.obj >= 0) sols.clear();
      sols.push_back(v);
      found++;
      if (spec.obj < 0 && max_solutions > 0 && static_cast<long long>(sols.size()) >= max_solutions) {
        cut = true;
        break;
      }
    }
    st = e.statistics();
    stopped = e.stopped();
  }
  const bool completed = !stopped && !cut;
  const char* status = !sols.empty() ? "SAT" : completed ? "UNSAT" : lim.time_fired ? "TIMEOUT" : "UNKNOWN";
  std::ostringstream o2;
  o2 << line(status, st.node, st.fail, found, completed);
  for (const auto& v : sols) {
    o2 << 'S';
    for (int a : v) o2 << ' ' << a;
    o2 << '\n';
  }
  return o2.str();
}

}  // namespace

extern "C" {

/// Solve `model` (textproto format). Limits < 0 mean none; `max_solutions`
/// <= 0 means all (or optimise to the end). `cancel1` / `cancel2` point to
/// one-byte flags (Rust `AtomicBool`s; either may be NULL) that stop the solve
/// when non-zero. Returns a malloc'd result string (free it with `cpg_free`),
/// never NULL unless out of memory. Never throws.
char* cpg_solve(const char* model, long long time_ms, long long node_limit, long long max_solutions,
                const unsigned char* cancel1, const unsigned char* cancel2) {
  const Interrupt irq{std::chrono::steady_clock::now(), time_ms, cancel1, cancel2};
  try {
    Spec spec = parse(model);
    std::unique_ptr<Model> m(new Model(spec, irq));
    if (m->status() == SS_FAILED) return dup(line("UNSAT", 0, 0, 0, true));
    std::string r = spec.obj >= 0 ? run<BAB>(m.get(), spec, irq, node_limit, max_solutions)
                                  : run<DFS>(m.get(), spec, irq, node_limit, max_solutions);
    return dup(r);
  } catch (const Interrupted&) {
    return dup(line(irq.time_up() ? "TIMEOUT" : "UNKNOWN", 0, 0, 0, false));
  } catch (const Gecode::Int::OutOfLimits& e) {
    return dup(std::string("I ") + e.what());
  } catch (const Gecode::Exception& e) {
    return dup(std::string("E ") + e.what());
  } catch (const ParseError& e) {
    return dup("E " + e.msg);
  } catch (const std::exception& e) {
    return dup(std::string("E ") + e.what());
  } catch (...) {
    return dup("E unknown C++ exception");
  }
}

void cpg_free(char* s) { std::free(s); }

/// The Gecode version the shim was compiled against.
const char* cpg_version(void) { return GECODE_VERSION; }

}  // extern "C"
