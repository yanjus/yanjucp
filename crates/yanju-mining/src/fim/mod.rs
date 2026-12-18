// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Frequent itemset mining globals (port of OscaR-ML `pm.Constraints.fim`).
//!
//! An itemset is modelled by one 0/1 variable per item id of a
//! [`TransactionDb`](crate::data::TransactionDb): `items[i] = 1` iff item
//! `i` is in the itemset. Tables are indexed directly by item id, so
//! `items.len() == db.n_items()` and `items[0]` is the variable of epsilon
//! (item 0), which the propagators ignore and the posting helpers fix to 0.
//!
//! Itemset mining as constraint programming: T. Guns, S. Nijssen,
//! L. De Raedt, "Itemset mining: a constraint programming perspective",
//! Artificial Intelligence 175(12–13), 2011,
//! <https://doi.org/10.1016/j.artint.2011.05.002>. The globals are from the
//! author's paper: P. Schaus, J. O. R. Aoga, T. Guns, "CoverSize: a global
//! constraint for frequency-based itemset mining", CP 2017,
//! <https://doi.org/10.1007/978-3-319-66158-2_34>, and the PhD thesis
//! J. O. R. Aoga, "Global constraints for mining sets and sequences",
//! UCLouvain, 2019, <http://hdl.handle.net/2078.1/218062> (`Zdc`: pp. 48–49).
//! Ported from OscaR-ML (<https://bitbucket.org/oscarlib/oscar>; J. Aoga and
//! P. Schaus).
//!
//! | Constraint | Meaning |
//! |---|---|
//! | [`Fim`] | support `>= minsup` |
//! | [`ClosedFim`] | support `>= minsup` and closed |
//! | [`CoverSize`] | `sup` (an int variable) = support |
//! | [`CoverClosure`] | `sup` = support and closed |
//! | [`Closure`] | closed (no frequency; MaxiCP `ClosedNv`, a baseline of [`pattern`](crate::pattern)) |
//! | [`Zdc`] | `score = floor(f(p, n))` for a zero-diagonal-convex score ([`ZdcFunction`]: [`InfGain`], [`Chi2`], [`Gini`], [`Fisher`], [`Scaled`]) |
//!
//! All of them keep the cover of the current itemset in a
//! [`ReversibleSparseBitSet`](yanju_propagators::bitset::ReversibleSparseBitSet)
//! and never allocate while propagating.
//!
//! Posting: [`post_fim`], [`post_closed_fim`], [`post_cover_size`],
//! [`post_cover_closure`], [`post_closure`], [`post_zdc`], or the [`ItemsetModel`] builder
//! that creates the item variables. OscaR's runners branch on the items in
//! [`support_order`] (ascending support), value 0 first.
//!
//! Differences from the Scala code (behaviour of the solutions is the same):
//! * `Fim` prunes on its first call and whenever the cover shrank; the
//!   first-call flag is reversible (OscaR prunes in `setup`). OscaR's unused
//!   `pruneOtherwise` is not ported.
//! * The closure tests use the early-stopping count
//!   ([`intersect_count_bounded`](yanju_propagators::bitset::ReversibleSparseBitSet::intersect_count_bounded))
//!   everywhere it is exact enough, including in `CoverSize` /
//!   `CoverClosure` (OscaR counts exactly there).
//! * `Zdc` rounds score bounds with `floor` (OscaR truncates with `toInt`,
//!   identical for the non-negative built-in scores) and skips NaN bounds;
//!   it rejects `n_pos == 0` or `n_neg == 0`.
//! * Epsilon (item 0) is never examined: OscaR creates a variable for it
//!   too, whose empty cover only matters for `minsup = 0`.

mod closed;
mod closure;
mod cover;
mod cover_closure;
mod cover_size;
mod frequent;
mod model;
mod zdc;

pub use closed::{ClosedFim, ClosedFimOptions};
pub use closure::Closure;
pub use cover_closure::CoverClosure;
pub use cover_size::CoverSize;
pub use frequent::Fim;
pub use model::{
    add_item_vars, itemset, post_association_rule_nv, post_association_rule_nv_xyz,
    post_closed_fim, post_closed_fim_with, post_closure, post_cover_closure, post_cover_size,
    post_fim, post_zdc, support_order, support_order_vars, ItemsetModel,
};
pub use zdc::{Chi2, Fisher, Gini, InfGain, Scaled, Zdc, ZdcFunction};
