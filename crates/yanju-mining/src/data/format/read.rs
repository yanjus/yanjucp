// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

use super::{Dataset, Format};
use crate::data::{
    check_item, EventSequence, LabeledBinaryDb, SequenceDb, TransactionDb, Vocabulary, MAX_ITEM_ID,
};
use crate::MiningError;
use std::collections::BTreeMap;
use std::str::FromStr;

fn perr(f: Format, line: usize, msg: impl Into<String>) -> MiningError {
    MiningError::Parse {
        format: f.name(),
        line,
        msg: msg.into(),
    }
}

fn num<T: FromStr>(f: Format, line: usize, tok: &str, what: &str) -> Result<T, MiningError> {
    tok.parse()
        .map_err(|_| perr(f, line, format!("invalid {what} {tok:?}")))
}

fn item(f: Format, line: usize, tok: &str) -> Result<u32, MiningError> {
    let i: u32 = num(f, line, tok, "item")?;
    check_item(i).map_err(|e| perr(f, line, e.to_string()))?;
    Ok(i)
}

/// Wrap constructor errors (already validated tokens, so mostly shape checks).
fn ctor<T>(f: Format, r: Result<T, MiningError>) -> Result<T, MiningError> {
    r.map_err(|e| match e {
        MiningError::InvalidParameter(m) => perr(f, 0, m),
        e => e,
    })
}

/// Non-blank lines with their 1-based numbers.
fn data_lines(lines: &[String], skip: usize) -> impl Iterator<Item = (usize, &str)> {
    lines
        .iter()
        .enumerate()
        .skip(skip)
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| (i + 1, l.trim()))
}

pub(super) fn read_lines(f: Format, lines: &[String]) -> Result<Dataset, MiningError> {
    Ok(match f {
        Format::Tdb | Format::TdbWithLabel => Dataset::Transactions(read_tdb(f, lines)?),
        Format::Spade | Format::BSpade => Dataset::Sequences(read_spade(f, lines)?),
        Format::Spmf | Format::SpmfWithHeader | Format::SpmfWithTime => {
            Dataset::Sequences(read_spmf(f, lines)?)
        }
        Format::LongSequence | Format::LongSequenceTime | Format::ProteinLongSequence => {
            Dataset::Events(read_events(f, lines)?)
        }
        Format::Sparse | Format::BinaryPre | Format::BinaryPost => {
            Dataset::Labeled(read_labeled(f, lines)?)
        }
    })
}

fn read_tdb(f: Format, lines: &[String]) -> Result<TransactionDb, MiningError> {
    let labeled = f == Format::TdbWithLabel;
    let (mut raw, mut labels) = (Vec::new(), Vec::new());
    for (ln, l) in data_lines(lines, 0) {
        let mut toks: Vec<&str> = l.split_whitespace().collect();
        if labeled {
            let t = toks.pop().unwrap_or_default();
            labels.push(num::<i32>(f, ln, t, "label")?);
        }
        raw.push(
            toks.iter()
                .map(|t| item(f, ln, t))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    let db = ctor(f, TransactionDb::new(raw))?;
    if labeled {
        ctor(f, db.with_labels(labels))
    } else {
        Ok(db)
    }
}

fn read_spade(f: Format, lines: &[String]) -> Result<SequenceDb, MiningError> {
    let b = f == Format::BSpade;
    let mut vocab = Vocabulary::identity();
    if b {
        let header = lines
            .get(1)
            .ok_or_else(|| perr(f, lines.len() + 1, "missing 2-line header"))?;
        let inner = header.trim().trim_start_matches('[').trim_end_matches(']');
        vocab = Vocabulary::from_names(inner.split(',').map(|s| s.trim().to_string()).collect());
    }
    let mut by_sid: BTreeMap<u32, (Vec<u32>, Vec<u64>)> = BTreeMap::new();
    let mut n_rows = 0usize;
    for (ln, l) in data_lines(lines, if b { 2 } else { 0 }) {
        let toks: Vec<&str> = l.split_whitespace().collect();
        if toks.len() < 4 {
            return Err(perr(f, ln, "expected `sid time size item`"));
        }
        let sid: u32 = num(f, ln, toks[0], "sequence id")?;
        let time: u64 = num(f, ln, toks[1], "time")?;
        let _size: u32 = num(f, ln, toks[2], "size")?;
        let it = item(f, ln, toks[3])?;
        if sid == 0 {
            return Err(perr(f, ln, "sequence ids start at 1"));
        }
        n_rows += 1;
        let e = by_sid.entry(sid).or_default();
        e.0.push(it);
        e.1.push(time);
        if sid as usize > n_rows + 1_000_000 {
            return Err(perr(
                f,
                ln,
                format!("sequence id {sid} is unreasonably large"),
            ));
        }
    }
    let max_sid = by_sid.keys().next_back().copied().unwrap_or(0);
    let (mut seqs, mut times) = (Vec::new(), Vec::new());
    for sid in 1..=max_sid {
        let (s, t) = by_sid.remove(&sid).unwrap_or_default();
        seqs.push(s);
        times.push(t);
    }
    Ok(ctor(f, SequenceDb::new(seqs, Some(times)))?.with_vocabulary(vocab))
}

/// One SPMF line: elements separated by `-1`, terminated by `-2`. An element is
/// `item` or `<time> item` (also `time item`).
fn parse_spmf_line(f: Format, ln: usize, l: &str) -> Result<(Vec<u32>, Vec<u64>), MiningError> {
    let timed_ok = f != Format::Spmf;
    let (mut items, mut times) = (Vec::new(), Vec::new());
    let mut cur: Vec<u64> = Vec::new();
    let mut flush = |cur: &mut Vec<u64>| -> Result<(), MiningError> {
        match (cur.len(), timed_ok) {
            (0, _) => {}
            (1, _) => items.push(cur[0]),
            (2, true) => {
                times.push(cur[0]);
                items.push(cur[1]);
            }
            _ => {
                return Err(perr(
                    f,
                    ln,
                    "sequence elements must hold a single item (optionally `<time> item`)",
                ))
            }
        }
        cur.clear();
        Ok(())
    };
    for tok in l.split_whitespace() {
        match tok {
            "-1" => flush(&mut cur)?,
            "-2" => break,
            _ => {
                let t = tok.trim_start_matches('<').trim_end_matches('>');
                if !t.is_empty() {
                    cur.push(num(f, ln, t, "number")?);
                }
            }
        }
    }
    flush(&mut cur)?;
    let items = items
        .into_iter()
        .map(|i| {
            u32::try_from(i)
                .ok()
                .filter(|&i| (1..=MAX_ITEM_ID).contains(&i))
                .ok_or_else(|| perr(f, ln, format!("invalid item {i}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !times.is_empty() && times.len() != items.len() {
        return Err(perr(f, ln, "timestamps given for only some elements"));
    }
    Ok((items, times))
}

fn read_spmf(f: Format, lines: &[String]) -> Result<SequenceDb, MiningError> {
    let header = f == Format::SpmfWithHeader;
    // Kept sparse: a header may name ids far beyond the items used.
    let mut names: BTreeMap<usize, String> = BTreeMap::new();
    let (mut seqs, mut times) = (Vec::new(), Vec::new());
    let mut timed: Option<bool> = None;
    for (ln, l) in data_lines(lines, 0) {
        if header && l.starts_with('@') {
            // `@ITEM=id=name` or `@ ITEM=id=name`; other `@` lines are comments.
            let body = l[1..].trim_start();
            if let Some(rest) = body.strip_prefix("ITEM=") {
                let mut p = rest.splitn(2, '=');
                let id: i64 = num(f, ln, p.next().unwrap_or_default(), "item id")?;
                let name = p.next().unwrap_or_default();
                if (0..=MAX_ITEM_ID as i64).contains(&id) {
                    names.insert(id as usize, name.to_string());
                }
            }
            continue;
        }
        let (s, t) = parse_spmf_line(f, ln, l)?;
        let is_timed = !t.is_empty();
        if !s.is_empty() && *timed.get_or_insert(is_timed) != is_timed {
            return Err(perr(f, ln, "mix of timed and untimed sequences"));
        }
        seqs.push(s);
        times.push(t);
    }
    let times = (timed == Some(true)).then_some(times);
    let mut db = ctor(f, SequenceDb::new(seqs, times))?;
    if !names.is_empty() {
        // Names only for the ids of the database (unnamed ids: their number).
        let dense: Vec<String> = (0..db.n_items())
            .map(|i| match names.get(&i) {
                Some(n) => n.clone(),
                None if i == 0 => "eps.".to_string(),
                None => i.to_string(),
            })
            .collect();
        db = db.with_vocabulary(Vocabulary::from_names(dense));
    }
    Ok(db)
}

fn read_events(f: Format, lines: &[String]) -> Result<EventSequence, MiningError> {
    let (mut items, mut times) = (Vec::new(), Vec::new());
    let mut vocab = Vocabulary::identity();
    match f {
        Format::LongSequence => {
            for (ln, l) in data_lines(lines, 0) {
                for t in l.split_whitespace() {
                    items.push(item(f, ln, t)?);
                }
            }
        }
        Format::LongSequenceTime => {
            for (ln, l) in data_lines(lines, 0) {
                let toks: Vec<&str> = l.split_whitespace().collect();
                if toks.len() < 2 {
                    return Err(perr(f, ln, "expected `item time`"));
                }
                items.push(item(f, ln, toks[0])?);
                times.push(num::<u64>(f, ln, toks[1], "time")?);
            }
        }
        _ => {
            for (ln, l) in data_lines(lines, 0) {
                if l.starts_with('>') {
                    continue; // FASTA record header
                }
                for c in l.chars().filter(|c| !c.is_whitespace()) {
                    if !c.is_ascii_alphabetic() {
                        return Err(perr(f, ln, format!("unexpected character {c:?}")));
                    }
                    items.push((c.to_ascii_uppercase() as u8 - b'A') as u32 + 1);
                }
            }
            let mut names = vec!["eps.".to_string()];
            names.extend(('A'..='Z').map(|c| c.to_string()));
            vocab = Vocabulary::from_names(names);
        }
    }
    let times = (f == Format::LongSequenceTime).then_some(times);
    if let Some(t) = &times {
        if let Some(k) = t.windows(2).position(|w| w[0] > w[1]) {
            let ln = data_lines(lines, 0).nth(k + 1).map_or(0, |(n, _)| n);
            return Err(perr(f, ln, "timestamps must be non-decreasing"));
        }
    }
    Ok(ctor(f, EventSequence::new(items, times))?.with_vocabulary(vocab))
}

fn label01(f: Format, ln: usize, tok: &str) -> Result<u8, MiningError> {
    match tok {
        "0" => Ok(0),
        "1" => Ok(1),
        _ => Err(perr(
            f,
            ln,
            format!("class label must be 0 or 1, got {tok:?}"),
        )),
    }
}

fn flags(f: Format, ln: usize, toks: &[&str], first_item: u32) -> Result<Vec<u32>, MiningError> {
    let mut out = Vec::new();
    for (k, t) in toks.iter().enumerate() {
        match *t {
            "0" => {}
            "1" => out.push(first_item + k as u32),
            _ => return Err(perr(f, ln, format!("expected 0 or 1, got {t:?}"))),
        }
    }
    Ok(out)
}

fn read_labeled(f: Format, lines: &[String]) -> Result<LabeledBinaryDb, MiningError> {
    let (mut rows, mut labels) = (Vec::new(), Vec::new());
    let mut width: Option<usize> = None;
    let mut check_width = |ln: usize, w: usize| match width {
        Some(x) if x != w => Err(perr(
            f,
            ln,
            format!("expected {x} feature columns, got {w}"),
        )),
        _ => {
            width = Some(w);
            Ok(())
        }
    };
    let skip = if f == Format::BinaryPost { 1 } else { 0 };
    if f == Format::BinaryPost {
        if let Some((ln, h)) = data_lines(lines, 0).next() {
            if ln == 1 {
                check_width(1, h.split(';').count().saturating_sub(1))?;
            }
        }
    }
    for (ln, l) in data_lines(lines, skip) {
        match f {
            Format::Sparse => {
                let mut toks: Vec<&str> = l.split_whitespace().collect();
                labels.push(label01(f, ln, toks.pop().unwrap_or_default())?);
                let mut r = Vec::new();
                for t in toks {
                    r.push(
                        num::<u32>(f, ln, t, "feature")?
                            .checked_add(1)
                            .ok_or_else(|| perr(f, ln, "feature id overflow"))?,
                    );
                }
                rows.push(r);
            }
            Format::BinaryPre => {
                let toks: Vec<&str> = l.split_whitespace().collect();
                labels.push(label01(f, ln, toks[0])?);
                check_width(ln, toks.len() - 1)?;
                rows.push(flags(f, ln, &toks[1..], 1)?);
            }
            _ => {
                let toks: Vec<&str> = l.split(';').map(str::trim).collect();
                labels.push(label01(f, ln, toks[toks.len() - 1])?);
                check_width(ln, toks.len() - 1)?;
                rows.push(flags(f, ln, &toks[..toks.len() - 1], 1)?);
            }
        }
    }
    let declared = width.map(|w| w + 1);
    for r in &rows {
        for &i in r {
            check_item(i).map_err(|e| perr(f, 0, e.to_string()))?;
        }
    }
    ctor(f, LabeledBinaryDb::new(rows, labels, declared))
}
