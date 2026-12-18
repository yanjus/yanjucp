// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

use super::{Dataset, Format};
use crate::data::{EventSequence, LabeledBinaryDb, SequenceDb, TransactionDb};
use crate::MiningError;
use std::io::Write;

fn bad(msg: impl Into<String>) -> MiningError {
    MiningError::InvalidParameter(msg.into())
}

pub(super) fn write(f: Format, ds: &Dataset, w: &mut impl Write) -> Result<(), MiningError> {
    match (f, ds) {
        (Format::Tdb | Format::TdbWithLabel, Dataset::Transactions(db)) => {
            write_tdb(f == Format::TdbWithLabel, db, w)
        }
        (Format::Spade | Format::BSpade, Dataset::Sequences(db)) => {
            write_spade(f == Format::BSpade, db, w)
        }
        (Format::Spmf | Format::SpmfWithHeader | Format::SpmfWithTime, Dataset::Sequences(db)) => {
            write_spmf(f, db, w)
        }
        (
            Format::LongSequence | Format::LongSequenceTime | Format::ProteinLongSequence,
            Dataset::Events(ev),
        ) => write_events(f, ev, w),
        (Format::Sparse | Format::BinaryPre | Format::BinaryPost, Dataset::Labeled(db)) => {
            write_labeled(f, db, w)
        }
        _ => Err(bad(format!(
            "format {} cannot write a {:?} dataset",
            f.name(),
            ds.kind()
        ))),
    }
}

fn join<T: ToString>(xs: impl IntoIterator<Item = T>, sep: &str) -> String {
    xs.into_iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(sep)
}

fn write_tdb(labeled: bool, db: &TransactionDb, w: &mut impl Write) -> Result<(), MiningError> {
    let labels = match (labeled, db.labels()) {
        (true, None) => return Err(bad("TdbWithLabel needs labels")),
        (true, Some(l)) => Some(l),
        _ => None,
    };
    for (tid, t) in db.transactions().iter().enumerate() {
        let mut line = join(t.iter(), " ");
        if let Some(l) = labels {
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(&l[tid].to_string());
        }
        writeln!(w, "{line}")?;
    }
    Ok(())
}

fn times_of(db: &SequenceDb, sid: usize) -> Vec<u64> {
    db.time(sid).map_or_else(
        || (1..=db.sequences()[sid].len() as u64).collect(),
        <[u64]>::to_vec,
    )
}

fn write_spade(b: bool, db: &SequenceDb, w: &mut impl Write) -> Result<(), MiningError> {
    let sup = db.item_supports();
    if b {
        writeln!(
            w,
            "{} {} {}",
            db.n_seqs(),
            db.len_seq_max(),
            db.n_items() - 1
        )?;
        let names = (0..db.n_items() as u32).map(|i| db.vocabulary().name(i).into_owned());
        writeln!(w, "[{}]", join(names, ", "))?;
    }
    for (sid, s) in db.sequences().iter().enumerate() {
        let times = times_of(db, sid);
        for (j, &i) in s.iter().enumerate() {
            if b {
                writeln!(w, "{} {} 1 {} {}", sid + 1, times[j], i, sup[i as usize])?;
            } else {
                writeln!(w, "{} {} 1 {}", sid + 1, times[j], i)?;
            }
        }
    }
    Ok(())
}

fn write_spmf(f: Format, db: &SequenceDb, w: &mut impl Write) -> Result<(), MiningError> {
    if f == Format::SpmfWithHeader {
        writeln!(w, "@CONVERTED_FROM_TEXT")?;
        for i in 1..db.n_items() as u32 {
            writeln!(w, "@ITEM={}={}", i, db.vocabulary().name(i))?;
        }
        writeln!(w, "@ITEM=-1=|")?;
    }
    let timed = f != Format::Spmf && db.has_times();
    for (sid, s) in db.sequences().iter().enumerate() {
        let t = db.time(sid).unwrap_or_default();
        let mut line = String::new();
        for (j, i) in s.iter().enumerate() {
            if timed {
                line.push_str(&format!("<{}> ", t[j]));
            }
            line.push_str(&format!("{i} -1 "));
        }
        line.push_str("-2");
        writeln!(w, "{line}")?;
    }
    Ok(())
}

fn write_events(f: Format, ev: &EventSequence, w: &mut impl Write) -> Result<(), MiningError> {
    match f {
        Format::LongSequence => writeln!(w, "{}", join(ev.items(), " "))?,
        Format::LongSequenceTime => {
            for (i, t) in ev.items().iter().zip(ev.times_or_positions()) {
                writeln!(w, "{i} {t}")?;
            }
        }
        _ => {
            let letters = ev
                .items()
                .iter()
                .map(|&i| match i {
                    1..=26 => Ok((b'A' + (i - 1) as u8) as char),
                    _ => Err(bad(format!("item {i} has no protein letter (1..=26)"))),
                })
                .collect::<Result<Vec<char>, _>>()?;
            writeln!(w, ">sequence")?;
            for chunk in letters.chunks(60) {
                writeln!(w, "{}", chunk.iter().collect::<String>())?;
            }
        }
    }
    Ok(())
}

fn write_labeled(f: Format, db: &LabeledBinaryDb, w: &mut impl Write) -> Result<(), MiningError> {
    let nf = db.n_features();
    if f == Format::BinaryPost {
        let names = (0..nf)
            .map(|i| format!("Feat_{i}"))
            .chain(["target".to_string()]);
        writeln!(w, "{}", join(names, ";"))?;
    }
    for (r, &l) in db.rows().iter().zip(db.labels()) {
        if f == Format::Sparse {
            let feats = join(r.iter().map(|&i| i - 1), " ");
            writeln!(
                w,
                "{}{l}",
                if feats.is_empty() {
                    String::new()
                } else {
                    feats + " "
                }
            )?;
            continue;
        }
        let mut cols = vec![0u8; nf];
        for &i in r.iter() {
            cols[i as usize - 1] = 1;
        }
        if f == Format::BinaryPre {
            writeln!(w, "{}", join(std::iter::once(l).chain(cols), " "))?;
        } else {
            writeln!(
                w,
                "{}",
                join(cols.into_iter().chain(std::iter::once(l)), ";")
            )?;
        }
    }
    Ok(())
}
