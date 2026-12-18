// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! Mine a pattern file from the command line.
//!
//! ```text
//! cargo run -p yanju-mining --release --example mine -- \
//!     fim|closed|spm|fem <file> --minsup 0.4 [--format spmf] [--max-len 5] [--limit N] [--time-limit SECS]
//! ```
//!
//! `--minsup` below 1 is a fraction, otherwise an absolute count. `--format`
//! is a `Format` name as printed in error messages (e.g. `tdb`, `spmf`,
//! `spade`, `long-sequence`); by default it is detected from the file.

use std::time::Duration;
use yanju_mining::api::{
    mine_file_as, EpisodeConfig, FimConfig, MiningResult, SpmConfig, Support, Task,
};
use yanju_mining::data::{Format, Vocabulary};

fn usage() -> ! {
    eprintln!(
        "usage: mine fim|closed|spm|fem <file> --minsup X [--format F] [--max-len N] [--limit N] [--time-limit SECS]"
    );
    std::process::exit(2)
}

fn parse_format(name: &str) -> Format {
    let norm = |s: &str| s.to_ascii_lowercase().replace(['-', '_', ' '], "");
    Format::ALL
        .into_iter()
        .find(|f| norm(f.name()) == norm(name))
        .unwrap_or_else(|| {
            let all: Vec<_> = Format::ALL.iter().map(|f| f.name()).collect();
            eprintln!("unknown format {name}; known: {}", all.join(", "));
            std::process::exit(2)
        })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(task), Some(file)) = (args.next(), args.next()) else {
        usage()
    };
    let (mut minsup, mut format, mut max_len, mut limit, mut secs) = (0.5, None, None, None, None);
    while let Some(flag) = args.next() {
        let Some(val) = args.next() else { usage() };
        let num = |v: &str| v.parse::<f64>().unwrap_or_else(|_| usage());
        match flag.as_str() {
            "--minsup" => minsup = num(&val),
            "--format" => format = Some(parse_format(&val)),
            "--max-len" => max_len = Some(num(&val) as usize),
            "--limit" => limit = Some(num(&val) as usize),
            "--time-limit" => {
                secs = Some(Duration::try_from_secs_f64(num(&val)).unwrap_or_else(|_| usage()))
            }
            _ => usage(),
        }
    }
    let sup = if minsup < 1.0 {
        Support::Relative(minsup)
    } else {
        Support::Absolute(minsup as usize)
    };
    let task = match task.as_str() {
        "fim" | "closed" => Task::Fim(FimConfig {
            minsup: sup,
            closed: task == "closed",
            max_len,
            max_patterns: limit,
            time_limit: secs,
            ..FimConfig::default()
        }),
        "spm" => Task::Spm(SpmConfig {
            minsup: sup,
            max_len,
            max_patterns: limit,
            time_limit: secs,
            ..SpmConfig::default()
        }),
        "fem" => Task::Fem(EpisodeConfig {
            minsup: sup,
            max_len: max_len.unwrap_or(5),
            max_patterns: limit,
            time_limit: secs,
            ..EpisodeConfig::default()
        }),
        _ => usage(),
    };
    match mine_file_as(&file, format, task) {
        Ok((r, vocab)) => print_result(&r, &vocab),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1)
        }
    }
}

fn print_result(r: &MiningResult, vocab: &Vocabulary) {
    for p in &r.patterns {
        println!("{}", p.display(vocab));
    }
    let s = &r.stats;
    eprintln!(
        "{} patterns, {} nodes, {} failures, {:.3}s{}{}",
        r.patterns.len(),
        s.nodes,
        s.failures,
        s.time.as_secs_f64(),
        if s.timed_out { " (TIMED OUT)" } else { "" },
        if s.truncated { " (TRUNCATED)" } else { "" },
    );
}
