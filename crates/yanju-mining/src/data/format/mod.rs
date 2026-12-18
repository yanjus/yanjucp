// YAnJu CP Solver (Yet ANother JUstified) - yanju-mining
// Copyright (c) 2026 John O. R. Aoga (johnaoga) <john.aoga@uclouvain.be>
// ICTEAM, UCLouvain
// Includes a port of OscaR-ML (https://bitbucket.org/oscarlib/oscar); see NOTICE.
// SPDX-License-Identifier: LGPL-2.1-or-later

//! OscaR file formats: readers, writers and detection.

mod read;
mod write;

use super::{EventSequence, LabeledBinaryDb, SequenceDb, TransactionDb};
use crate::MiningError;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// Every file format of OscaR-ML (pattern mining and classification trees).
/// Item ids are kept as written, except the tree formats (see [`Format::Sparse`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    /// FIMI transaction database: one transaction per line, `1 2 4`.
    Tdb,
    /// As `Tdb` with a trailing class label per line: `1 2 4 1`.
    TdbWithLabel,
    /// SPADE columns `sid time size item` (sids 1-based).
    Spade,
    /// SPADE with a 2-line header (counts, `[0, A, B]` item names) and a trailing support column.
    BSpade,
    /// SPMF sequences (<https://www.philippe-fournier-viger.com/spmf/>):
    /// `1 -1 2 -1 -2`.
    Spmf,
    /// SPMF with `@ITEM=id=name` header lines (elements may carry `<time>`).
    SpmfWithHeader,
    /// SPMF with `<time> item -1` elements.
    SpmfWithTime,
    /// One long sequence; all whitespace-separated items of all lines.
    LongSequence,
    /// One long timed sequence: `item time` per line.
    LongSequenceTime,
    /// FASTA-like protein letters mapped to `A=1 .. Z=26`.
    ProteinLongSequence,
    /// Tree format: 0-based feature ids then the 0/1 class (`0 3 1`); feature `f` becomes item `f + 1`.
    Sparse,
    /// Tree format (DL8): class then one 0/1 column per feature (`1 0 1 0`).
    BinaryPre,
    /// Tree format (BinOCT): `;`-separated CSV, header line, 0/1 columns then class.
    BinaryPost,
}

/// Which database type a [`Format`] produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatasetKind {
    Transactions,
    Sequences,
    Events,
    Labeled,
}

/// A parsed database of any kind.
#[derive(Clone, Debug, PartialEq)]
pub enum Dataset {
    Transactions(TransactionDb),
    Sequences(SequenceDb),
    Events(EventSequence),
    Labeled(LabeledBinaryDb),
}

macro_rules! into_kind {
    ($name:ident, $variant:ident, $ty:ty) => {
        pub fn $name(self) -> Result<$ty, MiningError> {
            match self {
                Dataset::$variant(d) => Ok(d),
                other => Err(MiningError::InvalidParameter(format!(
                    "expected a {} dataset, got {:?}",
                    stringify!($variant),
                    other.kind()
                ))),
            }
        }
    };
}

impl Dataset {
    pub fn kind(&self) -> DatasetKind {
        match self {
            Dataset::Transactions(_) => DatasetKind::Transactions,
            Dataset::Sequences(_) => DatasetKind::Sequences,
            Dataset::Events(_) => DatasetKind::Events,
            Dataset::Labeled(_) => DatasetKind::Labeled,
        }
    }
    into_kind!(into_transactions, Transactions, TransactionDb);
    into_kind!(into_sequences, Sequences, SequenceDb);
    into_kind!(into_events, Events, EventSequence);
    into_kind!(into_labeled, Labeled, LabeledBinaryDb);
}

impl Format {
    pub const ALL: [Format; 13] = [
        Format::Tdb,
        Format::TdbWithLabel,
        Format::Spade,
        Format::BSpade,
        Format::Spmf,
        Format::SpmfWithHeader,
        Format::SpmfWithTime,
        Format::LongSequence,
        Format::LongSequenceTime,
        Format::ProteinLongSequence,
        Format::Sparse,
        Format::BinaryPre,
        Format::BinaryPost,
    ];

    /// Name used in error messages.
    pub fn name(self) -> &'static str {
        match self {
            Format::Tdb => "Tdb",
            Format::TdbWithLabel => "TdbWithLabel",
            Format::Spade => "Spade",
            Format::BSpade => "BSpade",
            Format::Spmf => "Spmf",
            Format::SpmfWithHeader => "SpmfWithHeader",
            Format::SpmfWithTime => "SpmfWithTime",
            Format::LongSequence => "LongSequence",
            Format::LongSequenceTime => "LongSequenceTime",
            Format::ProteinLongSequence => "ProteinLongSequence",
            Format::Sparse => "Sparse",
            Format::BinaryPre => "BinaryPre",
            Format::BinaryPost => "BinaryPost",
        }
    }

    /// File extension (with dot) used by OscaR for this format.
    pub fn extension(self) -> &'static str {
        match self {
            Format::Spade => ".sp",
            Format::BSpade => ".b",
            Format::Spmf | Format::SpmfWithHeader | Format::SpmfWithTime => ".spmf",
            Format::ProteinLongSequence => ".fasta",
            Format::BinaryPost => ".csv",
            _ => ".txt",
        }
    }

    pub fn kind(self) -> DatasetKind {
        match self {
            Format::Tdb | Format::TdbWithLabel => DatasetKind::Transactions,
            Format::Spade
            | Format::BSpade
            | Format::Spmf
            | Format::SpmfWithHeader
            | Format::SpmfWithTime => DatasetKind::Sequences,
            Format::LongSequence | Format::LongSequenceTime | Format::ProteinLongSequence => {
                DatasetKind::Events
            }
            Format::Sparse | Format::BinaryPre | Format::BinaryPost => DatasetKind::Labeled,
        }
    }

    /// Parse from any reader. Blank lines, trailing whitespace and CRLF are tolerated.
    pub fn read(self, r: impl BufRead) -> Result<Dataset, MiningError> {
        let lines = r.lines().collect::<Result<Vec<_>, _>>()?;
        read::read_lines(self, &lines)
    }

    pub fn read_str(self, s: &str) -> Result<Dataset, MiningError> {
        let lines: Vec<String> = s.lines().map(str::to_string).collect();
        read::read_lines(self, &lines)
    }

    pub fn read_path(self, path: impl AsRef<Path>) -> Result<Dataset, MiningError> {
        self.read(BufReader::new(File::open(path)?))
    }

    /// Write `ds` in this format (errors if the dataset kind or content does not fit).
    pub fn write(self, ds: &Dataset, w: &mut impl Write) -> Result<(), MiningError> {
        write::write(self, ds, w)
    }

    pub fn write_string(self, ds: &Dataset) -> Result<String, MiningError> {
        let mut buf = Vec::new();
        self.write(ds, &mut buf)?;
        String::from_utf8(buf).map_err(|e| MiningError::InvalidParameter(e.to_string()))
    }

    pub fn write_path(self, ds: &Dataset, path: impl AsRef<Path>) -> Result<(), MiningError> {
        let mut w = BufWriter::new(File::create(path)?);
        self.write(ds, &mut w)?;
        w.flush()?;
        Ok(())
    }

    /// Guess the format from the extension and the first lines of the file.
    ///
    /// Detectable: `.sp` Spade, `.b` BSpade, `.fasta/.fa/.faa` or letter-only
    /// content ProteinLongSequence, `.csv` / `;`-separated BinaryPost,
    /// `-1`/`-2` content or `.spmf` Spmf / SpmfWithHeader (`@` lines) /
    /// SpmfWithTime (`<t>`), and purely numeric content as Tdb (`.tdb`/`.fimi`
    /// always; for other extensions unless every line has exactly two numbers,
    /// which is ambiguous with LongSequenceTime). TdbWithLabel, LongSequence,
    /// Sparse and BinaryPre are indistinguishable from Tdb and never detected.
    pub fn detect(path: &Path, first_lines: &[&str]) -> Result<Format, MiningError> {
        let unknown = || MiningError::UnknownFormat(path.display().to_string());
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let lines: Vec<&str> = first_lines
            .iter()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect();
        let spmf_kind = |lines: &[&str]| {
            if lines.iter().any(|l| l.starts_with('@')) {
                Format::SpmfWithHeader
            } else if lines.iter().any(|l| l.contains('<')) {
                Format::SpmfWithTime
            } else {
                Format::Spmf
            }
        };
        match ext.as_str() {
            "sp" => return Ok(Format::Spade),
            "b" => return Ok(Format::BSpade),
            "fasta" | "fa" | "faa" => return Ok(Format::ProteinLongSequence),
            "spmf" => return Ok(spmf_kind(&lines)),
            "csv" => {
                return if lines.first().is_some_and(|l| l.contains(';')) {
                    Ok(Format::BinaryPost)
                } else {
                    Err(unknown())
                }
            }
            _ => {}
        }
        if lines.is_empty() {
            return Err(unknown());
        }
        let has = |t: &str| lines.iter().any(|l| l.split_whitespace().any(|x| x == t));
        if has("-1") || has("-2") {
            return Ok(spmf_kind(&lines));
        }
        let body: Vec<&&str> = lines.iter().filter(|l| !l.starts_with('>')).collect();
        if lines[0].starts_with('>')
            || (!body.is_empty()
                && body
                    .iter()
                    .all(|l| l.chars().all(|c| c.is_ascii_alphabetic())))
        {
            return Ok(Format::ProteinLongSequence);
        }
        if lines.iter().all(|l| l.contains(';')) {
            return Ok(Format::BinaryPost);
        }
        let numeric = lines
            .iter()
            .all(|l| l.split_whitespace().all(|t| t.parse::<u64>().is_ok()));
        let all_pairs = lines.iter().all(|l| l.split_whitespace().count() == 2);
        match (numeric, ext.as_str()) {
            (false, _) => Err(unknown()),
            (true, "tdb" | "fimi") => Ok(Format::Tdb),
            (true, _) if all_pairs => Err(unknown()),
            (true, _) => Ok(Format::Tdb),
        }
    }

    /// [`detect`](Self::detect) reading the first 20 lines of `path`.
    pub fn detect_path(path: impl AsRef<Path>) -> Result<Format, MiningError> {
        let path = path.as_ref();
        let lines: Vec<String> = BufReader::new(File::open(path)?)
            .lines()
            .take(20)
            .collect::<Result<_, _>>()?;
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        Self::detect(path, &refs)
    }
}
