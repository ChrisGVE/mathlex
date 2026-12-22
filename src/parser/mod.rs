//! Parser module for mathlex.
//!
//! This module provides tokenization and parsing capabilities for both
//! plain text and LaTeX mathematical expressions.
//!
//! # Modules
//!
//! - [`tokenizer`]: Plain text tokenizer that converts input into tokens
//! - [`latex_tokenizer`]: LaTeX tokenizer that converts LaTeX input into tokens
//! - [`text`]: Plain text expression parser
//! - [`latex`]: LaTeX expression parser

pub(crate) mod function_names;
pub mod latex;
pub mod latex_tokenizer;
pub mod text;
pub mod tokenizer;

use crate::ast::MathConstant;

// Re-export key types
pub use latex::{parse_latex, parse_latex_equation_system, parse_latex_lenient};
pub use latex_tokenizer::{tokenize_latex, LatexToken};
pub use text::{
    parse, parse_equation_system, parse_lenient, parse_lenient_with_config, parse_with_config,
};
pub use tokenizer::tokenize;

/// A spanned token - combines a token with its source location.
///
/// This type alias is used throughout the parser to track where tokens
/// originated in the source text for error reporting.
pub type Spanned<T> = (T, crate::error::Span);

/// Reads a word that spells infinity or NaN, ignoring case.
///
/// Programming languages disagree on the case (`inf`, `Inf`, `Infinity`,
/// `NaN`, `NAN`), so both parsers accept all of them.
fn non_finite_constant(word: &str) -> Option<MathConstant> {
    if word.eq_ignore_ascii_case("inf") || word.eq_ignore_ascii_case("infinity") {
        Some(MathConstant::Infinity)
    } else if word.eq_ignore_ascii_case("nan") {
        Some(MathConstant::NaN)
    } else {
        None
    }
}
