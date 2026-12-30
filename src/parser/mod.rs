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

pub mod latex;
pub mod latex_tokenizer;
pub mod text;
pub mod tokenizer;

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

/// Match complete non-finite names in both plain text and braced LaTeX words.
fn non_finite_constant(word: &str) -> Option<crate::ast::MathConstant> {
    use crate::ast::MathConstant;

    if word.eq_ignore_ascii_case("inf") || word.eq_ignore_ascii_case("infinity") {
        Some(MathConstant::Infinity)
    } else if word.eq_ignore_ascii_case("nan") {
        Some(MathConstant::NaN)
    } else {
        None
    }
}

/// Validates that all rows of a matrix have the same number of columns.
///
/// Shared by the LaTeX matrix environments and the plain-text bracket literals.
fn validate_matrix_rows(
    rows: &[Vec<crate::ast::Expression>],
    span: crate::error::Span,
) -> crate::error::ParseResult<()> {
    let Some(first) = rows.first() else {
        return Ok(());
    };
    for (i, row) in rows.iter().enumerate() {
        if row.len() != first.len() {
            return Err(crate::error::ParseError::custom(
                format!(
                    "inconsistent matrix row lengths: row 0 has {} columns, row {} has {} columns",
                    first.len(),
                    i,
                    row.len()
                ),
                Some(span),
            ));
        }
    }
    Ok(())
}
