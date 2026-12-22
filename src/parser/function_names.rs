//! The names that the parsers recognize.
//!
//! The parsers dispatch on these tables and the "Did you mean" suggestions
//! search them, so a name added here is known to both.

/// LaTeX commands `\name` that produce a function call with the same name.
///
/// Includes every command that `to_latex` writes for a function.
pub(crate) const COMMAND_FUNCTIONS: &[&str] = &[
    "sin", "cos", "tan", "sec", "csc", "cot", "arcsin", "arccos", "arctan", "arcsec", "arccsc",
    "arccot", "sinh", "cosh", "tanh", "sech", "csch", "coth", "exp", "lg", "det", "dim", "ker",
    "hom", "arg", "min", "max", "sup", "inf", "limsup", "liminf", "gcd", "lcm", "abs", "floor",
    "ceil", "sgn", "trunc", "rad", "deg",
];

/// LaTeX commands that produce a function call through a parser of their own.
pub(crate) const CUSTOM_COMMAND_FUNCTIONS: &[&str] = &["sqrt", "log", "ln", "clamp", "lerp"];

/// LaTeX commands that produce the variable of the same name.
pub(crate) const GREEK_VARIABLES: &[&str] = &[
    "alpha", "beta", "gamma", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu", "xi",
    "omicron", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega", "Gamma", "Delta",
    "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
];

/// Other LaTeX commands worth suggesting for a misspelled one.
pub(crate) const OTHER_COMMANDS: &[&str] = &[
    "frac",
    "int",
    "iint",
    "iiint",
    "oint",
    "sum",
    "prod",
    "lim",
    "partial",
    "nabla",
    "pi",
    "delta",
    "epsilon",
    "varepsilon",
    "infty",
    "cdot",
    "times",
    "lfloor",
    "lceil",
    "operatorname",
    "mathrm",
    "mathbf",
    "mathbb",
];

/// Plain-text function names and the canonical names they stand for.
pub(crate) const TEXT_ALIASES: &[(&str, &str)] = &[
    ("asin", "arcsin"),
    ("acos", "arccos"),
    ("atan", "arctan"),
    ("sign", "sgn"),
    ("log2", "lg"),
];

/// Plain-text names that produce their own AST node instead of a function call.
pub(crate) const TEXT_FORMS: &[&str] = &[
    "diff",
    "partial",
    "integrate",
    "integral",
    "int",
    "sum",
    "summation",
    "product",
    "prod",
    "limit",
    "lim",
    "grad",
    "div",
    "curl",
    "laplacian",
    "dot",
    "cross",
];

/// Conventional names that the parsers read as ordinary function calls.
///
/// Nothing dispatches on them; they are listed so that a misspelling can be
/// matched. `root` is what `\sqrt[n]{x}` produces.
pub(crate) const CONVENTIONAL_FUNCTIONS: &[&str] = &[
    "root",
    "round",
    "atan2",
    "cbrt",
    "pow",
    "nabla",
    "tr",
    "rank",
    "gamma",
    "beta",
    "erf",
    "erfc",
    "zeta",
    "bessel_j",
    "bessel_y",
    "bessel_i",
    "bessel_k",
    "besselj",
    "bessely",
    "besseli",
    "besselk",
    "laplace",
    "fourier",
    "ilaplace",
    "ifourier",
    "laplace_transform",
    "fourier_transform",
];

/// All function names, in the order that decides between equally close matches.
pub(crate) fn functions() -> impl Iterator<Item = &'static str> {
    COMMAND_FUNCTIONS
        .iter()
        .chain(CUSTOM_COMMAND_FUNCTIONS)
        .copied()
        .chain(TEXT_ALIASES.iter().map(|(alias, _)| *alias))
        .chain(TEXT_FORMS.iter().copied())
        .chain(CONVENTIONAL_FUNCTIONS.iter().copied())
}

/// All LaTeX command names, in the order that decides between equally close
/// matches.
pub(crate) fn latex_commands() -> impl Iterator<Item = &'static str> {
    COMMAND_FUNCTIONS
        .iter()
        .chain(CUSTOM_COMMAND_FUNCTIONS)
        .chain(OTHER_COMMANDS)
        .chain(GREEK_VARIABLES)
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::ExprKind;
    use crate::error::ParseErrorKind;
    use crate::parser::{parse, parse_latex};

    fn function_name(kind: ExprKind) -> Option<String> {
        match kind {
            ExprKind::Function { name, .. } => Some(name),
            _ => None,
        }
    }

    #[test]
    fn command_functions_keep_their_name() {
        for name in COMMAND_FUNCTIONS {
            let expr = parse_latex(&format!("\\{name}(x)")).unwrap();
            assert_eq!(function_name(expr.kind).as_deref(), Some(*name));
        }
    }

    #[test]
    fn greek_variables_keep_their_name() {
        for name in GREEK_VARIABLES {
            let expr = parse_latex(&format!("\\{name}")).unwrap();
            assert_eq!(expr.kind, ExprKind::Variable(name.to_string()));
        }
    }

    /// The parser may reject a command for its missing argument, but it must
    /// not call it unknown.
    #[test]
    fn every_listed_command_is_known_to_the_parser() {
        for name in latex_commands() {
            if let Err(error) = parse_latex(&format!("\\{name} x")) {
                assert!(
                    !matches!(error.kind, ParseErrorKind::InvalidLatexCommand { .. }),
                    "\\{name}: {error}"
                );
            }
        }
    }

    #[test]
    fn aliases_give_the_canonical_name() {
        for (alias, canonical) in TEXT_ALIASES {
            let expr = parse(&format!("{alias}(x)")).unwrap();
            assert_eq!(function_name(expr.kind).as_deref(), Some(*canonical));
        }
    }

    #[test]
    fn text_forms_are_not_plain_function_calls() {
        for name in TEXT_FORMS {
            if let Ok(expr) = parse(&format!("{name}(x)")) {
                assert_eq!(function_name(expr.kind), None, "{name}");
            }
        }
    }
}
