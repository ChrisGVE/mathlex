//! `to_latex` output for function calls must parse back to the same tree.

use mathlex::{parse, parse_latex, ToLatex};

fn assert_round_trip(source: &str) {
    let expr = parse(source).unwrap_or_else(|e| panic!("`{source}` does not parse: {e}"));
    let latex = expr.to_latex();
    let back = parse_latex(&latex)
        .unwrap_or_else(|e| panic!("`{source}` became `{latex}`, which does not parse: {e}"));
    assert_eq!(back, expr, "`{source}` became `{latex}`");
}

#[test]
fn every_function_with_a_latex_command_round_trips() {
    for name in [
        "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "arccot", "arcsec",
        "arccsc", "sinh", "cosh", "tanh", "coth", "sech", "csch", "ln", "log", "exp", "lg", "det",
        "dim", "ker", "hom", "arg", "deg", "gcd", "lcm", "max", "min", "sup", "inf", "limsup",
        "liminf",
    ] {
        assert_round_trip(&format!("{name}(x)"));
    }
}

#[test]
fn log2_round_trips_as_lg() {
    assert_round_trip("log2(8)");
}

#[test]
fn names_containing_digits_round_trip() {
    for source in ["log10(x)", "atan2(y, x)", "f1(x)"] {
        assert_round_trip(source);
    }
}

#[test]
fn calls_with_several_arguments_round_trip() {
    for source in [
        "max(a, b)",
        "min(a, b, c)",
        "gcd(12, 18)",
        "f(x, y)",
        "clamp(x, 0, 1)",
        "lerp(a, b, t)",
        "max(sin(x), g(y, z))",
    ] {
        assert_round_trip(source);
    }
}

#[test]
fn unbraced_arguments_still_parse() {
    assert_eq!(
        parse_latex(r"\coth x").unwrap(),
        parse_latex(r"\coth(x)").unwrap()
    );
}

#[test]
fn malformed_argument_lists_are_errors() {
    for source in [
        r"\max(a,)",
        r"\max(,a)",
        r"\max(a, b",
        r"\operatorname{2f}(x)",
    ] {
        assert!(parse_latex(source).is_err(), "`{source}` should not parse");
    }
}
