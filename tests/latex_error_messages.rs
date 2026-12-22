//! LaTeX parse errors name tokens the way the user wrote them.

use mathlex::error::suggest_function;
use mathlex::{parse_latex, parse_latex_lenient, ParseErrorKind};

fn message(input: &str) -> String {
    parse_latex(input)
        .expect_err("input must be rejected")
        .to_string()
}

#[test]
fn missing_closing_delimiter_reports_end_of_input() {
    for (input, expected) in [
        (r"\frac{1}{2", "unexpected end of input, expected } at 1:11"),
        (r"\sqrt{x", "unexpected end of input, expected } at 1:8"),
        ("(x+1", "unexpected end of input, expected ) at 1:5"),
        (r"\left(x", "unexpected end of input, expected ) at 1:8"),
    ] {
        assert_eq!(message(input), expected, "{input}");
    }
}

#[test]
fn missing_operand_reports_end_of_input() {
    for input in [r"\sin", "x +"] {
        let err = parse_latex(input).expect_err("input must be rejected");
        assert!(
            matches!(err.kind, ParseErrorKind::UnexpectedEof { .. }),
            "{input}: {err}"
        );
    }
}

#[test]
fn stray_delimiters_are_shown_as_written() {
    assert!(message("x)").starts_with("unexpected token ')'"));
    assert!(message("x + }").starts_with("unexpected token '}'"));
}

#[test]
fn commands_are_shown_with_their_backslash() {
    assert!(message(r"(x \to").contains(r"'\to'"));
    assert!(message(r"(x \infty)").contains(r"'\infty'"));
    assert!(message(r"\begin{matrix} a ) \end{matrix}").contains(r"expected one of: &, \\, \end"));
}

#[test]
fn lenient_mode_uses_the_same_names() {
    let output = parse_latex_lenient("x)");
    let text = output.errors[0].to_string();
    assert!(text.starts_with("unexpected token ')'"), "{text}");
}

#[test]
fn misspelled_commands_get_a_suggestion() {
    for (input, command) in [
        (r"\sinn{x}", r"\sin"),
        (r"\sinx", r"\sin"),
        (r"\frc{1}{2}", r"\frac"),
        (r"\aplha", r"\alpha"),
        (r"\truncc{x}", r"\trunc"),
    ] {
        let expected = format!("Did you mean '{command}'?");
        assert!(message(input).ends_with(&expected), "{}", message(input));
    }
}

#[test]
fn unrelated_commands_get_no_suggestion() {
    for input in [r"\foo", r"\unknowncommand", r"\text{foo}"] {
        let err = parse_latex(input).expect_err("input must be rejected");
        assert_eq!(err.suggestion, None, "{input}");
    }
}

#[test]
fn suggest_function_knows_the_names_the_parsers_produce() {
    for name in ["trunc", "rad", "deg", "clamp", "lerp", "root", "coth"] {
        assert_eq!(
            suggest_function(name),
            Some(format!("Did you mean '{name}'?"))
        );
    }
}
