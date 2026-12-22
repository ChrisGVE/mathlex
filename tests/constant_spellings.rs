//! Infinity and NaN are recognized under every common spelling, in both parsers.

use mathlex::{parse, parse_latex, ExprKind, MathConstant};

const INFINITY: [&str; 6] = ["inf", "Inf", "INF", "infinity", "Infinity", "INFINITY"];
const NAN: [&str; 3] = ["nan", "NaN", "NAN"];

#[test]
fn plain_text_spellings() {
    for word in INFINITY {
        let kind = parse(word).unwrap().kind;
        assert_eq!(kind, ExprKind::Constant(MathConstant::Infinity), "{word}");
    }
    for word in NAN {
        let kind = parse(word).unwrap().kind;
        assert_eq!(kind, ExprKind::Constant(MathConstant::NaN), "{word}");
    }
}

#[test]
fn latex_spellings() {
    for command in ["text", "mathrm"] {
        for word in INFINITY {
            let input = format!("\\{command}{{{word}}}");
            let kind = parse_latex(&input).unwrap().kind;
            assert_eq!(kind, ExprKind::Constant(MathConstant::Infinity), "{input}");
        }
        for word in NAN {
            let input = format!("\\{command}{{{word}}}");
            let kind = parse_latex(&input).unwrap().kind;
            assert_eq!(kind, ExprKind::Constant(MathConstant::NaN), "{input}");
        }
    }
}

#[test]
fn negated_infinity_is_a_constant() {
    let expected = ExprKind::Constant(MathConstant::NegInfinity);
    assert_eq!(parse("-infinity").unwrap().kind, expected);
    assert_eq!(parse_latex(r"-\text{inf}").unwrap().kind, expected);
}

#[test]
fn longer_names_and_calls_are_unchanged() {
    for word in ["info", "nano", "inf_1"] {
        let kind = parse(word).unwrap().kind;
        assert_eq!(kind, ExprKind::Variable(word.to_string()));
    }
    assert!(matches!(
        parse("inf(x)").unwrap().kind,
        ExprKind::Function { ref name, .. } if name == "inf"
    ));
}
