//! Bracket literals: `[1, 2, 3]` and `[[1, 2], [3, 4]]`.

use super::*;

fn vector(elements: Vec<Expression>) -> Expression {
    ExprKind::Vector(elements).into()
}

fn matrix(rows: Vec<Vec<Expression>>) -> Expression {
    ExprKind::Matrix(rows).into()
}

fn int(n: i64) -> Expression {
    Expression::integer(n)
}

fn error_text(input: &str) -> String {
    match parse(input) {
        Ok(expr) => panic!("'{input}' should not parse, got {expr:?}"),
        Err(err) => err.to_string(),
    }
}

#[test]
fn test_vector_literal() {
    assert_eq!(
        parse("[1, 2, 3]").unwrap(),
        vector(vec![int(1), int(2), int(3)])
    );
    assert_eq!(parse("[7]").unwrap(), vector(vec![int(7)]));
}

#[test]
fn test_matrix_literal() {
    assert_eq!(
        parse("[[1, 2], [3, 4]]").unwrap(),
        matrix(vec![vec![int(1), int(2)], vec![int(3), int(4)]])
    );
}

#[test]
fn test_single_row_and_single_column_stay_matrices() {
    assert_eq!(
        parse("[[1, 2]]").unwrap(),
        matrix(vec![vec![int(1), int(2)]])
    );
    assert_eq!(
        parse("[[1], [2]]").unwrap(),
        matrix(vec![vec![int(1)], vec![int(2)]])
    );
}

#[test]
fn test_elements_are_full_expressions() {
    assert_eq!(
        parse("[1 + 2*i, sin(x), -y^2]").unwrap(),
        vector(vec![
            parse("1 + 2*i").unwrap(),
            parse("sin(x)").unwrap(),
            parse("-y^2").unwrap(),
        ])
    );
    // The comma of the call belongs to the call, not to the literal.
    assert_eq!(
        parse("[max(1, 2), 3]").unwrap(),
        vector(vec![parse("max(1, 2)").unwrap(), int(3)])
    );
}

#[test]
fn test_literal_as_operand_and_argument() {
    let identity = matrix(vec![vec![int(1), int(0)], vec![int(0), int(1)]]);
    match parse("[[1, 0], [0, 1]] * x").unwrap().kind {
        ExprKind::Binary {
            op: BinaryOp::Mul,
            left,
            ..
        } => assert_eq!(*left, identity),
        other => panic!("expected a product, got {other:?}"),
    }
    match parse("dot([1, 2], [3, 4])").unwrap().kind {
        ExprKind::DotProduct { left, right } => {
            assert_eq!(*left, vector(vec![int(1), int(2)]));
            assert_eq!(*right, vector(vec![int(3), int(4)]));
        }
        other => panic!("expected a dot product, got {other:?}"),
    }
}

#[test]
fn test_variables_inside_literals_are_found() {
    let vars = parse("[[a, 1], [b, a]]").unwrap().find_variables();
    assert_eq!(vars.len(), 2);
    assert!(vars.contains("a") && vars.contains("b"));
}

#[test]
fn test_display_parses_back() {
    for input in [
        "[1, 2, 3]",
        "[[1, 2], [3, 4]]",
        "[[1, 2]]",
        "[x + 1, 2 * y]",
    ] {
        let expr = parse(input).unwrap();
        assert_eq!(parse(&expr.to_string()).unwrap(), expr, "{input}");
    }
}

#[test]
fn test_malformed_literals_are_rejected() {
    for input in [
        "[", "]", "[]", "[[]]", "[1, 2", "1, 2]", "[1, 2,]", "[, 1]", "[1 2]", "[1, 2)",
        "([1, 2)]", "[(1, 2)]", "x[1]", "2 [1]",
    ] {
        assert!(parse(input).is_err(), "'{input}' should not parse");
    }
}

#[test]
fn test_rows_must_be_uniform() {
    assert!(error_text("[[1, 2], [3]]").contains("inconsistent matrix row lengths"));
    assert!(error_text("[[1, 2], 3]").contains("every row"));
    assert!(error_text("[3, [1, 2]]").contains("every row"));
    assert!(error_text("[[[1]]]").contains("two levels"));
}

#[test]
fn test_lenient_mode_reports_unclosed_literal() {
    let output = crate::parser::parse_lenient("[1, 2");
    assert!(!output.errors.is_empty());
}
