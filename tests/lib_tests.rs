use mathlex::{
    parse, parse_latex, parse_with_config, BinaryOp, ContextSource, Direction, ExprKind,
    Expression, ExpressionMetadata, InequalityOp, IntegralBounds, MathConstant, MathType,
    ParseError, ParserConfig, Position, Span, UnaryOp,
};

#[test]
fn non_finite_constant_spellings() {
    for (word, constant) in [
        ("inf", MathConstant::Infinity),
        ("INF", MathConstant::Infinity),
        ("Infinity", MathConstant::Infinity),
        ("infinity", MathConstant::Infinity),
        ("nan", MathConstant::NaN),
        ("NaN", MathConstant::NaN),
        ("NAN", MathConstant::NaN),
    ] {
        let expected = Expression::constant(constant);
        assert_eq!(parse(word).unwrap(), expected, "{word}");
        for command in ["text", "mathrm"] {
            let input = format!(r"\{command}{{{word}}}");
            assert_eq!(parse_latex(&input).unwrap(), expected, "{input}");
        }
    }
}

#[test]
fn non_finite_constant_boundaries() {
    assert_eq!(
        parse("-Infinity").unwrap(),
        Expression::constant(MathConstant::NegInfinity)
    );
    assert_eq!(parse("2*infinity").unwrap(), parse("2*inf").unwrap());
    for name in ["info", "nanny", "infinityx"] {
        assert!(matches!(parse(name).unwrap().kind, ExprKind::Variable(s) if s == name));
    }
}

#[test]
fn test_version() {
    assert_eq!(mathlex::VERSION, env!("CARGO_PKG_VERSION"));
}

#[test]
fn test_parser_config_default() {
    let config = ParserConfig::default();
    assert!(config.implicit_multiplication);
}

#[test]
fn test_parser_config_custom() {
    let config = ParserConfig {
        implicit_multiplication: false,
        ..ParserConfig::default()
    };
    assert!(!config.implicit_multiplication);
}

#[test]
fn test_parser_config_equality() {
    let config1 = ParserConfig::default();
    let config2 = ParserConfig {
        implicit_multiplication: true,
        ..ParserConfig::default()
    };
    let config3 = ParserConfig {
        implicit_multiplication: false,
        ..ParserConfig::default()
    };

    assert_eq!(config1, config2);
    assert_ne!(config1, config3);
}

#[test]
fn test_parser_config_clone() {
    let config = ParserConfig::default();
    let cloned = config.clone();
    assert_eq!(config, cloned);
}

#[test]
fn test_parse_simple() {
    let expr = parse("2 + 3").unwrap();
    assert!(matches!(
        expr.kind,
        ExprKind::Binary {
            op: BinaryOp::Add,
            ..
        }
    ));
}

#[test]
fn test_parse_latex_simple() {
    let expr = parse_latex(r"\frac{1}{2}").unwrap();
    assert!(matches!(
        expr.kind,
        ExprKind::Binary {
            op: BinaryOp::Div,
            ..
        }
    ));
}

#[test]
fn test_parse_with_config_default() {
    let config = ParserConfig::default();
    let expr = parse_with_config("sin(x) + 2", &config).unwrap();
    assert!(matches!(
        expr.kind,
        ExprKind::Binary {
            op: BinaryOp::Add,
            ..
        }
    ));
}

#[test]
fn test_parse_with_config_custom() {
    let config = ParserConfig {
        implicit_multiplication: false,
        ..ParserConfig::default()
    };
    let expr = parse_with_config("2 + 3", &config).unwrap();
    assert!(matches!(
        expr.kind,
        ExprKind::Binary {
            op: BinaryOp::Add,
            ..
        }
    ));
}

#[test]
fn test_all_type_exports() {
    // Ensure all required types are exported
    let _expr: Expression = Expression::integer(42);
    let _op: BinaryOp = BinaryOp::Add;
    let _unary: UnaryOp = UnaryOp::Neg;
    let _const: MathConstant = MathConstant::Pi;
    let _dir: Direction = Direction::Both;
    let _ineq: InequalityOp = InequalityOp::Lt;
    let _bounds: IntegralBounds = IntegralBounds {
        lower: Box::new(Expression::integer(0)),
        upper: Box::new(Expression::integer(1)),
    };
    let _pos: Position = Position::start();
    let _span: Span = Span::start();
    let _err: ParseError = ParseError::empty_expression(None);
    let _math_type: MathType = MathType::Scalar;
    let _ctx_src: ContextSource = ContextSource::Explicit;
    let _meta: ExpressionMetadata = ExpressionMetadata::default();
}
