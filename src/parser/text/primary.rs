//! Primary expression parsing: atoms, identifiers, functions, vectors, bracket literals, subscripts.

use super::*;
use crate::parser::validate_matrix_rows;

/// Normalizes function name aliases to their canonical mathlex names.
///
/// Maps common alternative spellings used by thales and other consumers to the
/// canonical names recognized throughout the mathlex AST.
fn normalize_function_name(name: &str) -> &str {
    match name {
        "asin" => "arcsin",
        "acos" => "arccos",
        "atan" => "arctan",
        "sign" => "sgn",
        "log2" => "lg",
        _ => name,
    }
}

impl TextParser {
    pub(super) fn parse_primary(&mut self) -> ParseResult<Expression> {
        let token = self.peek().ok_or_else(|| {
            ParseError::unexpected_eof(vec!["expression"], Some(self.current_span()))
        })?;
        match &token.value {
            Token::Integer(_) | Token::Float(_) => self.parse_number_token(),
            Token::Identifier(_) => self.parse_identifier_token(),
            Token::Pi => {
                self.next();
                Ok(Expression::constant(MathConstant::Pi).into())
            }
            Token::Infinity => {
                self.next();
                Ok(Expression::constant(MathConstant::Infinity).into())
            }
            Token::Sqrt => self.parse_sqrt_token(),
            Token::Dot
            | Token::Cross
            | Token::Grad
            | Token::Div
            | Token::Curl
            | Token::Laplacian => self.parse_vector_token(),
            Token::LParen => self.parse_paren_group(),
            Token::LBracket => self.parse_bracket_literal(),
            _ => {
                let token = self.next().expect("peek confirmed token exists");
                Err(ParseError::unexpected_token(
                    vec!["number", "variable", "(", "["],
                    format!("{}", token.value),
                    Some(token.span),
                ))
            }
        }
    }

    pub(super) fn parse_number_token(&mut self) -> ParseResult<Expression> {
        let token = self.next().expect("caller checked token exists");
        match token.value {
            Token::Integer(n) => Ok(Expression::integer(n).into()),
            Token::Float(f) => Ok(Expression::float(MathFloat::from(f)).into()),
            _ => unreachable!("caller guarantees Integer or Float token"),
        }
    }

    pub(super) fn parse_identifier_token(&mut self) -> ParseResult<Expression> {
        let name_raw = match &self.peek().expect("caller checked token exists").value {
            Token::Identifier(n) => n.clone(),
            _ => unreachable!("caller guarantees Identifier token"),
        };
        self.next();
        let name = self.parse_subscript(name_raw)?;

        // diff(expr, var) or diff(expr, var, order) → Derivative
        if name == "diff" && self.check(&Token::LParen) {
            return self.parse_diff_function();
        }

        // partial(expr, var) or partial(expr, var, order/var2) → PartialDerivative
        if name == "partial" && self.check(&Token::LParen) {
            return self.parse_partial_function();
        }

        // integrate/integral/int(expr, var[, lower, upper]) → Integral
        if matches!(name.as_str(), "integrate" | "integral" | "int") && self.check(&Token::LParen) {
            return self.parse_integrate_function();
        }

        // sum/summation(expr, var, lower, upper) → Sum
        if matches!(name.as_str(), "sum" | "summation" | "Sum") && self.check(&Token::LParen) {
            return self.parse_sum_function();
        }

        // product/prod(expr, var, lower, upper) → Product
        if matches!(name.as_str(), "product" | "prod" | "Product") && self.check(&Token::LParen) {
            return self.parse_product_function();
        }

        // limit/lim(expr, var, point[, direction]) → Limit
        if matches!(name.as_str(), "limit" | "lim" | "Limit") && self.check(&Token::LParen) {
            return self.parse_limit_function();
        }

        // Leibniz notation: dy/dx, d2y/dx2, df/dx, d(expr)/dx
        if let Some(deriv) = self.try_parse_leibniz_derivative(&name)? {
            return Ok(deriv);
        }

        // Prime notation: y', y'', y'''
        if self.check(&Token::Apostrophe) {
            return self.parse_prime_derivative(name);
        }

        if self.check(&Token::LParen) {
            self.parse_function_args(name)
        } else {
            Ok(self.identifier_to_expression(name))
        }
    }

    /// Parses an optional subscript `_<number|identifier>`, returns combined name.
    pub(super) fn parse_subscript(&mut self, base: String) -> ParseResult<String> {
        if !self.check(&Token::Underscore) {
            return Ok(base);
        }
        self.next();
        let subscript = if let Some(token) = self.peek() {
            match &token.value {
                Token::Integer(n) => {
                    let sub = n.to_string();
                    self.next();
                    sub
                }
                Token::Identifier(id) => {
                    let sub = id.clone();
                    self.next();
                    sub
                }
                _ => {
                    return Err(ParseError::unexpected_token(
                        vec!["number", "identifier"],
                        format!("{}", token.value),
                        Some(token.span),
                    ));
                }
            }
        } else {
            return Err(ParseError::unexpected_eof(
                vec!["subscript"],
                Some(self.current_span()),
            ));
        };
        Ok(format!("{}_{}", base, subscript))
    }

    pub(super) fn parse_sqrt_token(&mut self) -> ParseResult<Expression> {
        self.next();
        let arg = if self.check(&Token::LParen) {
            self.next();
            let expr = self.parse_expression()?;
            self.consume(Token::RParen)?;
            expr
        } else {
            self.parse_primary()?
        };
        Ok(ExprKind::Function {
            name: "sqrt".to_string(),
            args: vec![arg],
        }
        .into())
    }

    pub(super) fn parse_vector_token(&mut self) -> ParseResult<Expression> {
        let token = self.next().expect("caller checked token exists");
        match token.value {
            Token::Dot => self.parse_binary_vector_op("dot"),
            Token::Cross => self.parse_binary_vector_op("cross"),
            Token::Grad => self.parse_unary_vector_calculus("grad"),
            Token::Div => self.parse_unary_vector_calculus("div"),
            Token::Curl => self.parse_unary_vector_calculus("curl"),
            Token::Laplacian => self.parse_unary_vector_calculus("laplacian"),
            _ => unreachable!("caller guarantees vector token"),
        }
    }

    pub(super) fn parse_paren_group(&mut self) -> ParseResult<Expression> {
        self.next();
        let expr = self.parse_expression()?;
        self.consume(Token::RParen)?;
        Ok(expr)
    }

    /// Parses a bracket literal: `[a, b]` is a vector, `[[a, b], [c, d]]` a matrix.
    ///
    /// Elements are full expressions. A literal whose elements are all bracket
    /// literals is a matrix with one row per element, so `[[1, 2]]` is a matrix
    /// with a single row and `[[1], [2]]` one with a single column. Empty
    /// literals, rows of different lengths, rows mixed with plain elements, and
    /// more than two levels of brackets are errors.
    fn parse_bracket_literal(&mut self) -> ParseResult<Expression> {
        let start = self.consume(Token::LBracket)?;
        let mut elements = vec![self.parse_expression()?];
        while self.check(&Token::Comma) {
            self.next();
            elements.push(self.parse_expression()?);
        }
        let end = self.consume(Token::RBracket)?;
        let span = Span::new(start.start, end.end);

        if elements
            .iter()
            .any(|e| matches!(e.kind, ExprKind::Matrix(_)))
        {
            return Err(ParseError::custom(
                "bracket literals nest at most two levels deep",
                Some(span),
            ));
        }
        let element_count = elements.len();
        let row_count = elements
            .iter()
            .filter(|e| matches!(e.kind, ExprKind::Vector(_)))
            .count();
        if row_count == 0 {
            return Ok(ExprKind::Vector(elements).into());
        }
        if row_count != element_count {
            return Err(ParseError::custom(
                "every row of a matrix literal must be a bracketed list",
                Some(span),
            ));
        }
        let rows: Vec<Vec<Expression>> = elements
            .into_iter()
            .filter_map(|e| match e.kind {
                ExprKind::Vector(row) => Some(row),
                _ => None,
            })
            .collect();
        validate_matrix_rows(&rows, span)?;
        Ok(ExprKind::Matrix(rows).into())
    }

    pub(super) fn parse_function_args(&mut self, name: String) -> ParseResult<Expression> {
        self.consume(Token::LParen)?;
        let mut args = Vec::new();
        if self.check(&Token::RParen) {
            let span = self.current_span();
            return Err(ParseError::unexpected_token(
                vec!["expression"],
                ")".to_string(),
                Some(span),
            ));
        }
        args.push(self.parse_expression()?);
        while self.check(&Token::Comma) {
            self.next();
            args.push(self.parse_expression()?);
        }
        self.consume(Token::RParen)?;
        Ok(ExprKind::Function {
            name: normalize_function_name(&name).to_string(),
            args,
        }
        .into())
    }

    pub(super) fn parse_binary_vector_op(&mut self, op_name: &str) -> ParseResult<Expression> {
        self.consume(Token::LParen)?;
        let left = Box::new(self.parse_expression()?);
        self.consume(Token::Comma)?;
        let right = Box::new(self.parse_expression()?);
        self.consume(Token::RParen)?;
        match op_name {
            "dot" => Ok(ExprKind::DotProduct { left, right }.into()),
            "cross" => Ok(ExprKind::CrossProduct { left, right }.into()),
            _ => unreachable!(),
        }
    }

    pub(super) fn parse_unary_vector_calculus(&mut self, op_name: &str) -> ParseResult<Expression> {
        let arg = if self.check(&Token::LParen) {
            self.next();
            let expr = self.parse_expression()?;
            self.consume(Token::RParen)?;
            Box::new(expr)
        } else {
            Box::new(self.parse_primary()?)
        };
        match op_name {
            "grad" => Ok(ExprKind::Gradient { expr: arg }.into()),
            "div" => Ok(ExprKind::Divergence { field: arg }.into()),
            "curl" => Ok(ExprKind::Curl { field: arg }.into()),
            "laplacian" => Ok(ExprKind::Laplacian { expr: arg }.into()),
            _ => unreachable!(),
        }
    }

    pub(super) fn identifier_to_expression(&self, name: String) -> Expression {
        match name.as_str() {
            "pi" => ExprKind::Constant(MathConstant::Pi).into(),
            "e" => ExprKind::Constant(MathConstant::E).into(),
            "i" => ExprKind::Constant(MathConstant::I).into(),
            _ => match crate::parser::non_finite_constant(&name) {
                Some(constant) => ExprKind::Constant(constant).into(),
                None => ExprKind::Variable(name).into(),
            },
        }
    }
}
