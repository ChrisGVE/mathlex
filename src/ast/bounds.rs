//! Integral bound types for mathematical expressions.

use super::Expression;

/// Bounds for definite integrals.
///
/// Represents the lower and upper bounds of integration.
///
/// # Examples
///
/// ```
/// use mathlex::ast::{IntegralBounds, ExprKind, Expression};
///
/// // Integral from 0 to 1
/// let bounds = IntegralBounds {
///     lower: Box::new(Expression::integer(0)),
///     upper: Box::new(Expression::integer(1)),
/// };
///
/// assert_eq!(*bounds.lower, Expression::integer(0));
/// assert_eq!(*bounds.upper, Expression::integer(1));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IntegralBounds {
    /// Lower bound of integration
    pub lower: Box<Expression>,

    /// Upper bound of integration
    pub upper: Box<Expression>,
}

/// Bounds for multiple integrals (region specification).
///
/// Contains bounds for each variable of integration in order.
/// For a double integral ∬_R f dA, the region R may be specified
/// as separate bounds for each variable.
///
/// # Examples
///
/// ```
/// use mathlex::ast::{Expression, IntegralBounds, MultipleBounds};
///
/// let range = |lower, upper| IntegralBounds {
///     lower: Box::new(Expression::integer(lower)),
///     upper: Box::new(Expression::integer(upper)),
/// };
///
/// // Bounds for ∬_[0,1]×[0,2] f(x,y) dx dy
/// let region = MultipleBounds {
///     bounds: vec![range(0, 1), range(0, 2)],
/// };
/// assert_eq!(region.bounds.len(), 2);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultipleBounds {
    /// Bounds for each variable, in integration order
    pub bounds: Vec<IntegralBounds>,
}
