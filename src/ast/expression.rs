//! Expression type system: `ExprKind` (variant catalog) and `Expression` (annotated node).
//!
//! For detailed variant documentation see [`docs/ast-reference.md`](../../../docs/ast-reference.md).

use super::{
    AnnotationSet, BinaryOp, Direction, InequalityOp, IntegralBounds, LogicalOp, MathConstant,
    MathFloat, MultipleBounds, NumberSet, RelationOp, SetOp, SetRelation, TensorIndex, UnaryOp,
    VectorNotation,
};

// ─── ExprKind ────────────────────────────────────────────────────────────────

/// Variant catalog for mathematical expressions.
///
/// Every variant that contains child expressions uses `Box<Expression>` or
/// `Vec<Expression>`, where `Expression` is the annotated wrapper struct.
/// Match on `expr.kind` to inspect variants.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "kind", content = "value"))]
pub enum ExprKind {
    /// Integer literal, such as `42`.
    Integer(i64),
    /// Floating-point literal, such as `3.14`.
    Float(MathFloat),
    /// Exact fraction of two expressions.
    Rational {
        /// Expression above the fraction bar.
        numerator: Box<Expression>,
        /// Expression below the fraction bar.
        denominator: Box<Expression>,
    },
    /// Complex number `a + bi`.
    Complex {
        /// Real part.
        real: Box<Expression>,
        /// Coefficient of `i`.
        imaginary: Box<Expression>,
    },
    /// Quaternion `a + bi + cj + dk`.
    Quaternion {
        /// Real part.
        real: Box<Expression>,
        /// Coefficient of `i`.
        i: Box<Expression>,
        /// Coefficient of `j`.
        j: Box<Expression>,
        /// Coefficient of `k`.
        k: Box<Expression>,
    },
    /// Named variable, such as `x` or `theta`.
    Variable(String),
    /// Named mathematical constant, such as π.
    Constant(MathConstant),

    // ── Operations ───────────────────────────────────────────────────────
    /// Binary operation, such as `a + b`.
    Binary {
        /// Operator applied to the operands.
        op: BinaryOp,
        /// Left operand.
        left: Box<Expression>,
        /// Right operand.
        right: Box<Expression>,
    },
    /// Unary operation, such as `-x` or `n!`.
    Unary {
        /// Operator applied to the operand.
        op: UnaryOp,
        /// Expression the operator applies to.
        operand: Box<Expression>,
    },
    /// Function call, such as `sin(x)`.
    ///
    /// A logarithm with a base stores its arguments as `[argument, base]`.
    Function {
        /// Function name.
        name: String,
        /// Arguments, in call order.
        args: Vec<Expression>,
    },

    // ── Calculus ─────────────────────────────────────────────────────────
    /// Ordinary derivative of `expr` with respect to `var`.
    Derivative {
        /// Expression being differentiated.
        expr: Box<Expression>,
        /// Variable of differentiation.
        var: String,
        /// Order of the derivative; 1 for a first derivative.
        order: u32,
    },
    /// Partial derivative of `expr` with respect to `var`.
    PartialDerivative {
        /// Expression being differentiated.
        expr: Box<Expression>,
        /// Variable of differentiation.
        var: String,
        /// Order of the derivative; 1 for a first derivative.
        order: u32,
    },
    /// Single integral, definite when `bounds` is present.
    Integral {
        /// Expression being integrated.
        integrand: Box<Expression>,
        /// Variable of integration.
        var: String,
        /// Lower and upper bounds, or `None` for an indefinite integral.
        bounds: Option<IntegralBounds>,
    },
    /// Double, triple, or higher integral.
    MultipleIntegral {
        /// Number of integral signs: 2 for ∬, 3 for ∭.
        dimension: u8,
        /// Expression being integrated.
        integrand: Box<Expression>,
        /// Bounds for each dimension, or `None` when not given.
        bounds: Option<MultipleBounds>,
        /// Variables of integration, in the order written.
        vars: Vec<String>,
    },
    /// Closed line, surface, or volume integral.
    ClosedIntegral {
        /// Dimension of the domain: 1 for ∮, 2 for ∯, 3 for ∰.
        dimension: u8,
        /// Expression being integrated.
        integrand: Box<Expression>,
        /// Name of the curve, surface, or volume, when given.
        surface: Option<String>,
        /// Variable of integration.
        var: String,
    },
    /// Limit of `expr` as `var` approaches `to`.
    Limit {
        /// Expression whose limit is taken.
        expr: Box<Expression>,
        /// Variable that approaches the limit point.
        var: String,
        /// Limit point.
        to: Box<Expression>,
        /// Side from which the limit point is approached.
        direction: Direction,
    },
    /// Summation over an index.
    Sum {
        /// Index variable.
        index: String,
        /// First value of the index.
        lower: Box<Expression>,
        /// Last value of the index.
        upper: Box<Expression>,
        /// Term being summed.
        body: Box<Expression>,
    },
    /// Product over an index.
    Product {
        /// Index variable.
        index: String,
        /// First value of the index.
        lower: Box<Expression>,
        /// Last value of the index.
        upper: Box<Expression>,
        /// Factor being multiplied.
        body: Box<Expression>,
    },

    // ── Collections ──────────────────────────────────────────────────────
    /// Vector, as a list of its components.
    Vector(Vec<Expression>),
    /// Matrix, as a list of rows.
    Matrix(Vec<Vec<Expression>>),

    // ── Equations & Inequalities ─────────────────────────────────────────
    /// Equation `left = right`.
    Equation {
        /// Left-hand side.
        left: Box<Expression>,
        /// Right-hand side.
        right: Box<Expression>,
    },
    /// Inequality, such as `x < 10` or `x ≠ 0`.
    Inequality {
        /// Comparison operator.
        op: InequalityOp,
        /// Left-hand side.
        left: Box<Expression>,
        /// Right-hand side.
        right: Box<Expression>,
    },

    // ── Quantifiers & Logic ──────────────────────────────────────────────
    /// Universal quantifier ∀.
    ForAll {
        /// Bound variable.
        variable: String,
        /// Set the variable ranges over, when given.
        domain: Option<Box<Expression>>,
        /// Statement that holds for every value.
        body: Box<Expression>,
    },
    /// Existential quantifier ∃, or ∃! when `unique` is set.
    Exists {
        /// Bound variable.
        variable: String,
        /// Set the variable ranges over, when given.
        domain: Option<Box<Expression>>,
        /// Statement that holds for some value.
        body: Box<Expression>,
        /// Whether exactly one value exists (∃!).
        unique: bool,
    },
    /// Logical expression, such as `p ∧ q` or `¬p`.
    Logical {
        /// Logical connective.
        op: LogicalOp,
        /// Operands; one for `Not`, two or more otherwise.
        operands: Vec<Expression>,
    },

    // ── Vectors & Products ───────────────────────────────────────────────
    /// Vector symbol with explicit vector notation, such as `\vec{v}`.
    MarkedVector {
        /// Name of the vector.
        name: String,
        /// Notation used to mark it.
        notation: VectorNotation,
    },
    /// Dot product `u · v`.
    DotProduct {
        /// Left operand.
        left: Box<Expression>,
        /// Right operand.
        right: Box<Expression>,
    },
    /// Cross product `u × v`.
    CrossProduct {
        /// Left operand.
        left: Box<Expression>,
        /// Right operand.
        right: Box<Expression>,
    },
    /// Outer product `u ⊗ v`.
    OuterProduct {
        /// Left operand.
        left: Box<Expression>,
        /// Right operand.
        right: Box<Expression>,
    },

    // ── Vector Calculus ──────────────────────────────────────────────────
    /// Gradient `∇f` of a scalar field.
    Gradient {
        /// Scalar field.
        expr: Box<Expression>,
    },
    /// Divergence `∇ · F` of a vector field.
    Divergence {
        /// Vector field.
        field: Box<Expression>,
    },
    /// Curl `∇ × F` of a vector field.
    Curl {
        /// Vector field.
        field: Box<Expression>,
    },
    /// Laplacian `∇²f`.
    Laplacian {
        /// Field the operator applies to.
        expr: Box<Expression>,
    },
    /// The nabla symbol ∇ on its own.
    Nabla,

    // ── Linear Algebra ───────────────────────────────────────────────────
    /// Determinant of a matrix.
    Determinant {
        /// Matrix operand.
        matrix: Box<Expression>,
    },
    /// Trace of a matrix.
    Trace {
        /// Matrix operand.
        matrix: Box<Expression>,
    },
    /// Rank of a matrix.
    Rank {
        /// Matrix operand.
        matrix: Box<Expression>,
    },
    /// Conjugate transpose `A†`.
    ConjugateTranspose {
        /// Matrix operand.
        matrix: Box<Expression>,
    },
    /// Matrix inverse `A⁻¹`.
    MatrixInverse {
        /// Matrix operand.
        matrix: Box<Expression>,
    },

    // ── Set Theory ───────────────────────────────────────────────────────
    /// Standard number set, such as ℝ.
    NumberSetExpr(NumberSet),
    /// Binary set operation, such as `A ∪ B`.
    SetOperation {
        /// Set operator.
        op: SetOp,
        /// Left operand.
        left: Box<Expression>,
        /// Right operand.
        right: Box<Expression>,
    },
    /// Set relation, such as `x ∈ A` or `A ⊆ B`.
    SetRelationExpr {
        /// Relation between the two sides.
        relation: SetRelation,
        /// Left-hand side: an element, or a set for subset relations.
        element: Box<Expression>,
        /// Right-hand side.
        set: Box<Expression>,
    },
    /// Set-builder notation `{x ∈ D | P(x)}`.
    SetBuilder {
        /// Bound variable.
        variable: String,
        /// Set the variable is drawn from, when given.
        domain: Option<Box<Expression>>,
        /// Condition that members satisfy.
        predicate: Box<Expression>,
    },
    /// The empty set ∅.
    EmptySet,
    /// Power set `𝒫(A)`.
    PowerSet {
        /// Set whose subsets are collected.
        set: Box<Expression>,
    },

    // ── Tensor Notation ──────────────────────────────────────────────────
    /// Tensor with upper and lower indices.
    Tensor {
        /// Name of the tensor.
        name: String,
        /// Indices, in the order written.
        indices: Vec<TensorIndex>,
    },
    /// Kronecker delta δ.
    KroneckerDelta {
        /// Indices, in the order written.
        indices: Vec<TensorIndex>,
    },
    /// Levi-Civita symbol ε.
    LeviCivita {
        /// Indices, in the order written.
        indices: Vec<TensorIndex>,
    },

    // ── Function Theory ──────────────────────────────────────────────────
    /// Function signature `f: A → B`.
    FunctionSignature {
        /// Name of the function.
        name: String,
        /// Set the function maps from.
        domain: Box<Expression>,
        /// Set the function maps to.
        codomain: Box<Expression>,
    },
    /// Function composition `f ∘ g`.
    Composition {
        /// Function applied last.
        outer: Box<Expression>,
        /// Function applied first.
        inner: Box<Expression>,
    },

    // ── Differential Forms ───────────────────────────────────────────────
    /// Differential `dx`.
    Differential {
        /// Variable of the differential.
        var: String,
    },
    /// Wedge product `α ∧ β` of differential forms.
    WedgeProduct {
        /// Left operand.
        left: Box<Expression>,
        /// Right operand.
        right: Box<Expression>,
    },

    // ── Relations ────────────────────────────────────────────────────────
    /// Mathematical relation, such as `a ≈ b` or `a ≡ b`.
    Relation {
        /// Relation operator.
        op: RelationOp,
        /// Left-hand side.
        left: Box<Expression>,
        /// Right-hand side.
        right: Box<Expression>,
    },
}

// ─── Expression (annotated AST node) ─────────────────────────────────────────

/// An annotated AST node: variant (`kind`) plus optional metadata (`annotations`).
///
/// This is the primary public type. Every node in the tree carries an
/// `AnnotationSet` (empty by default). Construct via helpers like
/// `Expression::integer(42)` or `ExprKind::Binary { ... }.into()`.
/// Pattern-match on `expr.kind`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Expression {
    /// What the node is, with its child expressions.
    pub kind: ExprKind,
    /// Metadata attached to the node; empty by default.
    pub annotations: AnnotationSet,
}

impl Expression {
    /// Creates a node without annotations.
    pub fn new(kind: ExprKind) -> Self {
        Self {
            kind,
            annotations: AnnotationSet::default(),
        }
    }

    /// Creates a node carrying the given annotations.
    pub fn with_annotations(kind: ExprKind, annotations: AnnotationSet) -> Self {
        Self { kind, annotations }
    }

    // ── Convenience constructors (no annotations) ────────────────────────

    /// Creates an [`ExprKind::Integer`] node.
    pub fn integer(v: i64) -> Self {
        Self::new(ExprKind::Integer(v))
    }

    /// Creates an [`ExprKind::Float`] node.
    pub fn float(v: MathFloat) -> Self {
        Self::new(ExprKind::Float(v))
    }

    /// Creates an [`ExprKind::Variable`] node.
    pub fn variable(name: impl Into<String>) -> Self {
        Self::new(ExprKind::Variable(name.into()))
    }

    /// Creates an [`ExprKind::Constant`] node.
    pub fn constant(c: MathConstant) -> Self {
        Self::new(ExprKind::Constant(c))
    }

    /// Creates an [`ExprKind::Vector`] node.
    pub fn vector(elements: Vec<Expression>) -> Self {
        Self::new(ExprKind::Vector(elements))
    }

    /// Creates an [`ExprKind::Matrix`] node from its rows.
    pub fn matrix(rows: Vec<Vec<Expression>>) -> Self {
        Self::new(ExprKind::Matrix(rows))
    }

    /// Creates an [`ExprKind::NumberSetExpr`] node.
    pub fn number_set(s: NumberSet) -> Self {
        Self::new(ExprKind::NumberSetExpr(s))
    }

    /// Creates an [`ExprKind::Nabla`] node.
    pub fn nabla() -> Self {
        Self::new(ExprKind::Nabla)
    }

    /// Creates an [`ExprKind::EmptySet`] node.
    pub fn empty_set() -> Self {
        Self::new(ExprKind::EmptySet)
    }
}

impl From<ExprKind> for Expression {
    fn from(kind: ExprKind) -> Self {
        Self::new(kind)
    }
}

// ─── Custom serde ────────────────────────────────────────────────────────────
//
// Wire format per node:
//   { "kind": "<Variant>", "value": <payload>, "annotations": {...} }
// `annotations` omitted when empty. `value` omitted for unit variants.
//
// Relies on serde_json::Value as intermediate because serde's `flatten`
// does not compose with adjacently-tagged enums.

#[cfg(feature = "serde")]
impl serde::Serialize for Expression {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{Error, SerializeMap};

        let kind_value = serde_json::to_value(&self.kind).map_err(Error::custom)?;

        let obj = kind_value
            .as_object()
            .ok_or_else(|| Error::custom("ExprKind did not serialize to a JSON object"))?;

        let extra = if self.annotations.is_empty() { 0 } else { 1 };
        let mut map = serializer.serialize_map(Some(obj.len() + extra))?;

        for (k, v) in obj {
            map.serialize_entry(k, v)?;
        }

        if !self.annotations.is_empty() {
            map.serialize_entry("annotations", &self.annotations)?;
        }

        map.end()
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Expression {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;

        let mut value: serde_json::Value = serde::Deserialize::deserialize(deserializer)?;

        let annotations = match value.as_object_mut() {
            Some(obj) => match obj.remove("annotations") {
                Some(ann) => serde_json::from_value(ann).map_err(Error::custom)?,
                None => AnnotationSet::default(),
            },
            None => AnnotationSet::default(),
        };

        let kind: ExprKind = serde_json::from_value(value).map_err(Error::custom)?;

        Ok(Expression { kind, annotations })
    }
}
