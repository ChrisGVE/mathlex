/// MathLexExpression+Decodable.swift
/// JSONDecoder conformance for `MathLexExpression`.
///
/// Every node is an object `{ "kind": <variant>, "value": <payload> }`. Unit
/// variants have no `value`. A node may also carry `annotations`, which this
/// decoder ignores. The payload types are in MathLexExpression+Payloads.swift.

import Foundation

/// Keys of the object that wraps every node and every operator.
enum MathLexNodeKey: String, CodingKey {
  case kind, value
}

/// Variant names, spelled as they appear in the `kind` field.
enum MathLexKind: String, Decodable, CaseIterable {
  case Integer, Float, Rational, Complex, Quaternion, Variable, Constant
  case Binary, Unary, Function
  case Derivative, PartialDerivative, Integral, MultipleIntegral
  case ClosedIntegral, Limit, Sum, Product
  case Vector, Matrix
  case Equation, Inequality
  case ForAll, Exists, Logical
  case MarkedVector, DotProduct, CrossProduct, OuterProduct
  case Gradient, Divergence, Curl, Laplacian, Nabla
  case Determinant, Trace, Rank, ConjugateTranspose, MatrixInverse
  case NumberSetExpr, SetOperation, SetRelationExpr, SetBuilder
  case EmptySet, PowerSet
  case Tensor, KroneckerDelta, LeviCivita
  case FunctionSignature, Composition, Differential, WedgeProduct
  case Relation
}

/// An operator or other plain enum, encoded as `{ "kind": <name> }`.
public protocol KindTagged: Decodable, RawRepresentable where RawValue == String {}

extension KindTagged {
  public init(from decoder: Decoder) throws {
    let container = try decoder.container(keyedBy: MathLexNodeKey.self)
    let name = try container.decode(String.self, forKey: .kind)
    guard let value = Self(rawValue: name) else {
      throw DecodingError.dataCorruptedError(
        forKey: .kind, in: container, debugDescription: "Unknown \(Self.self) '\(name)'")
    }
    self = value
  }
}

extension MathLexExpression {

  public init(from decoder: Decoder) throws {
    let node = try decoder.container(keyedBy: MathLexNodeKey.self)

    func payload<T: Decodable>(_ type: T.Type = T.self) throws -> T {
      try node.decode(T.self, forKey: .value)
    }

    switch try node.decode(MathLexKind.self, forKey: .kind) {

    // Literals
    case .Integer: self = .integer(try payload())
    case .Float: self = .float(try node.decodeIfPresent(Double.self, forKey: .value))
    case .Variable: self = .variable(try payload())
    case .Constant: self = .constant(try payload())
    case .Rational:
      let p = try payload(RationalPayload.self)
      self = .rational(numerator: p.numerator, denominator: p.denominator)
    case .Complex:
      let p = try payload(ComplexPayload.self)
      self = .complex(real: p.real, imaginary: p.imaginary)
    case .Quaternion:
      let p = try payload(QuaternionPayload.self)
      self = .quaternion(real: p.real, i: p.i, j: p.j, k: p.k)

    // Core arithmetic
    case .Binary:
      let p = try payload(OperatorPayload<BinaryOp>.self)
      self = .binary(op: p.op, left: p.left, right: p.right)
    case .Unary:
      let p = try payload(UnaryPayload.self)
      self = .unary(op: p.op, operand: p.operand)
    case .Function:
      let p = try payload(FunctionPayload.self)
      self = .function(name: p.name, args: p.args)

    // Calculus
    case .Derivative:
      let p = try payload(DerivativePayload.self)
      self = .derivative(expr: p.expr, var: p.var, order: p.order)
    case .PartialDerivative:
      let p = try payload(DerivativePayload.self)
      self = .partialDerivative(expr: p.expr, var: p.var, order: p.order)
    case .Integral:
      let p = try payload(IntegralPayload.self)
      self = .integral(integrand: p.integrand, var: p.var, bounds: p.bounds)
    case .MultipleIntegral:
      let p = try payload(MultipleIntegralPayload.self)
      self = .multipleIntegral(
        dimension: p.dimension, integrand: p.integrand, bounds: p.bounds, vars: p.vars)
    case .ClosedIntegral:
      let p = try payload(ClosedIntegralPayload.self)
      self = .closedIntegral(
        dimension: p.dimension, integrand: p.integrand, surface: p.surface, var: p.var)
    case .Limit:
      let p = try payload(LimitPayload.self)
      self = .limit(expr: p.expr, var: p.var, to: p.to, direction: p.direction)
    case .Sum:
      let p = try payload(IndexedPayload.self)
      self = .sum(index: p.index, lower: p.lower, upper: p.upper, body: p.body)
    case .Product:
      let p = try payload(IndexedPayload.self)
      self = .product(index: p.index, lower: p.lower, upper: p.upper, body: p.body)

    // Collections
    case .Vector: self = .vector(try payload())
    case .Matrix: self = .matrix(try payload())

    // Relations and logic
    case .Equation:
      let p = try payload(PairPayload.self)
      self = .equation(left: p.left, right: p.right)
    case .Inequality:
      let p = try payload(OperatorPayload<InequalityOp>.self)
      self = .inequality(op: p.op, left: p.left, right: p.right)
    case .Relation:
      let p = try payload(OperatorPayload<RelationOp>.self)
      self = .relation(op: p.op, left: p.left, right: p.right)
    case .ForAll:
      let p = try payload(ForAllPayload.self)
      self = .forAll(variable: p.variable, domain: p.domain, body: p.body)
    case .Exists:
      let p = try payload(ExistsPayload.self)
      self = .exists(variable: p.variable, domain: p.domain, body: p.body, unique: p.unique)
    case .Logical:
      let p = try payload(LogicalPayload.self)
      self = .logical(op: p.op, operands: p.operands)

    // Vectors
    case .MarkedVector:
      let p = try payload(MarkedVectorPayload.self)
      self = .markedVector(name: p.name, notation: p.notation)
    case .DotProduct:
      let p = try payload(PairPayload.self)
      self = .dotProduct(left: p.left, right: p.right)
    case .CrossProduct:
      let p = try payload(PairPayload.self)
      self = .crossProduct(left: p.left, right: p.right)
    case .OuterProduct:
      let p = try payload(PairPayload.self)
      self = .outerProduct(left: p.left, right: p.right)
    case .Gradient: self = .gradient(expr: try payload(ExprPayload.self).expr)
    case .Divergence: self = .divergence(field: try payload(FieldPayload.self).field)
    case .Curl: self = .curl(field: try payload(FieldPayload.self).field)
    case .Laplacian: self = .laplacian(expr: try payload(ExprPayload.self).expr)
    case .Nabla: self = .nabla

    // Matrices
    case .Determinant: self = .determinant(matrix: try payload(MatrixPayload.self).matrix)
    case .Trace: self = .trace(matrix: try payload(MatrixPayload.self).matrix)
    case .Rank: self = .rank(matrix: try payload(MatrixPayload.self).matrix)
    case .ConjugateTranspose:
      self = .conjugateTranspose(matrix: try payload(MatrixPayload.self).matrix)
    case .MatrixInverse: self = .matrixInverse(matrix: try payload(MatrixPayload.self).matrix)

    // Set theory
    case .NumberSetExpr: self = .numberSetExpr(try payload())
    case .SetOperation:
      let p = try payload(OperatorPayload<SetOp>.self)
      self = .setOperation(op: p.op, left: p.left, right: p.right)
    case .SetRelationExpr:
      let p = try payload(SetRelationPayload.self)
      self = .setRelationExpr(relation: p.relation, element: p.element, set: p.set)
    case .SetBuilder:
      let p = try payload(SetBuilderPayload.self)
      self = .setBuilder(variable: p.variable, domain: p.domain, predicate: p.predicate)
    case .EmptySet: self = .emptySet
    case .PowerSet: self = .powerSet(set: try payload(SetPayload.self).set)

    // Tensors
    case .Tensor:
      let p = try payload(TensorPayload.self)
      self = .tensor(name: p.name, indices: p.indices)
    case .KroneckerDelta:
      self = .kroneckerDelta(indices: try payload(IndicesPayload.self).indices)
    case .LeviCivita: self = .leviCivita(indices: try payload(IndicesPayload.self).indices)

    // Functions and forms
    case .FunctionSignature:
      let p = try payload(FunctionSignaturePayload.self)
      self = .functionSignature(name: p.name, domain: p.domain, codomain: p.codomain)
    case .Composition:
      let p = try payload(CompositionPayload.self)
      self = .composition(outer: p.outer, inner: p.inner)
    case .Differential: self = .differential(var: try payload(DifferentialPayload.self).var)
    case .WedgeProduct:
      let p = try payload(PairPayload.self)
      self = .wedgeProduct(left: p.left, right: p.right)
    }
  }
}
