/// MathLexExpression+Payloads.swift
/// Shapes of the `value` field, shared by the variants that use the same one.

import Foundation

// MARK: - Shared shapes

struct PairPayload: Decodable { let left, right: MathLexExpression }
struct OperatorPayload<Op: Decodable>: Decodable {
  let op: Op
  let left, right: MathLexExpression
}
struct ExprPayload: Decodable { let expr: MathLexExpression }
struct FieldPayload: Decodable { let field: MathLexExpression }
struct MatrixPayload: Decodable { let matrix: MathLexExpression }
struct SetPayload: Decodable { let set: MathLexExpression }
struct IndicesPayload: Decodable { let indices: [TensorIndex] }

// MARK: - Numbers and calls

struct RationalPayload: Decodable { let numerator, denominator: MathLexExpression }
struct ComplexPayload: Decodable { let real, imaginary: MathLexExpression }
struct QuaternionPayload: Decodable { let real, i, j, k: MathLexExpression }
struct UnaryPayload: Decodable {
  let op: UnaryOp
  let operand: MathLexExpression
}
struct FunctionPayload: Decodable {
  let name: String
  let args: [MathLexExpression]
}

// MARK: - Calculus

struct DerivativePayload: Decodable {
  let expr: MathLexExpression
  let `var`: String
  let order: UInt32
}
struct IntegralPayload: Decodable {
  let integrand: MathLexExpression
  let `var`: String
  let bounds: IntegralBounds?
}
struct MultipleIntegralPayload: Decodable {
  let dimension: UInt8
  let integrand: MathLexExpression
  let bounds: MultipleBounds?
  let vars: [String]
}
struct ClosedIntegralPayload: Decodable {
  let dimension: UInt8
  let integrand: MathLexExpression
  let surface: String?
  let `var`: String
}
struct LimitPayload: Decodable {
  let expr: MathLexExpression
  let `var`: String
  let to: MathLexExpression
  let direction: Direction
}
struct IndexedPayload: Decodable {
  let index: String
  let lower, upper, body: MathLexExpression
}

// MARK: - Logic and sets

struct ForAllPayload: Decodable {
  let variable: String
  let domain: MathLexExpression?
  let body: MathLexExpression
}
struct ExistsPayload: Decodable {
  let variable: String
  let domain: MathLexExpression?
  let body: MathLexExpression
  let unique: Bool
}
struct LogicalPayload: Decodable {
  let op: LogicalOp
  let operands: [MathLexExpression]
}
struct SetRelationPayload: Decodable {
  let relation: SetRelation
  let element, set: MathLexExpression
}
struct SetBuilderPayload: Decodable {
  let variable: String
  let domain: MathLexExpression?
  let predicate: MathLexExpression
}

// MARK: - Vectors, tensors, functions, and forms

struct MarkedVectorPayload: Decodable {
  let name: String
  let notation: VectorNotation
}
struct TensorPayload: Decodable {
  let name: String
  let indices: [TensorIndex]
}
struct FunctionSignaturePayload: Decodable {
  let name: String
  let domain, codomain: MathLexExpression
}
struct CompositionPayload: Decodable { let outer, inner: MathLexExpression }
struct DifferentialPayload: Decodable { let `var`: String }
