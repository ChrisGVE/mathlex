import Foundation
import MathLex
import XCTest

@testable import NumericSwiftExample

/// Checks the reference decoder and evaluator in `examples/numericswift-integration`
/// against the Rust golden fixtures and against live `toJSON()` output.
final class ExampleDecodingTests: XCTestCase {

  private static let fixtures = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent()  // NumericSwiftExampleTests
    .deletingLastPathComponent()  // Tests
    .deletingLastPathComponent()  // swift
    .deletingLastPathComponent()  // repository root
    .appendingPathComponent("tests/fixtures/serde")

  private func decode(_ json: String) throws -> MathLexExpression {
    try JSONDecoder().decode(MathLexExpression.self, from: Data(json.utf8))
  }

  private func evaluate(_ source: String, _ env: [String: Double] = [:]) throws -> Double {
    let ast = try decode(MathExpression.parse(source).toJSON())
    return try Evaluator().evaluate(ast, env: env)
  }

  // MARK: - Decoding

  func testKindsMatchTheVariantManifest() throws {
    let manifest = try String(
      contentsOf: Self.fixtures.appendingPathComponent("variant_manifest.txt"), encoding: .utf8)
    let variants = manifest.split(whereSeparator: \.isWhitespace).map(String.init)
    XCTAssertEqual(Set(variants), Set(MathLexKind.allCases.map(\.rawValue)))
  }

  func testEveryGoldenFixtureDecodes() throws {
    let files = try FileManager.default
      .contentsOfDirectory(at: Self.fixtures, includingPropertiesForKeys: nil)
      .filter { $0.pathExtension == "json" }
    XCTAssertGreaterThanOrEqual(files.count, MathLexKind.allCases.count)
    for file in files {
      XCTAssertNoThrow(
        try JSONDecoder().decode(MathLexExpression.self, from: Data(contentsOf: file)),
        file.lastPathComponent)
    }
  }

  func testUnitVariants() throws {
    guard case .nabla = try decode(#"{"kind":"Nabla"}"#) else { return XCTFail("Nabla") }
    guard case .emptySet = try decode(#"{"kind":"EmptySet"}"#) else { return XCTFail("EmptySet") }
  }

  func testAnnotationsAreIgnored() throws {
    for annotations in [#"{"entries":{"unit":"meters"}}"#, "{}"] {
      let json = #"{"kind":"Variable","value":"x","annotations":\#(annotations)}"#
      guard case .variable("x") = try decode(json) else { return XCTFail(annotations) }
    }
  }

  func testNonFiniteFloatDecodesAsNil() throws {
    guard case .float(nil) = try decode(#"{"kind":"Float","value":null}"#) else {
      return XCTFail("Expected .float(nil)")
    }
  }

  func testUnknownNamesAreErrors() {
    XCTAssertThrowsError(try decode(#"{"kind":"NoSuchVariant","value":1}"#))
    XCTAssertThrowsError(try decode(#"{"kind":"Constant","value":{"kind":"NoSuchConstant"}}"#))
    XCTAssertThrowsError(try decode(#"{"Integer":42}"#), "format before 0.4.0")
  }

  // MARK: - Parse, encode, decode, evaluate

  func testReadmeExample() throws {
    XCTAssertEqual(try evaluate("sin(x)^2 + cos(x)^2", ["x": .pi / 4]), 1, accuracy: 1e-12)
  }

  func testLogarithms() throws {
    XCTAssertEqual(try evaluate("log(e)"), 1, accuracy: 1e-12)
    XCTAssertEqual(try evaluate("log(8, 2)"), 3, accuracy: 1e-12)
    XCTAssertEqual(try evaluate("log2(8)"), 3, accuracy: 1e-12)
  }

  func testNamesTheParserNormalizes() throws {
    XCTAssertEqual(try evaluate("asin(1)"), .pi / 2, accuracy: 1e-12)
    XCTAssertEqual(try evaluate("acos(1)"), 0, accuracy: 1e-12)
    XCTAssertEqual(try evaluate("atan(1)"), .pi / 4, accuracy: 1e-12)
    XCTAssertEqual(try evaluate("sign(x)", ["x": -3]), -1)
  }

  func testComplexEvaluatorReadsTheSameTree() throws {
    let ast = try decode(MathExpression.parse("i * i + 1").toJSON())
    XCTAssertEqual(try ComplexEvaluator().evaluate(ast).magnitude, 0, accuracy: 1e-12)
  }
}
