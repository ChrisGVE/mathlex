import Foundation
import XCTest

@testable import MathLex

/// Tests for the `toJSON()` and `toJSONPretty()` methods on `MathExpression`.
///
/// Each test verifies one or more of the following properties:
/// - The call succeeds without throwing
/// - The returned string is valid JSON (parseable by `JSONSerialization`)
/// - Key structural fields are present in the JSON object graph
/// - Pretty-printed output contains newlines
///
/// JSON shape mirrors the Rust serde representation (see `docs/WIRE-FORMAT.md`), e.g.:
/// - `{"kind":"Integer","value":42}`
/// - `{"kind":"Variable","value":"x"}`
/// - `{"kind":"Constant","value":{"kind":"Pi"}}`
/// - `{"kind":"Binary","value":{"op":{"kind":"Add"},"left":...,"right":...}}`
final class JSONSerializationTests: XCTestCase {

  // MARK: - Helpers

  /// Decode a JSON string and return the top-level object, or fail the test.
  private func decode(_ json: String, file: StaticString = #file, line: UInt = #line) -> Any? {
    guard let data = json.data(using: .utf8) else {
      XCTFail("JSON string could not be encoded as UTF-8", file: file, line: line)
      return nil
    }
    do {
      return try JSONSerialization.jsonObject(with: data, options: [])
    } catch {
      XCTFail("Invalid JSON: \(error)  —  input: \(json)", file: file, line: line)
      return nil
    }
  }

  /// Decode a node and return its payload, failing unless it has the given kind.
  private func payload(
    of kind: String, in json: String, file: StaticString = #file, line: UInt = #line
  ) -> Any? {
    let node = decode(json, file: file, line: line) as? [String: Any]
    XCTAssertEqual(node?["kind"] as? String, kind, "in \(json)", file: file, line: line)
    return node?["value"]
  }

  /// Return the `kind` of a nested node or operator.
  private func kind(_ value: Any?) -> String? {
    (value as? [String: Any])?["kind"] as? String
  }

  // MARK: - Basic Types

  func testIntegerJSON() throws {
    let expr = try MathExpression.parse("42")
    let json = try expr.toJSON()

    XCTAssertEqual(payload(of: "Integer", in: json) as? Int, 42)
  }

  func testFloatJSON() throws {
    let expr = try MathExpression.parse("3.14")
    let json = try expr.toJSON()

    XCTAssertEqual(payload(of: "Float", in: json) as? Double, 3.14)
  }

  func testVariableJSON() throws {
    let expr = try MathExpression.parse("x")
    let json = try expr.toJSON()

    XCTAssertEqual(payload(of: "Variable", in: json) as? String, "x")
  }

  // MARK: - Operations

  func testBinaryAdditionJSON() throws {
    let expr = try MathExpression.parse("2 + 3")
    let json = try expr.toJSON()

    let binary = payload(of: "Binary", in: json) as? [String: Any]
    XCTAssertEqual(kind(binary?["op"]), "Add")
    XCTAssertEqual(kind(binary?["left"]), "Integer")
    XCTAssertEqual(kind(binary?["right"]), "Integer")
  }

  func testFunctionCallJSON() throws {
    let expr = try MathExpression.parse("sin(x)")
    let json = try expr.toJSON()

    let function = payload(of: "Function", in: json) as? [String: Any]
    XCTAssertEqual(function?["name"] as? String, "sin")
    XCTAssertEqual((function?["args"] as? [Any])?.map(kind), ["Variable"])
  }

  // MARK: - Complex Expressions

  func testPythagoreanIdentityJSON() throws {
    let expr = try MathExpression.parse("sin(x)^2 + cos(x)^2")
    let json = try expr.toJSON()

    let sum = payload(of: "Binary", in: json) as? [String: Any]
    XCTAssertEqual(kind(sum?["op"]), "Add")
    XCTAssertTrue(json.contains("\"sin\""), "JSON must reference 'sin'")
    XCTAssertTrue(json.contains("\"cos\""), "JSON must reference 'cos'")
  }

  func testLatexFractionJSON() throws {
    let expr = try MathExpression.parseLatex(#"\frac{1}{2}"#)
    let json = try expr.toJSON()

    // \frac{1}{2} is a division binary operation
    let fraction = payload(of: "Binary", in: json) as? [String: Any]
    XCTAssertEqual(kind(fraction?["op"]), "Div")
  }

  // MARK: - Pretty Print

  func testPrettyPrintHasNewlines() throws {
    let expr = try MathExpression.parse("x + 1")
    let pretty = try expr.toJSONPretty()

    XCTAssertTrue(
      pretty.contains("\n"),
      "Pretty-printed JSON must contain at least one newline"
    )
  }

  func testPrettyPrintIsValidJSON() throws {
    let expr = try MathExpression.parse("2 * x + 1")
    let pretty = try expr.toJSONPretty()

    XCTAssertNotNil(decode(pretty), "Pretty-printed JSON must be valid JSON")
  }

  func testCompactAndPrettyDecodeSameTopLevelKeys() throws {
    let expr = try MathExpression.parse("x + y")
    let compact = try expr.toJSON()
    let pretty = try expr.toJSONPretty()

    let compactObj = decode(compact) as? [String: Any]
    let prettyObj = decode(pretty) as? [String: Any]

    XCTAssertNotNil(compactObj, "Compact JSON top level must be a dictionary")
    XCTAssertNotNil(prettyObj, "Pretty JSON top level must be a dictionary")

    // Both must share the same top-level keys
    let compactKeys = Set(compactObj.map { Array($0.keys) } ?? [])
    let prettyKeys = Set(prettyObj.map { Array($0.keys) } ?? [])
    XCTAssertEqual(
      compactKeys, prettyKeys, "Compact and pretty JSON must have identical top-level keys")
  }

  // MARK: - Constants

  func testConstantPiJSON() throws {
    let expr = try MathExpression.parse("pi")
    let json = try expr.toJSON()

    XCTAssertEqual(kind(payload(of: "Constant", in: json)), "Pi")
  }

  func testConstantEJSON() throws {
    let expr = try MathExpression.parse("e")
    let json = try expr.toJSON()

    XCTAssertEqual(kind(payload(of: "Constant", in: json)), "E")
  }

  func testConstantNaNJSON() throws {
    let expr = try MathExpression.parse("nan")
    let json = try expr.toJSON()

    // NaN must be encoded as a JSON-safe string value, not a bare NaN literal
    XCTAssertEqual(kind(payload(of: "Constant", in: json)), "NaN")
  }

  // MARK: - Round-trip Batch

  func testBatchRoundTrip() throws {
    let inputs = [
      "x + y",
      "sin(x)",
      "cos(pi)",
      "2^10",
      "log(e)",
    ]

    for input in inputs {
      let expr = try MathExpression.parse(input)
      let json = try expr.toJSON()

      XCTAssertFalse(json.isEmpty, "Batch: '\(input)' produced empty JSON")
      XCTAssertNotNil(decode(json), "Batch: '\(input)' produced invalid JSON")
    }
  }

  // MARK: - Import

  func testFromJSONRestoresExpression() throws {
    for input in ["2 * x + 3", "sin(x)^2", "-inf"] {
      let expr = try MathExpression.parse(input)

      XCTAssertEqual(try MathExpression.fromJSON(expr.toJSON()), expr)
      XCTAssertEqual(try MathExpression.fromJSON(expr.toJSONPretty()), expr)
    }
  }

  func testFromJSONKeepsAnnotations() throws {
    let json = #"{"kind":"Variable","value":"x","annotations":{"entries":{"unit":"m/s"}}}"#

    XCTAssertEqual(try MathExpression.fromJSON(json).toJSON(), json)
  }

  func testFromJSONRejectsInvalidInput() {
    for json in ["", "not json", "{}"] {
      XCTAssertThrowsError(try MathExpression.fromJSON(json)) { error in
        guard case MathLexError.parseError = error else {
          return XCTFail("Expected parseError, got \(error)")
        }
      }
    }
  }
}
