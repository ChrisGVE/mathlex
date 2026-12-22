# NumericSwift Integration Example

This directory contains reference Swift code showing how NumericSwift can consume
the JSON AST produced by mathlex.

## Architecture

```
[LaTeX/Text Input] → [mathlex Parser] → [JSON AST] → [Swift Decoder] → [Evaluator] → [Result]
```

1. **mathlex Parser** (Rust) parses a LaTeX or plain-text expression and produces
   an `Expression` AST in memory.
2. **JSON AST** is obtained by calling `expr.toJSON()` on the Swift `MathExpression`
   wrapper, which calls through to the Rust `serde_json` serializer.
3. **Swift Decoder** (`MathLexExpression.swift`) decodes the JSON string into a
   native Swift `MathLexExpression` indirect enum using `JSONDecoder`.
4. **Evaluator** (`Evaluator.swift`) walks the decoded AST and computes a `Double`
   result given a variable binding environment.

## File overview

| File | Purpose |
|------|---------|
| `MathLexExpression.swift` | Swift types mirroring the Rust AST |
| `MathLexExpression+Decodable.swift` | `Decodable` conformance |
| `MathLexExpression+Payloads.swift` | Shapes of the `value` field |
| `Evaluator.swift` | Working `Double` evaluator for numeric expressions |
| `ComplexEvaluator.swift` | Skeleton showing how Complex evaluation would extend the pattern |

## Usage

```swift
import MathLex
import Foundation

// 1. Parse with mathlex
let expr = try MathExpression.parse("sin(x)^2 + cos(x)^2")

// 2. Serialize to JSON
let json = try expr.toJSON()

// 3. Decode to Swift AST
let data = Data(json.utf8)
let ast = try JSONDecoder().decode(MathLexExpression.self, from: data)

// 4. Evaluate with variable bindings
let evaluator = Evaluator()
let result = try evaluator.evaluate(ast, env: ["x": Double.pi / 4])
// result ≈ 1.0
```

## JSON format

Every expression is a JSON object with the variant name in `kind` and its data in
`value`. Operators and constants use the same form:

```json
{
  "kind": "Binary",
  "value": {
    "op": { "kind": "Add" },
    "left": { "kind": "Variable", "value": "x" },
    "right": { "kind": "Integer", "value": 1 }
  }
}
```

Unit variants (`Nabla`, `EmptySet`) have no `value`. A node can also carry
`annotations`; this decoder accepts and ignores them. See `docs/WIRE-FORMAT.md` in
the mathlex repository for the full reference.

The package builds these files as the `NumericSwiftExample` target, and
`swift/Tests/NumericSwiftExampleTests` decodes every golden fixture with them.

## Extending to other numeric types

To evaluate to `Float`, `Decimal`, or a custom number type, copy `Evaluator.swift`
and replace `Double` with your type. Only the leaf conversions and the math
function dispatch need to change — the recursive tree walk is identical.

For complex-number evaluation, see `ComplexEvaluator.swift` for the pattern.
