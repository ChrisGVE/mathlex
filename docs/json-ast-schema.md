# mathlex JSON AST Schema

> **This document describes the pre-v0.4.0 (externally-tagged) format and is
> retained for reference only. The canonical wire-format reference for v0.4.0
> and later is [`WIRE-FORMAT.md`](WIRE-FORMAT.md).** The JSON examples in this
> file use the old encoding and are not accepted by v0.4.0 deserializers.

This document describes the JSON representation of the `Expression` AST produced
by mathlex ≤ 0.3.x when compiled with the `serde` feature flag.

## Encoding convention (pre-v0.4.0 — externally tagged)

The pre-v0.4.0 format used serde's default **externally tagged** style. Every
`Expression` value serialized as a single-key JSON object whose key was the
variant name and whose value was the payload:

```json
{ "VariantName": <payload> }
```

Unit variants (those with no fields) serialized as a bare JSON string:

```json
"VariantName"
```

**v0.4.0 changed this.** The current format uses **adjacently-tagged** encoding:

```json
{ "kind": "VariantName", "value": <payload> }
```

Unit variants now serialize as `{ "kind": "VariantName" }` (no `value` field).
Nested enum values (`BinaryOp`, `UnaryOp`, etc.) use the same adjacently-tagged
form instead of bare strings.

See [`WIRE-FORMAT.md`](WIRE-FORMAT.md) for the complete v0.4.0 reference.

Optional fields (`Option<T>`) serialize as `null` when absent or as the value
when present. This behavior is unchanged in v0.4.0.

---

## MathConstant values

All variants serialize as plain strings.

| JSON string   | Meaning                         |
| ------------- | ------------------------------- |
| `"Pi"`        | π ≈ 3.14159…                    |
| `"E"`         | Euler's number e ≈ 2.71828…     |
| `"I"`         | Imaginary unit i (i² = −1); also quaternion basis i |
| `"J"`         | Quaternion basis j (j² = −1)    |
| `"K"`         | Quaternion basis k (k² = −1)    |
| `"Infinity"`  | +∞                              |
| `"NegInfinity"` | −∞                            |
| `"NaN"`       | Not-a-Number (indeterminate)    |

---

## BinaryOp values

| JSON string    | Operator |
| -------------- | -------- |
| `"Add"`        | +        |
| `"Sub"`        | −        |
| `"Mul"`        | ×        |
| `"Div"`        | ÷        |
| `"Pow"`        | ^        |
| `"Mod"`        | %        |
| `"PlusMinus"`  | ±        |
| `"MinusPlus"`  | ∓        |

---

## UnaryOp values

| JSON string   | Operator    | Position |
| ------------- | ----------- | -------- |
| `"Neg"`       | −x          | prefix   |
| `"Pos"`       | +x          | prefix   |
| `"Factorial"` | n!          | postfix  |
| `"Transpose"` | Aᵀ or A'   | postfix  |

---

## InequalityOp values

| JSON string | Relation |
| ----------- | -------- |
| `"Lt"`      | <        |
| `"Le"`      | ≤        |
| `"Gt"`      | >        |
| `"Ge"`      | ≥        |
| `"Ne"`      | ≠        |

---

## LogicalOp values

| JSON string  | Operator |
| ------------ | -------- |
| `"And"`      | ∧        |
| `"Or"`       | ∨        |
| `"Not"`      | ¬        |
| `"Implies"`  | →        |
| `"Iff"`      | ↔        |

---

## RelationOp values

| JSON string    | Relation |
| -------------- | -------- |
| `"Similar"`    | ~        |
| `"Equivalent"` | ≡        |
| `"Congruent"`  | ≅        |
| `"Approx"`     | ≈        |

---

## Direction values

| JSON string | Meaning                   |
| ----------- | ------------------------- |
| `"Left"`    | Approach from below (x⁻)  |
| `"Right"`   | Approach from above (x⁺)  |
| `"Both"`    | Two-sided limit           |

---

## SetOp values

| JSON string      | Operation        |
| ---------------- | ---------------- |
| `"Union"`        | A ∪ B            |
| `"Intersection"` | A ∩ B            |
| `"Difference"`   | A ∖ B            |
| `"SymmetricDiff"`| A △ B            |
| `"CartesianProd"`| A × B            |

---

## SetRelation values

| JSON string    | Relation   |
| -------------- | ---------- |
| `"In"`         | x ∈ S      |
| `"NotIn"`      | x ∉ S      |
| `"Subset"`     | A ⊂ B      |
| `"SubsetEq"`   | A ⊆ B      |
| `"Superset"`   | A ⊃ B      |
| `"SupersetEq"` | A ⊇ B      |

---

## NumberSet values

| JSON string    | Set  |
| -------------- | ---- |
| `"Natural"`    | ℕ    |
| `"Integer"`    | ℤ    |
| `"Rational"`   | ℚ    |
| `"Real"`       | ℝ    |
| `"Complex"`    | ℂ    |
| `"Quaternion"` | ℍ    |

---

## VectorNotation values

| JSON string   | LaTeX notation        |
| ------------- | --------------------- |
| `"Bold"`      | `\mathbf{v}`          |
| `"Arrow"`     | `\vec{v}`             |
| `"Hat"`       | `\hat{v}`             |
| `"Underline"` | `\underline{v}`       |
| `"Plain"`     | no special decoration |

---

## IndexType values

| JSON string | Meaning                      |
| ----------- | ---------------------------- |
| `"Upper"`   | Superscript (contravariant)  |
| `"Lower"`   | Subscript (covariant)        |

---

## Expression variants

### Integer

An integer literal (`i64`).

```json
{ "Integer": 42 }
{ "Integer": -17 }
{ "Integer": 0 }
```

### Float

A finite floating-point literal (`f64`).

```json
{ "Float": 3.14 }
{ "Float": -2.5 }
{ "Float": 1.0e-10 }
```

**Important:** `serde_json` cannot represent non-finite IEEE 754 floats.
`f64::INFINITY`, `f64::NEG_INFINITY`, and `f64::NAN` all serialize to
`{ "Float": null }`. This value cannot round-trip back to the original.
Parsers never emit non-finite floats — use `Constant("Infinity")` or
`Constant("NegInfinity")` instead. If you receive `{ "Float": null }` it
was produced by manual AST construction and should be treated as an error.

### Variable

A symbolic variable name.

```json
{ "Variable": "x" }
{ "Variable": "theta" }
{ "Variable": "x_1" }
```

### Constant

A named mathematical constant.

```json
{ "Constant": "Pi" }
{ "Constant": "E" }
{ "Constant": "Infinity" }
{ "Constant": "NegInfinity" }
```

### Rational

A fraction. Both numerator and denominator are full `Expression` nodes.
Note: parsers emit `Binary { op: "Div", … }` for division. `Rational` is
reserved for symbolic simplification libraries.

```json
{
  "Rational": {
    "numerator": { "Integer": 1 },
    "denominator": { "Integer": 2 }
  }
}
```

### Complex

A complex number `a + bi`. Fields are full `Expression` nodes.
Note: parsers use `Binary` + `Constant("I")`. `Complex` is for simplified form.

```json
{
  "Complex": {
    "real": { "Integer": 3 },
    "imaginary": { "Integer": 4 }
  }
}
```

### Quaternion

A quaternion `a + bi + cj + dk`. Fields are full `Expression` nodes.

```json
{
  "Quaternion": {
    "real": { "Integer": 1 },
    "i": { "Integer": 2 },
    "j": { "Integer": 3 },
    "k": { "Integer": 4 }
  }
}
```

### Binary

A binary operation with an operator and two operands.

```json
{
  "Binary": {
    "op": "Add",
    "left": { "Variable": "x" },
    "right": { "Integer": 1 }
  }
}
```

### Unary

A unary operation with an operator and one operand.

```json
{
  "Unary": {
    "op": "Neg",
    "operand": { "Variable": "x" }
  }
}
```

### Function

A function call with a name and an argument list. The argument list may be
empty.

```json
{
  "Function": {
    "name": "sin",
    "args": [ { "Variable": "x" } ]
  }
}
```

Empty argument list:

```json
{
  "Function": {
    "name": "f",
    "args": []
  }
}
```

### Derivative

An ordinary derivative of order `n` with respect to a variable.

Fields:
- `expr`: the expression being differentiated
- `var`: variable name (string)
- `order`: derivative order (positive integer, `u32`)

```json
{
  "Derivative": {
    "expr": {
      "Function": {
        "name": "sin",
        "args": [ { "Variable": "x" } ]
      }
    },
    "var": "x",
    "order": 1
  }
}
```

### PartialDerivative

A partial derivative. Same fields as `Derivative`.

```json
{
  "PartialDerivative": {
    "expr": { "Variable": "f" },
    "var": "x",
    "order": 1
  }
}
```

### Integral

A definite or indefinite integral.

Fields:
- `integrand`: expression being integrated
- `var`: variable of integration
- `bounds`: `null` for indefinite, or an object with `lower` and `upper`

Indefinite:

```json
{
  "Integral": {
    "integrand": { "Variable": "x" },
    "var": "x",
    "bounds": null
  }
}
```

Definite (∫₀¹ x dx):

```json
{
  "Integral": {
    "integrand": { "Variable": "x" },
    "var": "x",
    "bounds": {
      "lower": { "Integer": 0 },
      "upper": { "Integer": 1 }
    }
  }
}
```

### MultipleIntegral

A double, triple, or higher-dimensional integral.

Fields:
- `dimension`: number of integral signs (`u8`)
- `integrand`: expression being integrated
- `bounds`: `null` or an object `{ "bounds": [ IntegralBounds, … ] }`
- `vars`: array of variable name strings, one per dimension

```json
{
  "MultipleIntegral": {
    "dimension": 2,
    "integrand": { "Variable": "f" },
    "bounds": null,
    "vars": [ "x", "y" ]
  }
}
```

With bounds:

```json
{
  "MultipleIntegral": {
    "dimension": 2,
    "integrand": { "Variable": "f" },
    "bounds": {
      "bounds": [
        { "lower": { "Integer": 0 }, "upper": { "Integer": 1 } },
        { "lower": { "Integer": 0 }, "upper": { "Integer": 2 } }
      ]
    },
    "vars": [ "x", "y" ]
  }
}
```

### ClosedIntegral

A closed contour, surface, or volume integral (∮, ∯, ∰).

Fields:
- `dimension`: 1 = line ∮, 2 = surface ∯, 3 = volume ∰
- `integrand`: expression
- `surface`: optional curve/surface name string, or `null`
- `var`: variable of integration

```json
{
  "ClosedIntegral": {
    "dimension": 1,
    "integrand": { "Variable": "F" },
    "surface": "C",
    "var": "r"
  }
}
```

### Limit

A limit as a variable approaches a value.

Fields:
- `expr`: expression whose limit is taken
- `var`: the approaching variable
- `to`: the value being approached
- `direction`: `"Left"` | `"Right"` | `"Both"`

```json
{
  "Limit": {
    "expr": { "Variable": "f" },
    "var": "x",
    "to": { "Integer": 0 },
    "direction": "Both"
  }
}
```

### Sum

A summation Σ_{index=lower}^{upper} body.

```json
{
  "Sum": {
    "index": "i",
    "lower": { "Integer": 1 },
    "upper": { "Variable": "n" },
    "body": { "Variable": "i" }
  }
}
```

### Product

A product Π_{index=lower}^{upper} body.

```json
{
  "Product": {
    "index": "k",
    "lower": { "Integer": 1 },
    "upper": { "Integer": 10 },
    "body": { "Variable": "k" }
  }
}
```

### Vector

An ordered list of expressions.

```json
{
  "Vector": [
    { "Integer": 1 },
    { "Integer": 2 },
    { "Integer": 3 }
  ]
}
```

Empty vector: `{ "Vector": [] }`

### Matrix

A 2D array of expressions (array of rows, each row an array of expressions).

```json
{
  "Matrix": [
    [ { "Integer": 1 }, { "Integer": 0 } ],
    [ { "Integer": 0 }, { "Integer": 1 } ]
  ]
}
```

### Equation

An equality between two expressions.

```json
{
  "Equation": {
    "left": { "Variable": "x" },
    "right": { "Integer": 5 }
  }
}
```

### Inequality

A relational comparison.

```json
{
  "Inequality": {
    "op": "Lt",
    "left": { "Variable": "x" },
    "right": { "Integer": 0 }
  }
}
```

### ForAll

Universal quantifier ∀x ∈ domain: body.

```json
{
  "ForAll": {
    "variable": "x",
    "domain": { "NumberSetExpr": "Real" },
    "body": { "Variable": "P" }
  }
}
```

Domain-free: `"domain": null`

### Exists

Existential quantifier ∃x: body. `unique: true` means ∃!.

```json
{
  "Exists": {
    "variable": "x",
    "domain": null,
    "body": { "Variable": "P" },
    "unique": false
  }
}
```

### Logical

A logical expression with n-ary operands.

```json
{
  "Logical": {
    "op": "And",
    "operands": [
      { "Variable": "P" },
      { "Variable": "Q" }
    ]
  }
}
```

### MarkedVector

A named vector with an explicit visual notation.

```json
{
  "MarkedVector": {
    "name": "v",
    "notation": "Bold"
  }
}
```

### DotProduct

Inner product u · v.

```json
{
  "DotProduct": {
    "left": { "Variable": "u" },
    "right": { "Variable": "v" }
  }
}
```

### CrossProduct

Cross product u × v.

```json
{
  "CrossProduct": {
    "left": { "Variable": "u" },
    "right": { "Variable": "v" }
  }
}
```

### OuterProduct

Outer (tensor) product u ⊗ v.

```json
{
  "OuterProduct": {
    "left": { "Variable": "u" },
    "right": { "Variable": "v" }
  }
}
```

### Gradient

Gradient of a scalar field: ∇f.

```json
{
  "Gradient": {
    "expr": { "Variable": "f" }
  }
}
```

### Divergence

Divergence of a vector field: ∇·F.

```json
{
  "Divergence": {
    "field": { "Variable": "F" }
  }
}
```

### Curl

Curl of a vector field: ∇×F.

```json
{
  "Curl": {
    "field": { "Variable": "F" }
  }
}
```

### Laplacian

Laplacian of a scalar field: ∇²f.

```json
{
  "Laplacian": {
    "expr": { "Variable": "f" }
  }
}
```

### Nabla

The raw ∇ operator without an operand. Serializes as a bare string.

```json
"Nabla"
```

### Determinant

```json
{
  "Determinant": {
    "matrix": { "Variable": "A" }
  }
}
```

### Trace

```json
{
  "Trace": {
    "matrix": { "Variable": "A" }
  }
}
```

### Rank

```json
{
  "Rank": {
    "matrix": { "Variable": "A" }
  }
}
```

### ConjugateTranspose

Hermitian adjoint A†.

```json
{
  "ConjugateTranspose": {
    "matrix": { "Variable": "A" }
  }
}
```

### MatrixInverse

Matrix inverse A⁻¹.

```json
{
  "MatrixInverse": {
    "matrix": { "Variable": "A" }
  }
}
```

### NumberSetExpr

A standard number set.

```json
{ "NumberSetExpr": "Real" }
{ "NumberSetExpr": "Integer" }
```

### SetOperation

A binary set operation.

```json
{
  "SetOperation": {
    "op": "Union",
    "left": { "Variable": "A" },
    "right": { "Variable": "B" }
  }
}
```

### SetRelationExpr

A set membership or subset relation.

```json
{
  "SetRelationExpr": {
    "relation": "In",
    "element": { "Variable": "x" },
    "set": { "NumberSetExpr": "Real" }
  }
}
```

### SetBuilder

Set-builder notation {x ∈ domain | predicate}.

```json
{
  "SetBuilder": {
    "variable": "x",
    "domain": { "NumberSetExpr": "Real" },
    "predicate": {
      "Inequality": {
        "op": "Gt",
        "left": { "Variable": "x" },
        "right": { "Integer": 0 }
      }
    }
  }
}
```

Domain-free: `"domain": null`

### EmptySet

The empty set ∅. Serializes as a bare string.

```json
"EmptySet"
```

### PowerSet

Power set 𝒫(S).

```json
{
  "PowerSet": {
    "set": { "Variable": "A" }
  }
}
```

### Tensor

A named tensor with indexed notation. Each index has a `name` string and an
`index_type` of `"Upper"` or `"Lower"`.

```json
{
  "Tensor": {
    "name": "T",
    "indices": [
      { "name": "i", "index_type": "Upper" },
      { "name": "j", "index_type": "Lower" }
    ]
  }
}
```

### KroneckerDelta

Kronecker delta δ^i_j.

```json
{
  "KroneckerDelta": {
    "indices": [
      { "name": "i", "index_type": "Upper" },
      { "name": "j", "index_type": "Lower" }
    ]
  }
}
```

### LeviCivita

Levi-Civita symbol ε^{ijk}.

```json
{
  "LeviCivita": {
    "indices": [
      { "name": "i", "index_type": "Upper" },
      { "name": "j", "index_type": "Upper" },
      { "name": "k", "index_type": "Upper" }
    ]
  }
}
```

### FunctionSignature

Function type declaration f: A → B.

```json
{
  "FunctionSignature": {
    "name": "f",
    "domain": { "NumberSetExpr": "Real" },
    "codomain": { "NumberSetExpr": "Real" }
  }
}
```

### Composition

Function composition f ∘ g (outer applied after inner).

```json
{
  "Composition": {
    "outer": { "Variable": "f" },
    "inner": { "Variable": "g" }
  }
}
```

### Differential

A differential form: dx, dy, dt.

```json
{
  "Differential": {
    "var": "x"
  }
}
```

### WedgeProduct

Exterior product of two forms: dx ∧ dy.

```json
{
  "WedgeProduct": {
    "left": { "Differential": { "var": "x" } },
    "right": { "Differential": { "var": "y" } }
  }
}
```

### Relation

A mathematical relation (similarity, equivalence, congruence, approximation).

```json
{
  "Relation": {
    "op": "Similar",
    "left": { "Variable": "a" },
    "right": { "Variable": "b" }
  }
}
```

---

## Edge cases

### Non-finite Float nodes

`serde_json` serializes non-finite `f64` values as `null`. The result is not
round-trippable:

```json
{ "Float": null }
```

This occurs only when an AST is constructed manually with `MathFloat::from(f64::INFINITY)`.
Parsers always use `Constant("Infinity")` / `Constant("NegInfinity")` for
infinity. Treat `{ "Float": null }` as an error in consumer code.

### Empty argument lists (Function)

A zero-argument function is valid and produces an empty JSON array:

```json
{ "Function": { "name": "f", "args": [] } }
```

### Empty Vector and Matrix

```json
{ "Vector": [] }
{ "Matrix": [] }
```

---

## Complete example: sin(x)² + cos(x)²

The expression sin(x)^2 + cos(x)^2 produces:

```json
{
  "Binary": {
    "op": "Add",
    "left": {
      "Binary": {
        "op": "Pow",
        "left": {
          "Function": {
            "name": "sin",
            "args": [ { "Variable": "x" } ]
          }
        },
        "right": { "Integer": 2 }
      }
    },
    "right": {
      "Binary": {
        "op": "Pow",
        "left": {
          "Function": {
            "name": "cos",
            "args": [ { "Variable": "x" } ]
          }
        },
        "right": { "Integer": 2 }
      }
    }
  }
}
```

---

## Swift Codable types

The Swift types that decode the current format, with a numeric evaluator, are in
[`examples/numericswift-integration/`](../examples/numericswift-integration/).
