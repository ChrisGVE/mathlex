//! LatexToken enum definition.

use std::fmt;

/// A LaTeX token representing a lexical element in LaTeX math mode.
#[derive(Debug, Clone, PartialEq)]
pub enum LatexToken {
    // Commands
    /// LaTeX command without backslash (e.g., "frac", "sin", "alpha")
    Command(String),

    // Literals
    /// Number literal (will be parsed as int or float later)
    Number(String),
    /// Single letter variable
    Letter(char),
    /// Explicit constant from \mathrm{e}, \mathrm{i}, \imath, \jmath
    ExplicitConstant(char),
    /// NaN constant from \text{NaN}, \text{nan}, or \mathrm{NaN}
    NaNConstant,

    // Operators
    /// Plus operator (+)
    Plus,
    /// Minus operator (-)
    Minus,
    /// Multiplication operator (*)
    Star,
    /// Division operator (/)
    Slash,
    /// Exponentiation operator (^)
    Caret,
    /// Subscript operator (_)
    Underscore,
    /// Equals operator (=)
    Equals,
    /// Less than operator (<)
    Less,
    /// Greater than operator (>)
    Greater,

    // Delimiters
    /// Left brace ({)
    LBrace,
    /// Right brace (})
    RBrace,
    /// Left parenthesis (()
    LParen,
    /// Right parenthesis ())
    RParen,
    /// Left bracket ([)
    LBracket,
    /// Right bracket (])
    RBracket,
    /// Pipe (|) for absolute value
    Pipe,

    // Environment
    /// Begin environment (\begin{name})
    BeginEnv(String),
    /// End environment (\end{name})
    EndEnv(String),
    /// Ampersand (&) for column separator
    Ampersand,
    /// Double backslash (\\) for row separator
    DoubleBackslash,

    // Special
    /// Comma (,)
    Comma,
    /// Colon (:)
    Colon,
    /// Arrow (\to)
    To,
    /// Infinity (\infty)
    Infty,

    // Multiple integrals
    /// \iint - double integral
    DoubleIntegral,
    /// \iiint - triple integral
    TripleIntegral,
    /// \iiiint - quadruple integral (rare)
    QuadIntegral,

    // Closed integrals
    /// \oint - closed line integral
    ClosedIntegral,
    /// \oiint - closed surface integral
    ClosedSurface,
    /// \oiiint - closed volume integral
    ClosedVolume,

    // Quantifiers
    /// \forall - universal quantifier
    ForAll,
    /// \exists - existential quantifier
    Exists,

    // Logical connectives
    /// \land, \wedge - logical AND
    Land,
    /// \lor, \vee - logical OR
    Lor,
    /// \lnot, \neg - logical NOT
    Lnot,
    /// \implies, \Rightarrow - implication
    Implies,
    /// \iff, \Leftrightarrow - if and only if
    Iff,

    // Membership
    /// \in - element of
    In,
    /// \notin - not element of
    NotIn,

    // Number sets (via \mathbb{X})
    /// \mathbb{N} - natural numbers
    Naturals,
    /// \mathbb{Z} - integers
    Integers,
    /// \mathbb{Q} - rationals
    Rationals,
    /// \mathbb{R} - reals
    Reals,
    /// \mathbb{C} - complex numbers
    Complexes,
    /// \mathbb{H} - quaternions
    Quaternions,

    // Set operations
    /// \cup - union
    Cup,
    /// \cap - intersection
    Cap,
    /// \setminus - set difference
    Setminus,
    /// \triangle, \bigtriangleup - symmetric difference
    Triangle,

    // Set relations
    /// \subset - proper subset
    Subset,
    /// \subseteq - subset or equal
    SubsetEq,
    /// \supset - proper superset
    Superset,
    /// \supseteq - superset or equal
    SupersetEq,

    // Set notation
    /// \emptyset, \varnothing - empty set
    EmptySet,
    /// \mid - set builder separator
    SetMid,
    /// \mathcal{P} - power set
    PowerSet,

    // Vector notation
    /// \mathbf{...} - bold vector notation
    Mathbf,
    /// \boldsymbol{...} - bold symbol
    Boldsymbol,
    /// \vec{...} - arrow vector notation
    Vec,
    /// \overrightarrow{...} - long arrow
    Overrightarrow,
    /// \hat{...} - unit vector (hat)
    Hat,
    /// \underline{...} - underline notation
    Underline,

    // Vector/tensor operations
    /// \cdot used as dot product operator
    Cdot,
    /// \bullet - alternative dot
    Bullet,
    /// \otimes - tensor/outer product
    Otimes,
    /// \wedge - wedge product
    Wedge,
    /// \times - cross product (also for curl: nabla x F)
    Cross,

    // Nabla
    /// \nabla - del/nabla operator
    Nabla,

    // Relations
    /// \sim - similarity relation
    Sim,
    /// \equiv - equivalence relation
    Equiv,
    /// \cong - congruence relation
    Cong,
    /// \approx - approximation relation
    Approx,

    // Composition
    /// \circ - function composition
    Circ,

    /// End of file marker
    Eof,
}

impl fmt::Display for LatexToken {
    /// Writes the token as LaTeX source, for use in error messages.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let source = match self {
            LatexToken::Command(name) => return write_command(f, name),
            LatexToken::Number(digits) => digits,
            LatexToken::Letter(ch) => return write!(f, "{ch}"),
            LatexToken::ExplicitConstant(ch) => return write!(f, "\\mathrm{{{ch}}}"),
            LatexToken::BeginEnv(name) => return write!(f, "\\begin{{{name}}}"),
            LatexToken::EndEnv(name) => return write!(f, "\\end{{{name}}}"),
            LatexToken::NaNConstant => r"\text{NaN}",
            LatexToken::Plus => "+",
            LatexToken::Minus => "-",
            LatexToken::Star => "*",
            LatexToken::Slash => "/",
            LatexToken::Caret => "^",
            LatexToken::Underscore => "_",
            LatexToken::Equals => "=",
            LatexToken::Less => "<",
            LatexToken::Greater => ">",
            LatexToken::LBrace => "{",
            LatexToken::RBrace => "}",
            LatexToken::LParen => "(",
            LatexToken::RParen => ")",
            LatexToken::LBracket => "[",
            LatexToken::RBracket => "]",
            LatexToken::Pipe => "|",
            LatexToken::Ampersand => "&",
            LatexToken::DoubleBackslash => r"\\",
            LatexToken::Comma => ",",
            LatexToken::Colon => ":",
            LatexToken::To => r"\to",
            LatexToken::Infty => r"\infty",
            LatexToken::DoubleIntegral => r"\iint",
            LatexToken::TripleIntegral => r"\iiint",
            LatexToken::QuadIntegral => r"\iiiint",
            LatexToken::ClosedIntegral => r"\oint",
            LatexToken::ClosedSurface => r"\oiint",
            LatexToken::ClosedVolume => r"\oiiint",
            LatexToken::ForAll => r"\forall",
            LatexToken::Exists => r"\exists",
            LatexToken::Land => r"\land",
            LatexToken::Lor => r"\lor",
            LatexToken::Lnot => r"\lnot",
            LatexToken::Implies => r"\implies",
            LatexToken::Iff => r"\iff",
            LatexToken::In => r"\in",
            LatexToken::NotIn => r"\notin",
            LatexToken::Naturals => r"\mathbb{N}",
            LatexToken::Integers => r"\mathbb{Z}",
            LatexToken::Rationals => r"\mathbb{Q}",
            LatexToken::Reals => r"\mathbb{R}",
            LatexToken::Complexes => r"\mathbb{C}",
            LatexToken::Quaternions => r"\mathbb{H}",
            LatexToken::Cup => r"\cup",
            LatexToken::Cap => r"\cap",
            LatexToken::Setminus => r"\setminus",
            LatexToken::Triangle => r"\triangle",
            LatexToken::Subset => r"\subset",
            LatexToken::SubsetEq => r"\subseteq",
            LatexToken::Superset => r"\supset",
            LatexToken::SupersetEq => r"\supseteq",
            LatexToken::EmptySet => r"\emptyset",
            LatexToken::SetMid => r"\mid",
            LatexToken::PowerSet => r"\mathcal{P}",
            LatexToken::Mathbf => r"\mathbf",
            LatexToken::Boldsymbol => r"\boldsymbol",
            LatexToken::Vec => r"\vec",
            LatexToken::Overrightarrow => r"\overrightarrow",
            LatexToken::Hat => r"\hat",
            LatexToken::Underline => r"\underline",
            LatexToken::Cdot => r"\cdot",
            LatexToken::Bullet => r"\bullet",
            LatexToken::Otimes => r"\otimes",
            LatexToken::Wedge => r"\wedge",
            LatexToken::Cross => r"\times",
            LatexToken::Nabla => r"\nabla",
            LatexToken::Sim => r"\sim",
            LatexToken::Equiv => r"\equiv",
            LatexToken::Cong => r"\cong",
            LatexToken::Approx => r"\approx",
            LatexToken::Circ => r"\circ",
            LatexToken::Eof => "end of input",
        };
        f.write_str(source)
    }
}

/// Writes a command name with its backslash.
///
/// The tokenizer stores an unrecognized `\text{word}` as `text_word`, and does
/// the same for `\mathrm`, `\mathbb`, and `\mathcal`. A plain command name
/// never contains an underscore, so the braced form can be restored.
fn write_command(f: &mut fmt::Formatter<'_>, name: &str) -> fmt::Result {
    match name.split_once('_') {
        Some((command, content)) => write!(f, "\\{command}{{{content}}}"),
        None => write!(f, "\\{name}"),
    }
}
