//! Shared, bounded chat-template formatting for Hierarchos Studio.
//!
//! The desktop Studio binary and the Android Studio native library include
//! this same source file, so both format conversations with identical bytes.
//!
//! Supported subset (documented in MODELS.md):
//! * literal text, comments `{# ... #}`, output `{{ expression }}`
//! * `{% for name in messages %}...{% endfor %}` (iterates conversations)
//! * `{% if condition %}...{% elif condition %}...{% else %}...{% endif %}`
//! * whitespace-control markers on any tag (`{{-`, `-}}`, `{%-`, `-%}`, `{#-`, `-#}`)
//! * expressions: single or double quoted string literals with escapes,
//!   non-negative integer literals, `true`/`false`/`none`, message fields
//!   (`message.role`, `message['content']`), `messages[index]` (negative indexes
//!   count from the end), `loop.first`, `loop.last`, `loop.index`,
//!   `loop.index0`, `loop.length`, `add_generation_prompt`, `bos_token`,
//!   `eos_token`, `unk_token`, `pad_token`, `+` and `~` concatenation,
//!   `== != < <= > >=`, `in`, `and`, `or`, `not`, `is defined`,
//!   `is not defined` and parentheses.
//!
//! Filters, function calls, macros, `set`, includes, nested item access beyond
//! message fields and other Jinja features are rejected with a clear error.
//! This module does not claim general Jinja compatibility; callers offer raw
//! completion mode when a package template is unsupported.

const MAX_TEMPLATE_BYTES: usize = 64 * 1024;
const MAX_EXPR_BYTES: usize = 4096;
const MAX_DEPTH: usize = 12;
const MAX_NODES: usize = 8192;
const MAX_MESSAGES: usize = 512;
const MAX_MESSAGE_BYTES: usize = 1024 * 1024;
const MAX_RENDER_BYTES: usize = 4 * 1024 * 1024;
const MAX_STEPS: usize = 1_000_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TemplateTokens {
    pub bos: String,
    pub eos: String,
    pub unk: String,
    pub pad: String,
}

/// Chat metadata read from an optional `tokenizer_config.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChatMetadata {
    /// Template source, only when the supported subset parsed it.
    pub template: Option<String>,
    pub tokens: TemplateTokens,
    /// Whether the file carried a chat template at all.
    pub present: bool,
    /// Human-readable status shown in both applications.
    pub note: String,
}

fn push_text(out: &mut String, text: &str) -> Result<(), String> {
    if out.len().saturating_add(text.len()) > MAX_RENDER_BYTES {
        return Err(format!(
            "Rendered prompt exceeds {} MiB",
            MAX_RENDER_BYTES / (1024 * 1024)
        ));
    }
    out.push_str(text);
    Ok(())
}

#[derive(Clone, Debug)]
enum Piece {
    Text(String),
    Expr(String),
    Stmt(String),
}

fn lex_template(src: &str) -> Result<Vec<Piece>, String> {
    if src.is_empty() {
        return Err("Template is empty".into());
    }
    if src.len() > MAX_TEMPLATE_BYTES {
        return Err(format!(
            "Template exceeds {} KiB",
            MAX_TEMPLATE_BYTES / 1024
        ));
    }
    let bytes = src.as_bytes();
    let mut pieces = Vec::new();
    let mut i = 0usize;
    let mut text_start = 0usize;
    let mut trim_next = false;
    let mut nodes = 0usize;
    let push_text = |pieces: &mut Vec<Piece>, text: &str, nodes: &mut usize| -> Result<(), String> {
        if text.is_empty() {
            return Ok(());
        }
        *nodes += 1;
        if *nodes > MAX_NODES {
            return Err("Template has too many parts".into());
        }
        pieces.push(Piece::Text(text.to_owned()));
        Ok(())
    };
    while i < bytes.len() {
        if bytes[i] == b'{' && i + 1 < bytes.len() && matches!(bytes[i + 1], b'{' | b'%' | b'#') {
            let kind = bytes[i + 1];
            let mut text = &src[text_start..i];
            let mut j = i + 2;
            let mut open_trim = false;
            if j < bytes.len() && bytes[j] == b'-' {
                open_trim = true;
                j += 1;
            }
            let close: &[u8] = match kind {
                b'{' => b"}}",
                b'%' => b"%}",
                _ => b"#}",
            };
            let mut k = j;
            let mut end = None;
            while k + 1 < bytes.len() {
                if bytes[k] == close[0] && bytes[k + 1] == close[1] {
                    end = Some(k);
                    break;
                }
                k += 1;
            }
            let end = end.ok_or_else(|| format!("Unclosed template tag at byte {i}"))?;
            if open_trim {
                text = text.trim_end();
            }
            if trim_next {
                text = text.trim_start();
            }
            push_text(&mut pieces, text, &mut nodes)?;
            let mut body = &src[j..end];
            let mut close_trim = false;
            if body.ends_with('-') {
                close_trim = true;
                body = &body[..body.len() - 1];
            }
            if kind != b'#' {
                if body.len() > MAX_EXPR_BYTES {
                    return Err(format!("Template tag exceeds {MAX_EXPR_BYTES} bytes"));
                }
                let body = body.trim();
                if body.is_empty() {
                    return Err(format!("Empty template tag at byte {i}"));
                }
                nodes += 1;
                if nodes > MAX_NODES {
                    return Err("Template has too many parts".into());
                }
                pieces.push(if kind == b'{' {
                    Piece::Expr(body.to_owned())
                } else {
                    Piece::Stmt(body.to_owned())
                });
            }
            trim_next = close_trim;
            i = end + 2;
            text_start = i;
        } else {
            i += 1;
        }
    }
    let mut tail = &src[text_start..];
    if trim_next {
        tail = tail.trim_start();
    }
    push_text(&mut pieces, tail, &mut nodes)?;
    Ok(pieces)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum UnOp {
    Not,
    Neg,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BinOp {
    Add,
    Concat,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
    And,
    Or,
}

#[derive(Clone, Debug)]
enum Expr {
    Str(String),
    Int(i64),
    Bool(bool),
    None,
    Var(String),
    Attr(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    IsDefined(Box<Expr>, bool),
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Str(String),
    Int(i64),
    Ident(String),
    Op(&'static str),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Dot,
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_continue(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn lex_expr(src: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut toks = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '\'' || c == '"' {
            let quote = c;
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < chars.len() {
                let ch = chars[i];
                i += 1;
                if ch == quote {
                    closed = true;
                    break;
                }
                if ch == '\\' {
                    if i >= chars.len() {
                        return Err("Unterminated escape in template string".into());
                    }
                    let e = chars[i];
                    i += 1;
                    match e {
                        'n' => s.push('\n'),
                        't' => s.push('\t'),
                        'r' => s.push('\r'),
                        '\\' => s.push('\\'),
                        '\'' => s.push('\''),
                        '"' => s.push('"'),
                        '0' => s.push('\0'),
                        other => {
                            return Err(format!("Unsupported string escape \\{other} in template"))
                        }
                    }
                } else {
                    s.push(ch);
                }
            }
            if !closed {
                return Err("Unclosed string literal in template expression".into());
            }
            toks.push(Tok::Str(s));
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            let mut value = 0i64;
            while i < chars.len() && chars[i].is_ascii_digit() {
                value = value
                    .checked_mul(10)
                    .and_then(|v| v.checked_add((chars[i] as u8 - b'0') as i64))
                    .ok_or("Integer literal is too large in template")?;
                i += 1;
            }
            if start == i {
                return Err("Invalid integer literal in template".into());
            }
            if i < chars.len() && (chars[i].is_alphabetic() || chars[i] == '_') {
                return Err("Invalid identifier after integer in template".into());
            }
            toks.push(Tok::Int(value));
            continue;
        }
        if is_ident_start(c) {
            let start = i;
            i += 1;
            while i < chars.len() && is_ident_continue(chars[i]) {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            toks.push(Tok::Ident(word));
            continue;
        }
        let next = chars.get(i + 1).copied();
        let two = match (c, next) {
            ('=', Some('=')) => Some("=="),
            ('!', Some('=')) => Some("!="),
            ('<', Some('=')) => Some("<="),
            ('>', Some('=')) => Some(">="),
            _ => None,
        };
        if let Some(op) = two {
            toks.push(Tok::Op(op));
            i += 2;
            continue;
        }
        match c {
            '+' => toks.push(Tok::Op("+")),
            '-' => toks.push(Tok::Op("-")),
            '~' => toks.push(Tok::Op("~")),
            '<' => toks.push(Tok::Op("<")),
            '>' => toks.push(Tok::Op(">")),
            '(' => toks.push(Tok::LParen),
            ')' => toks.push(Tok::RParen),
            '[' => toks.push(Tok::LBracket),
            ']' => toks.push(Tok::RBracket),
            '.' => toks.push(Tok::Dot),
            '=' => return Err("Unexpected `=` in template expression; use `==`".into()),
            '|' => return Err("Template filters (`|`) are not supported".into()),
            other => return Err(format!("Unsupported character `{other}` in template expression")),
        }
        i += 1;
    }
    Ok(toks)
}

struct ExprParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl ExprParser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn is_word(&self, word: &str) -> bool {
        matches!(self.peek(), Some(Tok::Ident(w)) if w == word)
    }
    fn eat_word(&mut self, word: &str) -> bool {
        if self.is_word(word) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_and()?;
        while self.eat_word("or") {
            let right = self.parse_and()?;
            left = Expr::Binary(BinOp::Or, Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_not()?;
        while self.eat_word("and") {
            let right = self.parse_not()?;
            left = Expr::Binary(BinOp::And, Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_not(&mut self) -> Result<Expr, String> {
        if self.eat_word("not") {
            let inner = self.parse_not()?;
            return Ok(Expr::Unary(UnOp::Not, Box::new(inner)));
        }
        self.parse_compare()
    }
    fn parse_compare(&mut self) -> Result<Expr, String> {
        let left = self.parse_concat()?;
        if self.eat_word("is") {
            let negated = self.eat_word("not");
            if !self.eat_word("defined") {
                return Err("Only `is defined` and `is not defined` tests are supported".into());
            }
            return Ok(Expr::IsDefined(Box::new(left), negated));
        }
        if self.eat_word("not") {
            if self.eat_word("in") {
                let right = self.parse_concat()?;
                return Ok(Expr::Binary(BinOp::NotIn, Box::new(left), Box::new(right)));
            }
            return Err("Unexpected `not` in comparison".into());
        }
        let op = match self.peek() {
            Some(Tok::Op("==")) => Some(BinOp::Eq),
            Some(Tok::Op("!=")) => Some(BinOp::Ne),
            Some(Tok::Op("<")) => Some(BinOp::Lt),
            Some(Tok::Op("<=")) => Some(BinOp::Le),
            Some(Tok::Op(">")) => Some(BinOp::Gt),
            Some(Tok::Op(">=")) => Some(BinOp::Ge),
            Some(Tok::Ident(w)) if w == "in" => Some(BinOp::In),
            _ => None,
        };
        if let Some(op) = op {
            self.pos += 1;
            let right = self.parse_concat()?;
            return Ok(Expr::Binary(op, Box::new(left), Box::new(right)));
        }
        Ok(left)
    }
    fn parse_concat(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Op("+")) => BinOp::Add,
                Some(Tok::Op("~")) => BinOp::Concat,
                _ => break,
            };
            self.pos += 1;
            let right = self.parse_unary()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_unary(&mut self) -> Result<Expr, String> {
        if matches!(self.peek(), Some(Tok::Op("-"))) {
            self.pos += 1;
            let inner = self.parse_unary()?;
            return Ok(Expr::Unary(UnOp::Neg, Box::new(inner)));
        }
        self.parse_postfix()
    }
    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut value = self.parse_primary()?;
        loop {
            match self.peek() {
                Some(Tok::Dot) => {
                    self.pos += 1;
                    match self.next() {
                        Some(Tok::Ident(name)) => {
                            value = Expr::Attr(Box::new(value), name);
                        }
                        _ => return Err("Expected a field name after `.` in template".into()),
                    }
                }
                Some(Tok::LBracket) => {
                    self.pos += 1;
                    let index = self.parse_or()?;
                    match self.next() {
                        Some(Tok::RBracket) => {
                            value = Expr::Index(Box::new(value), Box::new(index));
                        }
                        _ => return Err("Expected `]` in template expression".into()),
                    }
                }
                Some(Tok::LParen) => {
                    return Err("Function calls are not supported in chat templates".into())
                }
                _ => break,
            }
        }
        Ok(value)
    }
    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(Tok::Str(s)) => Ok(Expr::Str(s)),
            Some(Tok::Int(n)) => Ok(Expr::Int(n)),
            Some(Tok::Ident(name)) => match name.as_str() {
                "true" | "True" => Ok(Expr::Bool(true)),
                "false" | "False" => Ok(Expr::Bool(false)),
                "none" | "None" => Ok(Expr::None),
                _ => Ok(Expr::Var(name)),
            },
            Some(Tok::LParen) => {
                let inner = self.parse_or()?;
                match self.next() {
                    Some(Tok::RParen) => Ok(inner),
                    _ => Err("Expected `)` in template expression".into()),
                }
            }
            Some(other) => Err(format!("Unexpected token {other:?} in template expression")),
            None => Err("Unexpected end of template expression".into()),
        }
    }
}

fn parse_expr(src: &str) -> Result<Expr, String> {
    let toks = lex_expr(src)?;
    if toks.is_empty() {
        return Err("Empty template expression".into());
    }
    let mut parser = ExprParser { toks, pos: 0 };
    let expr = parser.parse_or()?;
    if parser.pos != parser.toks.len() {
        return Err(format!(
            "Unsupported syntax in template expression near token {:?}",
            parser.toks[parser.pos]
        ));
    }
    Ok(expr)
}

#[derive(Clone, Debug)]
enum Node {
    Text(String),
    Expr(Expr),
    For { var: String, iter: Expr, body: Vec<Node> },
    If { branches: Vec<(Expr, Vec<Node>)>, otherwise: Vec<Node> },
}

struct TemplateParser {
    pieces: Vec<Piece>,
    pos: usize,
    nodes: usize,
}

impl TemplateParser {
    fn bump_nodes(&mut self) -> Result<(), String> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return Err("Template has too many nodes".into());
        }
        Ok(())
    }
    fn parse_nodes(
        &mut self,
        stops: &[&str],
        depth: usize,
    ) -> Result<(Vec<Node>, Option<String>), String> {
        if depth > MAX_DEPTH {
            return Err("Template nesting is too deep".into());
        }
        let mut nodes = Vec::new();
        while let Some(piece) = self.pieces.get(self.pos).cloned() {
            match piece {
                Piece::Text(text) => {
                    self.pos += 1;
                    self.bump_nodes()?;
                    nodes.push(Node::Text(text));
                }
                Piece::Expr(body) => {
                    self.pos += 1;
                    self.bump_nodes()?;
                    nodes.push(Node::Expr(parse_expr(&body)?));
                }
                Piece::Stmt(body) => {
                    let word = body.split_whitespace().next().unwrap_or("");
                    if stops.contains(&word) {
                        self.pos += 1;
                        return Ok((nodes, Some(body)));
                    }
                    self.pos += 1;
                    let rest = body[word.len()..].trim();
                    match word {
                        "for" => {
                            let mut parts = rest.splitn(3, char::is_whitespace);
                            let var = parts.next().unwrap_or("").to_owned();
                            let kw = parts.next().unwrap_or("");
                            let iter_src = parts.next().unwrap_or("").trim();
                            if !is_ident_start_check(&var) || kw != "in" || iter_src.is_empty() {
                                return Err(format!(
                                    "Unsupported `for` statement `{{% {body} %}}`; only `for name in messages` is supported"
                                ));
                            }
                            if matches!(
                                var.as_str(),
                                "messages"
                                    | "loop"
                                    | "add_generation_prompt"
                                    | "bos_token"
                                    | "eos_token"
                                    | "unk_token"
                                    | "pad_token"
                                    | "true"
                                    | "false"
                                    | "none"
                            ) {
                                return Err(format!("Reserved loop variable `{var}` in template"));
                            }
                            let iter = parse_expr(iter_src)?;
                            let (body_nodes, stop) = self.parse_nodes(&["endfor"], depth + 1)?;
                            match stop {
                                Some(tag) if tag.trim() == "endfor" => {}
                                Some(tag) => return Err(format!("Unexpected `{{% {tag} %}}`")),
                                None => return Err("Unclosed `for` in chat template".into()),
                            }
                            self.bump_nodes()?;
                            nodes.push(Node::For { var, iter, body: body_nodes });
                        }
                        "if" => {
                            if rest.is_empty() {
                                return Err("Empty `if` condition in chat template".into());
                            }
                            let mut branches = Vec::new();
                            let mut condition = parse_expr(rest)?;
                            let mut otherwise = Vec::new();
                            loop {
                                let (body_nodes, stop) =
                                    self.parse_nodes(&["elif", "else", "endif"], depth + 1)?;
                                branches.push((condition, body_nodes));
                                let Some(tag) = stop else {
                                    return Err("Unclosed `if` in chat template".into());
                                };
                                let tag_word = tag.split_whitespace().next().unwrap_or("");
                                let tag_rest = tag[tag_word.len()..].trim();
                                match tag_word {
                                    "endif" => {
                                        if !tag_rest.is_empty() {
                                            return Err("Unexpected text after `endif`".into());
                                        }
                                        break;
                                    }
                                    "else" => {
                                        if !tag_rest.is_empty() {
                                            return Err("Unexpected text after `else`".into());
                                        }
                                        let (else_nodes, stop) =
                                            self.parse_nodes(&["endif"], depth + 1)?;
                                        otherwise = else_nodes;
                                        match stop {
                                            Some(end) if end.trim() == "endif" => break,
                                            _ => return Err("Unclosed `else` in chat template".into()),
                                        }
                                    }
                                    "elif" => {
                                        if tag_rest.is_empty() {
                                            return Err("Empty `elif` condition".into());
                                        }
                                        condition = parse_expr(tag_rest)?;
                                    }
                                    other => return Err(format!("Unexpected tag `{other}`")),
                                }
                            }
                            self.bump_nodes()?;
                            nodes.push(Node::If { branches, otherwise });
                        }
                        "elif" | "else" | "endif" | "endfor" => {
                            return Err(format!("Unexpected `{{% {body} %}}` in chat template"));
                        }
                        other => {
                            return Err(format!(
                                "Unsupported chat template statement `{other}`; this application supports loops, conditionals and expressions only"
                            ));
                        }
                    }
                }
            }
        }
        Ok((nodes, None))
    }
}

fn is_ident_start_check(word: &str) -> bool {
    let mut chars = word.chars();
    match chars.next() {
        Some(c) if is_ident_start(c) => chars.all(is_ident_continue),
        _ => false,
    }
}

#[derive(Clone, Debug)]
pub struct ChatTemplate {
    nodes: Vec<Node>,
}

#[derive(Clone, Copy, Debug)]
struct LoopInfo {
    index0: usize,
    length: usize,
}

struct Ctx<'a> {
    messages: &'a [ChatMessage],
    tokens: &'a TemplateTokens,
    add_generation_prompt: bool,
    loop_vars: Option<LoopInfo>,
    var: Option<(&'a str, usize)>,
}

#[derive(Clone, Debug)]
enum Value {
    Str(String),
    Int(i64),
    Bool(bool),
    None,
    Message(usize),
    Messages,
    Loop(LoopInfo),
}

impl Value {
    fn kind(&self) -> &'static str {
        match self {
            Value::Str(_) => "string",
            Value::Int(_) => "integer",
            Value::Bool(_) => "boolean",
            Value::None => "none",
            Value::Message(_) => "message",
            Value::Messages => "messages",
            Value::Loop(_) => "loop",
        }
    }
    fn truthy(&self) -> Result<bool, String> {
        match self {
            Value::Str(s) => Ok(!s.is_empty()),
            Value::Int(n) => Ok(*n != 0),
            Value::Bool(b) => Ok(*b),
            Value::None => Ok(false),
            other => Err(format!("Cannot use a {} as a condition", other.kind())),
        }
    }
    fn render_text(&self) -> Result<String, String> {
        match self {
            Value::Str(s) => Ok(s.clone()),
            Value::Int(n) => Ok(n.to_string()),
            Value::Bool(b) => Ok(if *b { "True".into() } else { "False".into() }),
            Value::None => Ok("None".into()),
            other => Err(format!("Cannot render a {} in a chat template", other.kind())),
        }
    }
    fn equals(&self, other: &Value) -> Result<bool, String> {
        Ok(match (self, other) {
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::None, Value::None) => true,
            (Value::Str(_), _)
            | (Value::Int(_), _)
            | (Value::Bool(_), _)
            | (Value::None, _) => false,
            _ => return Err("Comparison of non-scalar values is not supported".into()),
        })
    }
}

fn message_field<'a>(messages: &'a [ChatMessage], index: usize, field: &str) -> Result<Option<Value>, String> {
    let message = messages
        .get(index)
        .ok_or_else(|| format!("Message index {index} is outside the conversation"))?;
    Ok(match field {
        "role" => Some(Value::Str(message.role.clone())),
        "content" => Some(Value::Str(message.content.clone())),
        _ => None,
    })
}

fn lookup(expr: &Expr, ctx: &Ctx) -> Result<Option<Value>, String> {
    match expr {
        Expr::Str(s) => Ok(Some(Value::Str(s.clone()))),
        Expr::Int(n) => Ok(Some(Value::Int(*n))),
        Expr::Bool(b) => Ok(Some(Value::Bool(*b))),
        Expr::None => Ok(Some(Value::None)),
        Expr::Var(name) => Ok(Some(match name.as_str() {
            "messages" => Value::Messages,
            "loop" => match ctx.loop_vars {
                Some(info) => Value::Loop(info),
                None => return Ok(None),
            },
            "add_generation_prompt" => Value::Bool(ctx.add_generation_prompt),
            "bos_token" => Value::Str(ctx.tokens.bos.clone()),
            "eos_token" => Value::Str(ctx.tokens.eos.clone()),
            "unk_token" => Value::Str(ctx.tokens.unk.clone()),
            "pad_token" => Value::Str(ctx.tokens.pad.clone()),
            other => match ctx.var {
                Some((var, index)) if var == other => Value::Message(index),
                Some(_) => return Ok(None),
                None => return Ok(None),
            },
        })),
        Expr::Attr(base, name) => {
            let Some(value) = lookup(base, ctx)? else {
                return Ok(None);
            };
            Ok(match value {
                Value::Message(index) => message_field(ctx.messages, index, name)?,
                Value::Loop(info) => Some(match name.as_str() {
                    "first" => Value::Bool(info.index0 == 0),
                    "last" => Value::Bool(info.index0 + 1 == info.length),
                    "index" => Value::Int((info.index0 + 1) as i64),
                    "index0" => Value::Int(info.index0 as i64),
                    "length" => Value::Int(info.length as i64),
                    _ => return Err(format!("Unknown loop field `{name}`")),
                }),
                Value::Messages => match name.as_str() {
                    "length" => Some(Value::Int(ctx.messages.len() as i64)),
                    _ => return Err(format!("Unknown messages field `{name}`")),
                },
                other => {
                    return Err(format!(
                        "Field `{name}` is not available on a {} value",
                        other.kind()
                    ))
                }
            })
        }
        Expr::Index(base, index) => {
            let Some(value) = lookup(base, ctx)? else {
                return Ok(None);
            };
            match value {
                Value::Messages => {
                    let Some(Value::Int(raw)) = lookup(index, ctx)? else {
                        return Err("Template index must be an integer".into());
                    };
                    let len = ctx.messages.len() as i64;
                    let adjusted = if raw < 0 { len + raw } else { raw };
                    if adjusted < 0 || adjusted >= len {
                        return Ok(None);
                    }
                    Ok(Some(Value::Message(adjusted as usize)))
                }
                Value::Message(message_index) => {
                    let Some(Value::Str(field)) = lookup(index, ctx)? else {
                        return Err("Message index must be a string field name".into());
                    };
                    message_field(ctx.messages, message_index, &field)
                }
                other => Err(format!("Cannot index a {} value in template", other.kind())),
            }
        }
        Expr::Unary(op, inner) => {
            let Some(value) = lookup(inner, ctx)? else {
                return Ok(None);
            };
            Ok(Some(match op {
                UnOp::Not => Value::Bool(!value.truthy()?),
                UnOp::Neg => match value {
                    Value::Int(n) => Value::Int(
                        n.checked_neg()
                            .ok_or("Integer negation overflow in template")?,
                    ),
                    other => {
                        return Err(format!("Cannot negate a {} value in template", other.kind()))
                    }
                },
            }))
        }
        Expr::Binary(BinOp::And, left, right) => {
            let Some(l) = lookup(left, ctx)? else {
                return Ok(None);
            };
            if !l.truthy()? {
                return Ok(Some(Value::Bool(false)));
            }
            let Some(r) = lookup(right, ctx)? else {
                return Ok(None);
            };
            Ok(Some(Value::Bool(r.truthy()?)))
        }
        Expr::Binary(BinOp::Or, left, right) => {
            let Some(l) = lookup(left, ctx)? else {
                return Ok(None);
            };
            if l.truthy()? {
                return Ok(Some(Value::Bool(true)));
            }
            let Some(r) = lookup(right, ctx)? else {
                return Ok(None);
            };
            Ok(Some(Value::Bool(r.truthy()?)))
        }
        Expr::Binary(op, left, right) => {
            let Some(l) = lookup(left, ctx)? else {
                return Ok(None);
            };
            let Some(r) = lookup(right, ctx)? else {
                return Ok(None);
            };
            Ok(Some(match op {
                BinOp::Add => match (l, r) {
                    (Value::Str(a), Value::Str(b)) => {
                        let mut joined = a;
                        if joined.len().saturating_add(b.len()) > MAX_RENDER_BYTES {
                            return Err("Template string exceeds render bound".into());
                        }
                        joined.push_str(&b);
                        Value::Str(joined)
                    }
                    (Value::Int(a), Value::Int(b)) => Value::Int(
                        a.checked_add(b).ok_or("Integer addition overflow in template")?,
                    ),
                    (a, b) => {
                        return Err(format!(
                            "Cannot add {} and {} values in template; use `~` for text",
                            a.kind(),
                            b.kind()
                        ))
                    }
                },
                BinOp::Concat => {
                    let a = l.render_text()?;
                    let b = r.render_text()?;
                    let mut joined = a;
                    if joined.len().saturating_add(b.len()) > MAX_RENDER_BYTES {
                        return Err("Template string exceeds render bound".into());
                    }
                    joined.push_str(&b);
                    Value::Str(joined)
                }
                BinOp::Eq => Value::Bool(l.equals(&r)?),
                BinOp::Ne => Value::Bool(!l.equals(&r)?),
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => match (&l, &r) {
                    (Value::Int(a), Value::Int(b)) => Value::Bool(match op {
                        BinOp::Lt => a < b,
                        BinOp::Le => a <= b,
                        BinOp::Gt => a > b,
                        _ => a >= b,
                    }),
                    (Value::Str(a), Value::Str(b)) => Value::Bool(match op {
                        BinOp::Lt => a < b,
                        BinOp::Le => a <= b,
                        BinOp::Gt => a > b,
                        _ => a >= b,
                    }),
                    (a, b) => {
                        return Err(format!(
                            "Cannot compare {} and {} values in template",
                            a.kind(),
                            b.kind()
                        ))
                    }
                },
                BinOp::In | BinOp::NotIn => {
                    let found = match (&l, &r) {
                        (Value::Str(a), Value::Str(b)) => b.contains(a.as_str()),
                        (a, b) => {
                            return Err(format!(
                                "`in` is only supported for text values, not {} in {}",
                                a.kind(),
                                b.kind()
                            ))
                        }
                    };
                    Value::Bool(if *op == BinOp::In { found } else { !found })
                }
                BinOp::And | BinOp::Or => unreachable!(),
            }))
        }
        Expr::IsDefined(inner, negated) => {
            let defined = lookup(inner, ctx)?.is_some();
            Ok(Some(Value::Bool(if *negated { !defined } else { defined })))
        }
    }
}

fn eval(expr: &Expr, ctx: &Ctx) -> Result<Value, String> {
    lookup(expr, ctx)?
        .ok_or_else(|| "Undefined value in chat template expression".to_string())
}

fn render_nodes(
    nodes: &[Node],
    ctx: &Ctx,
    out: &mut String,
    steps: &mut usize,
) -> Result<(), String> {
    for node in nodes {
        *steps += 1;
        if *steps > MAX_STEPS {
            return Err(format!(
                "Chat template exceeded its evaluation limit of {MAX_STEPS} steps (reduce nested loops or messages)"
            ));
        }
        match node {
            Node::Text(text) => push_text(out, text)?,
            Node::Expr(expr) => {
                let value = eval(expr, ctx)?;
                let text = value.render_text()?;
                push_text(out, &text)?;
            }
            Node::For { var, iter, body } => {
                let value = eval(iter, ctx)?;
                let len = match value {
                    Value::Messages => ctx.messages.len(),
                    other => {
                        return Err(format!(
                            "Loop iterable must be `messages`, not {}",
                            other.kind()
                        ))
                    }
                };
                for index0 in 0..len {
                    let inner = Ctx {
                        loop_vars: Some(LoopInfo {
                            index0,
                            length: len,
                        }),
                        var: Some((var.as_str(), index0)),
                        ..*ctx
                    };
                    render_nodes(body, &inner, out, steps)?;
                }
            }
            Node::If { branches, otherwise } => {
                let mut matched = false;
                for (condition, body) in branches {
                    if eval(condition, ctx)?.truthy()? {
                        render_nodes(body, ctx, out, steps)?;
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    render_nodes(otherwise, ctx, out, steps)?;
                }
            }
        }
    }
    Ok(())
}

fn validate_role(role: &str) -> Result<(), String> {
    if role.is_empty() || role.len() > 32 {
        return Err("Message role must be 1 to 32 characters".into());
    }
    if !role
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(format!(
            "Unsupported message role `{role}`; use letters, digits, `_` or `-`"
        ));
    }
    Ok(())
}

impl ChatTemplate {
    pub fn parse(source: &str) -> Result<Self, String> {
        let pieces = lex_template(source)?;
        let mut parser = TemplateParser {
            pieces,
            pos: 0,
            nodes: 0,
        };
        let (nodes, stop) = parser.parse_nodes(&[], 0)?;
        if let Some(tag) = stop {
            return Err(format!("Unexpected tag `{{% {tag} %}}`"));
        }
        if parser.pos != parser.pieces.len() {
            return Err("Template parser did not consume the whole template".into());
        }
        Ok(Self { nodes })
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        tokens: &TemplateTokens,
    ) -> Result<String, String> {
        if messages.is_empty() {
            return Err("Conversation has no messages".into());
        }
        if messages.len() > MAX_MESSAGES {
            return Err(format!("Conversation exceeds {MAX_MESSAGES} messages"));
        }
        for message in messages {
            validate_role(&message.role)?;
            if message.content.len() > MAX_MESSAGE_BYTES {
                return Err(format!(
                    "Message content exceeds {} MiB",
                    MAX_MESSAGE_BYTES / (1024 * 1024)
                ));
            }
            if message.content.contains('\0') {
                return Err("Message content contains a NUL character".into());
            }
        }
        let mut out = String::new();
        let ctx = Ctx {
            messages,
            tokens,
            add_generation_prompt,
            loop_vars: None,
            var: None,
        };
        let mut steps = 0usize;
        render_nodes(&self.nodes, &ctx, &mut out, &mut steps)?;
        Ok(out)
    }
}

fn token_string(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Object(map) => map
            .get("content")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_owned(),
        _ => String::new(),
    }
}

/// Read chat-template metadata from `tokenizer_config.json` bytes.
///
/// A missing template is normal for base completion models. A template that is
/// present but uses unsupported syntax is reported with a note and no template,
/// so callers expose raw completion mode instead of guessing formatting.
pub fn parse_tokenizer_config(bytes: &[u8]) -> Result<ChatMetadata, String> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("tokenizer_config.json is not valid JSON: {e}"))?;
    if !value.is_object() {
        return Err("tokenizer_config.json must contain a JSON object".into());
    }
    let tokens = TemplateTokens {
        bos: value.get("bos_token").map(token_string).unwrap_or_default(),
        eos: value.get("eos_token").map(token_string).unwrap_or_default(),
        unk: value.get("unk_token").map(token_string).unwrap_or_default(),
        pad: value.get("pad_token").map(token_string).unwrap_or_default(),
    };
    let raw = match value.get("chat_template") {
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(serde_json::Value::Array(items)) => {
            let mut chosen = None;
            for item in items {
                let Some(obj) = item.as_object() else {
                    continue;
                };
                if obj.get("name").and_then(serde_json::Value::as_str) == Some("default") {
                    chosen = obj
                        .get("template")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned);
                }
            }
            if chosen.is_none() && items.len() == 1 {
                chosen = items[0]
                    .get("template")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned);
            }
            chosen
        }
        _ => None,
    };
    match raw {
        Some(template) => match ChatTemplate::parse(&template) {
            Ok(_) => Ok(ChatMetadata {
                template: Some(template),
                tokens,
                present: true,
                note: "Chat template loaded from tokenizer_config.json".into(),
            }),
            Err(error) => Ok(ChatMetadata {
                template: None,
                tokens,
                present: true,
                note: format!(
                    "Chat template in tokenizer_config.json uses unsupported syntax ({error}). Raw completion mode is available."
                ),
            }),
        },
        None => Ok(ChatMetadata {
            template: None,
            tokens,
            present: false,
            note: "Raw completion mode: no chat template in this package".into(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMOLLM: &str = "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: content.into(),
        }
    }

    #[test]
    fn smollm_chatml_single_turn() {
        let t = ChatTemplate::parse(SMOLLM).unwrap();
        let tokens = TemplateTokens::default();
        let rendered = t
            .render(&[msg("user", "Hello")], true, &tokens)
            .unwrap();
        assert_eq!(
            rendered,
            "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        );
        let no_gen = t
            .render(&[msg("user", "Hello")], false, &tokens)
            .unwrap();
        assert_eq!(
            no_gen,
            "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n"
        );
    }

    #[test]
    fn smollm_chatml_system_multi_turn_unicode() {
        let t = ChatTemplate::parse(SMOLLM).unwrap();
        let tokens = TemplateTokens::default();
        let messages = [
            msg("system", "Be brief."),
            msg("user", "Hi"),
            msg("assistant", "Hello!"),
            msg("user", "Résumé 日本語?"),
        ];
        let rendered = t.render(&messages, true, &tokens).unwrap();
        assert_eq!(
            rendered,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nRésumé 日本語?<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn system_first_is_not_duplicated() {
        let t = ChatTemplate::parse(SMOLLM).unwrap();
        let rendered = t
            .render(
                &[msg("system", "Only rule"), msg("user", "Q")],
                false,
                &TemplateTokens::default(),
            )
            .unwrap();
        assert_eq!(
            rendered,
            "<|im_start|>system\nOnly rule<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n"
        );
        assert_eq!(rendered.matches("<|im_start|>system").count(), 1);
    }

    #[test]
    fn unsupported_syntax_and_bad_roles_are_errors() {
        assert!(ChatTemplate::parse("{{ message['content'] | upper }}").is_err());
        assert!(ChatTemplate::parse("{% set x = 1 %}hi{% endset %}").is_err());
        assert!(ChatTemplate::parse("{% for m in messages %}").is_err());
        let t = ChatTemplate::parse(SMOLLM).unwrap();
        assert!(t.render(&[msg("", "x")], true, &TemplateTokens::default()).is_err());
        assert!(t
            .render(&[msg("user\nassistant", "x")], true, &TemplateTokens::default())
            .is_err());
        assert!(t.render(&[], true, &TemplateTokens::default()).is_err());
    }

    #[test]
    fn whitespace_control_and_conditionals() {
        let t = ChatTemplate::parse(
            "{%- if add_generation_prompt -%}{{ bos_token }}Q:{{ messages[0].content }}{%- else -%}raw{%- endif -%}",
        )
        .unwrap();
        let tokens = TemplateTokens {
            bos: "<s>".into(),
            ..Default::default()
        };
        let rendered = t
            .render(&[msg("user", "Hi")], true, &tokens)
            .unwrap();
        assert_eq!(rendered, "<s>Q:Hi");
        assert_eq!(
            t.render(&[msg("user", "Hi")], false, &tokens).unwrap(),
            "raw"
        );
    }

    #[test]
    fn tokenizer_config_metadata() {
        let json = br#"{"bos_token":"<|im_start|>","eos_token":"<|im_end|>","chat_template":"{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}A:{% endif %}"}"#;
        let meta = parse_tokenizer_config(json).unwrap();
        assert!(meta.template.is_some());
        assert_eq!(meta.tokens.bos, "<|im_start|>");
        assert_eq!(meta.tokens.eos, "<|im_end|>");
        assert!(meta.note.contains("loaded"));
        let raw = parse_tokenizer_config(br#"{"bos_token":null}"#).unwrap();
        assert!(raw.template.is_none() && !raw.present);
        assert!(raw.note.contains("Raw completion"));
    }

    #[test]
    fn nested_loops_and_long_conversations_are_bounded() {
        let deep = "{% for a in messages %}{% for b in messages %}{% for c in messages %}{% for d in messages %}{% endfor %}{% endfor %}{% endfor %}{% endfor %}";
        let t = ChatTemplate::parse(deep).unwrap();
        let messages: Vec<ChatMessage> = (0..MAX_MESSAGES)
            .map(|i| msg("user", &format!("m{i}")))
            .collect();
        let err = t
            .render(&messages, true, &TemplateTokens::default())
            .unwrap_err();
        assert!(err.contains("evaluation limit"), "{err}");
        let normal = ChatTemplate::parse(SMOLLM).unwrap();
        let rendered = normal
            .render(&messages, true, &TemplateTokens::default())
            .unwrap();
        assert_eq!(rendered.matches("<|im_start|>user").count(), MAX_MESSAGES);
    }
}
