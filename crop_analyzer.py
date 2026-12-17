from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from functools import wraps
import re
import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Optional


# -----------------------------------------------------------------------------
# 1. SEBESTA CONSTANTS & SHARED DATA STRUCTURES (Ch. 3 & Ch. 4)
# -----------------------------------------------------------------------------

class CharClass(IntEnum):
    """Sebesta Chapter 4.2 character classes for lexical scanning."""

    LETTER = 0
    DIGIT = 1
    UNKNOWN = 99
    EOF = -1


class TokenCode(IntEnum):
    """Sebesta-style integer token codes for CROP lexical units."""

    # Special states
    LEX_ERROR = -2
    EOF_TOKEN = -1

    # Literals and identifiers
    INT_LIT = 10
    FLOAT_LIT = 11
    STRING_LIT = 12
    BOOL_LIT = 13
    IDENT = 14

    # Operators and delimiters
    ASSIGN_OP = 20
    ADD_OP = 21
    SUB_OP = 22
    MULT_OP = 23
    DIV_OP = 24
    MOD_OP = 25
    LEFT_PAREN = 26
    RIGHT_PAREN = 27
    LEFT_BRACE = 28
    RIGHT_BRACE = 29
    LEFT_BRACKET = 30
    RIGHT_BRACKET = 31
    SEMICOLON = 32
    COMMA = 33
    COLON = 34
    EQ_OP = 35
    NE_OP = 36
    LT_OP = 37
    GT_OP = 38
    LE_OP = 39
    GE_OP = 40
    AND_OP = 41
    OR_OP = 42
    NOT_OP = 43

    # CROP keywords, reserved header/unsupported words, and built-in types
    TASK_CODE = 50
    LET_CODE = 51
    RETURN_CODE = 52
    LIMIT_REACHED_CODE = 53
    CLEANUP_CODE = 54
    IF_CODE = 55
    ELSE_CODE = 56
    THEN_CODE = 57
    FOR_CODE = 58
    WHILE_CODE = 59
    INPUT_CODE = 60
    OUTPUT_CODE = 61
    NAME_CODE = 62
    MAX_STEPS_CODE = 63
    NULL_CODE = 64
    TYPE_CODE = 65


@dataclass
class Diagnostic:
    phase: str
    message: str
    line: int
    column: int
    severity: str = "ERROR"

    def key(self) -> tuple[str, int, int, str]:
        return (self.phase, self.line, self.column, self.message)

    def __str__(self) -> str:
        location = f"Line {self.line}, column {self.column}"
        return f"[{self.severity}] {self.phase} | {location}: {self.message}"


@dataclass
class Token:
    """Sebesta lexical unit holding numeric code, symbolic kind, and metadata."""

    code: int
    kind: str
    lexeme: str
    line: int
    column: int
    literal: Any = None
    category: str = "OTHER"
    token_type: str = "UNKNOWN"
    is_error: bool = False
    error_message: str = ""


@dataclass
class Node:
    """Compact abstract syntax tree node used for static semantic analysis."""

    name: str
    children: list["Node"] = field(default_factory=list)
    value: Any = None
    line: int = 1
    column: int = 1

    def display(self) -> str:
        if self.value is None:
            return self.name
        return f"{self.name}: {self.value}"


@dataclass
class ParseTreeNode:
    """Concrete grammar node used for derivations and parse-tree display."""

    symbol: str
    production: str = ""
    value: str = ""
    terminal: bool = False
    epsilon: bool = False
    children: list["ParseTreeNode"] = field(default_factory=list)


@dataclass
class SymbolEntry:
    """Sebesta Chapter 3.4 symbol table entry for static semantic checking."""

    name: str
    data_type: str
    scope: str
    line: int
    column: int

    @property
    def declared_at(self) -> str:
        return f"{self.line}:{self.column}"


# -----------------------------------------------------------------------------
# 2. LEXICAL ANALYZER (Sebesta Chapter 4.2: front.c State Machine)
# -----------------------------------------------------------------------------

class Lexer:
    """
    Sebesta-style lexical analyzer following Chapter 4.2 (`front.c`).

    Implements `get_char()`, `add_char()`, `get_non_blank()`, `lookup()`, and
    `lex()` as a character-by-character state machine. Malformed or unrecognized
    lexemes are ALWAYS emitted as `LEX_ERROR` tokens (never omitted) so the
    token table highlights them while diagnostics report them one by one.
    """

    KEYWORDS: dict[str, tuple[TokenCode, str, str]] = {
        "task": (TokenCode.TASK_CODE, "TASK", "PROGRAM_KEYWORD"),
        "let": (TokenCode.LET_CODE, "LET", "DECLARATION_KEYWORD"),
        "return": (TokenCode.RETURN_CODE, "RETURN", "RETURN_KEYWORD"),
        "limit_reached": (TokenCode.LIMIT_REACHED_CODE, "LIMIT_REACHED", "LIFECYCLE_KEYWORD"),
        "cleanup": (TokenCode.CLEANUP_CODE, "CLEANUP", "LIFECYCLE_KEYWORD"),
        "if": (TokenCode.IF_CODE, "IF", "CONDITIONAL_KEYWORD"),
        "else": (TokenCode.ELSE_CODE, "ELSE", "CONDITIONAL_KEYWORD"),
        "then": (TokenCode.THEN_CODE, "THEN", "CONDITIONAL_KEYWORD"),
        "for": (TokenCode.FOR_CODE, "FOR", "LOOP_KEYWORD"),
        "while": (TokenCode.WHILE_CODE, "WHILE", "LOOP_KEYWORD"),
        "input": (TokenCode.INPUT_CODE, "INPUT", "INPUT_KEYWORD"),
        "output": (TokenCode.OUTPUT_CODE, "OUTPUT", "OUTPUT_KEYWORD"),
    }

    RESERVED_WORDS: dict[str, tuple[TokenCode, str, str]] = {
        "name": (TokenCode.NAME_CODE, "NAME", "HEADER_FIELD"),
        "max_steps": (TokenCode.MAX_STEPS_CODE, "MAX_STEPS", "HEADER_FIELD"),
        "null": (TokenCode.NULL_CODE, "NULL", "UNSUPPORTED_RESERVED_WORD"),
    }

    TYPE_WORDS = {"int", "float", "bool", "string"}
    BOOLEAN_WORDS = {"true": True, "false": False}

    TWO_CHAR_OPERATORS: dict[str, tuple[TokenCode, str, str, str]] = {
        "==": (TokenCode.EQ_OP, "EQ_OP", "COMPARISON OPERATOR", "EQUALITY_OPERATOR"),
        "!=": (TokenCode.NE_OP, "NE_OP", "COMPARISON OPERATOR", "INEQUALITY_OPERATOR"),
        "<=": (TokenCode.LE_OP, "LE_OP", "COMPARISON OPERATOR", "LESS_THAN_OR_EQUAL_OPERATOR"),
        ">=": (TokenCode.GE_OP, "GE_OP", "COMPARISON OPERATOR", "GREATER_THAN_OR_EQUAL_OPERATOR"),
        "&&": (TokenCode.AND_OP, "AND_OP", "LOGICAL OPERATOR", "LOGICAL_AND_OPERATOR"),
        "||": (TokenCode.OR_OP, "OR_OP", "LOGICAL OPERATOR", "LOGICAL_OR_OPERATOR"),
    }

    ONE_CHAR_TOKENS: dict[str, tuple[TokenCode, str, str, str]] = {
        "+": (TokenCode.ADD_OP, "ADD_OP", "ARITHMETIC OPERATOR", "ADDITION_OPERATOR"),
        "-": (TokenCode.SUB_OP, "SUB_OP", "ARITHMETIC OPERATOR", "SUBTRACTION_OPERATOR"),
        "*": (TokenCode.MULT_OP, "MULT_OP", "ARITHMETIC OPERATOR", "MULTIPLICATION_OPERATOR"),
        "/": (TokenCode.DIV_OP, "DIV_OP", "ARITHMETIC OPERATOR", "DIVISION_OPERATOR"),
        "%": (TokenCode.MOD_OP, "MOD_OP", "ARITHMETIC OPERATOR", "MODULO_OPERATOR"),
        "=": (TokenCode.ASSIGN_OP, "ASSIGN_OP", "ASSIGNMENT OPERATOR", "ASSIGNMENT_OPERATOR"),
        "<": (TokenCode.LT_OP, "LT_OP", "COMPARISON OPERATOR", "LESS_THAN_OPERATOR"),
        ">": (TokenCode.GT_OP, "GT_OP", "COMPARISON OPERATOR", "GREATER_THAN_OPERATOR"),
        "!": (TokenCode.NOT_OP, "NOT_OP", "LOGICAL OPERATOR", "LOGICAL_NOT_OPERATOR"),
        "(": (TokenCode.LEFT_PAREN, "LEFT_PAREN", "DELIMITER", "OPEN_PARENTHESIS"),
        ")": (TokenCode.RIGHT_PAREN, "RIGHT_PAREN", "DELIMITER", "CLOSE_PARENTHESIS"),
        "{": (TokenCode.LEFT_BRACE, "LEFT_BRACE", "DELIMITER", "OPEN_BRACE"),
        "}": (TokenCode.RIGHT_BRACE, "RIGHT_BRACE", "DELIMITER", "CLOSE_BRACE"),
        "[": (TokenCode.LEFT_BRACKET, "LEFT_BRACKET", "DELIMITER", "OPEN_BRACKET"),
        "]": (TokenCode.RIGHT_BRACKET, "RIGHT_BRACKET", "DELIMITER", "CLOSE_BRACKET"),
        ";": (TokenCode.SEMICOLON, "SEMICOLON", "DELIMITER", "STATEMENT_TERMINATOR"),
        ",": (TokenCode.COMMA, "COMMA", "DELIMITER", "COMMA_SEPARATOR"),
        ":": (TokenCode.COLON, "COLON", "DELIMITER", "COLON_SEPARATOR"),
    }

    def __init__(self, source: str):
        self.source = source
        self.pos = 0
        self.next_char = ""
        self.char_class = CharClass.EOF
        self.lexeme = ""
        self.lex_len = 0
        self.next_token = int(TokenCode.EOF_TOKEN)

        # Position of `next_char` and running cursor for future `get_char()` calls.
        self.char_line = 1
        self.char_col = 1
        self._cursor_line = 1
        self._cursor_col = 1

        self.tokens: list[Token] = []
        self.errors: list[Diagnostic] = []
        self.trace: list[str] = []

        # Prime the lookahead character just like Sebesta's `getChar()` before `lex()`.
        self.get_char()

    # ------------------------------------------------------------------
    # Sebesta Ch. 4.2 core subroutines
    # ------------------------------------------------------------------

    def add_char(self) -> None:
        """Append `next_char` to the current `lexeme` buffer."""
        if self.next_char:
            self.lexeme += self.next_char
            self.lex_len += 1

    def get_char(self) -> None:
        """Read the next source character and classify it into `char_class`."""
        if self.pos >= len(self.source):
            self.next_char = ""
            self.char_class = CharClass.EOF
            self.char_line = self._cursor_line
            self.char_col = self._cursor_col
            return

        ch = self.source[self.pos]
        self.pos += 1
        self.next_char = ch
        self.char_line = self._cursor_line
        self.char_col = self._cursor_col

        if ch == "\n":
            self._cursor_line += 1
            self._cursor_col = 1
        elif ch == "\r":
            if self.pos < len(self.source) and self.source[self.pos] == "\n":
                self._cursor_col += 1
            else:
                self._cursor_line += 1
                self._cursor_col = 1
        else:
            self._cursor_col += 1

        if ch.isascii() and (ch.isalpha() or ch == "_"):
            self.char_class = CharClass.LETTER
        elif ch.isascii() and ch.isdigit():
            self.char_class = CharClass.DIGIT
        else:
            self.char_class = CharClass.UNKNOWN

    def get_non_blank(self) -> None:
        """Advance past whitespace characters."""
        while self.char_class != CharClass.EOF and self.next_char in " \t\r\n":
            self.get_char()

    def _peek_source_char(self) -> str:
        """Peek one character ahead of `next_char` without consuming it."""
        if self.pos >= len(self.source):
            return ""
        return self.source[self.pos]

    def lookup(self, ch: str, start_line: int, start_col: int) -> Token:
        """Classify single/double-character operators, delimiters, or invalid symbols."""
        if ch in "&|":
            if self._peek_source_char() == ch:
                self.add_char()
                self.get_char()
                self.add_char()
                self.get_char()
                code, kind, category, token_type = self.TWO_CHAR_OPERATORS[ch + ch]
                self.next_token = int(code)
                return Token(
                    code=int(code),
                    kind=kind,
                    lexeme=self.lexeme,
                    line=start_line,
                    column=start_col,
                    category=category,
                    token_type=token_type,
                )
            self.add_char()
            self.get_char()
            message = f"A single '{ch}' is invalid; use '{ch}{ch}'."
            return self._make_error_token(self.lexeme, start_line, start_col, message)

        if ch in "=!<>" and self._peek_source_char() == "=":
            self.add_char()
            self.get_char()
            self.add_char()
            self.get_char()
            code, kind, category, token_type = self.TWO_CHAR_OPERATORS[self.lexeme]
            self.next_token = int(code)
            return Token(
                code=int(code),
                kind=kind,
                lexeme=self.lexeme,
                line=start_line,
                column=start_col,
                category=category,
                token_type=token_type,
            )

        if ch in self.ONE_CHAR_TOKENS:
            self.add_char()
            self.get_char()
            code, kind, category, token_type = self.ONE_CHAR_TOKENS[ch]
            self.next_token = int(code)
            return Token(
                code=int(code),
                kind=kind,
                lexeme=self.lexeme,
                line=start_line,
                column=start_col,
                category=category,
                token_type=token_type,
            )

        self.add_char()
        self.get_char()
        return self._make_error_token(
            self.lexeme,
            start_line,
            start_col,
            f"Unrecognized character {ch!r}.",
        )

    def lex(self) -> Token:
        """Scan and return the next Token (including `LEX_ERROR` tokens on errors)."""
        while True:
            self.lexeme = ""
            self.lex_len = 0
            self.get_non_blank()

            start_line = self.char_line
            start_col = self.char_col

            if self.char_class == CharClass.EOF:
                self.lexeme = "EOF"
                self.next_token = int(TokenCode.EOF_TOKEN)
                token = Token(
                    code=int(TokenCode.EOF_TOKEN),
                    kind="EOF",
                    lexeme="EOF",
                    line=start_line,
                    column=start_col,
                    category="END MARKER",
                    token_type="END_OF_FILE",
                )
                self._record_token(token)
                return token

            # Skip valid comments; emit LEX_ERROR token if a block comment is unterminated.
            if self.next_char == "/" and self._peek_source_char() == "/":
                self._skip_line_comment()
                continue

            if self.next_char == "/" and self._peek_source_char() == "*":
                error_token = self._scan_block_comment(start_line, start_col)
                if error_token is None:
                    continue
                self._record_token(error_token)
                return error_token

            # Non-ASCII characters are invalid outside/inside strings and never omitted.
            if ord(self.next_char) > 127:
                bad_char = self.next_char
                self.add_char()
                self.get_char()
                token = self._make_error_token(
                    bad_char,
                    start_line,
                    start_col,
                    f"CROP source code accepts ASCII characters only (found {bad_char!r}).",
                )
                self._record_token(token)
                return token

            if self.char_class == CharClass.LETTER:
                token = self._scan_identifier_or_keyword(start_line, start_col)
                self._record_token(token)
                return token

            if self.char_class == CharClass.DIGIT:
                token = self._scan_number(start_line, start_col)
                self._record_token(token)
                return token

            if self.next_char == '"':
                token = self._scan_string(start_line, start_col)
                self._record_token(token)
                return token

            token = self.lookup(self.next_char, start_line, start_col)
            self._record_token(token)
            return token

    def scan_all(self) -> tuple[list[Token], list[Diagnostic]]:
        """Sebesta `main()` driver: invoke `lex()` until `EOF_TOKEN`."""
        while True:
            token = self.lex()
            if token.code == TokenCode.EOF_TOKEN:
                break
        return self.tokens, self.errors

    # Backward-compatible alias
    def scan_tokens(self) -> tuple[list[Token], list[Diagnostic]]:
        return self.scan_all()

    # ------------------------------------------------------------------
    # Internal scanners for comments, identifiers, numbers, and strings
    # ------------------------------------------------------------------

    def _skip_line_comment(self) -> None:
        self.get_char()  # '/'
        self.get_char()  # '/'
        while self.char_class != CharClass.EOF and self.next_char not in "\r\n":
            self.get_char()

    def _scan_block_comment(self, start_line: int, start_col: int) -> Optional[Token]:
        self.add_char()
        self.get_char()  # '/'
        self.add_char()
        self.get_char()  # '*'
        while self.char_class != CharClass.EOF:
            if self.next_char == "*" and self._peek_source_char() == "/":
                self.get_char()  # '*'
                self.get_char()  # '/'
                return None
            self.add_char()
            self.get_char()

        return self._make_error_token(
            self.lexeme,
            start_line,
            start_col,
            "Unterminated block comment; expected '*/'.",
        )

    def _scan_identifier_or_keyword(self, start_line: int, start_col: int) -> Token:
        self.add_char()
        self.get_char()
        while self.char_class in (CharClass.LETTER, CharClass.DIGIT):
            self.add_char()
            self.get_char()

        word = self.lexeme
        if word in self.KEYWORDS:
            code, kind, token_type = self.KEYWORDS[word]
            self.next_token = int(code)
            return Token(int(code), kind, word, start_line, start_col, None, "KEYWORD", token_type)

        if word in self.RESERVED_WORDS:
            code, kind, token_type = self.RESERVED_WORDS[word]
            self.next_token = int(code)
            return Token(int(code), kind, word, start_line, start_col, None, "RESERVED WORD", token_type)

        if word in self.TYPE_WORDS:
            self.next_token = int(TokenCode.TYPE_CODE)
            return Token(
                int(TokenCode.TYPE_CODE),
                "TYPE",
                word,
                start_line,
                start_col,
                word,
                "DATA TYPE KEYWORD",
                f"{word.upper()}_TYPE_KEYWORD",
            )

        if word in self.BOOLEAN_WORDS:
            self.next_token = int(TokenCode.BOOL_LIT)
            return Token(
                int(TokenCode.BOOL_LIT),
                "BOOL_LIT",
                word,
                start_line,
                start_col,
                self.BOOLEAN_WORDS[word],
                "LITERAL",
                "BOOLEAN_LITERAL",
            )

        self.next_token = int(TokenCode.IDENT)
        return Token(
            int(TokenCode.IDENT),
            "IDENT",
            word,
            start_line,
            start_col,
            None,
            "IDENTIFIER",
            "IDENTIFIER",
        )

    def _scan_number(self, start_line: int, start_col: int) -> Token:
        self.add_char()
        self.get_char()
        while self.char_class == CharClass.DIGIT:
            self.add_char()
            self.get_char()

        if self.next_char == "." and self._peek_source_char().isascii() and self._peek_source_char().isdigit():
            self.add_char()  # '.'
            self.get_char()
            while self.char_class == CharClass.DIGIT:
                self.add_char()
                self.get_char()
            self.next_token = int(TokenCode.FLOAT_LIT)
            return Token(
                int(TokenCode.FLOAT_LIT),
                "FLOAT_LIT",
                self.lexeme,
                start_line,
                start_col,
                float(self.lexeme),
                "LITERAL",
                "FLOAT_LITERAL",
            )

        self.next_token = int(TokenCode.INT_LIT)
        return Token(
            int(TokenCode.INT_LIT),
            "INT_LIT",
            self.lexeme,
            start_line,
            start_col,
            int(self.lexeme),
            "LITERAL",
            "INTEGER_LITERAL",
        )

    def _scan_string(self, start_line: int, start_col: int) -> Token:
        escapes = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
        decoded: list[str] = []
        first_error: Optional[tuple[str, int, int]] = None
        terminated = False

        self.add_char()  # opening '"'
        self.get_char()

        while self.char_class != CharClass.EOF:
            if self.next_char in "\r\n":
                break
            ch = self.next_char
            ch_line, ch_col = self.char_line, self.char_col
            self.add_char()
            self.get_char()

            if ch == '"':
                terminated = True
                break

            if ord(ch) > 127:
                msg = "CROP source strings must use ASCII characters."
                self.errors.append(Diagnostic("LEXICAL", msg, ch_line, ch_col))
                if first_error is None:
                    first_error = (msg, ch_line, ch_col)
                continue

            if ch == "\\":
                if self.char_class == CharClass.EOF or self.next_char in "\r\n":
                    break
                esc = self.next_char
                esc_line, esc_col = self.char_line, self.char_col
                self.add_char()
                self.get_char()
                if esc in escapes:
                    decoded.append(escapes[esc])
                else:
                    msg = f"Unsupported escape sequence \\{esc}. Use \", \\\\, \\n, or \\t."
                    self.errors.append(Diagnostic("LEXICAL", msg, esc_line, esc_col))
                    if first_error is None:
                        first_error = (msg, esc_line, esc_col)
                    decoded.append(esc)
            else:
                decoded.append(ch)

        if not terminated:
            msg = "Unterminated string literal; expected a closing double quote."
            self.errors.append(Diagnostic("LEXICAL", msg, start_line, start_col))
            if first_error is None:
                first_error = (msg, start_line, start_col)

        if first_error is not None:
            self.next_token = int(TokenCode.LEX_ERROR)
            return Token(
                code=int(TokenCode.LEX_ERROR),
                kind="LEX_ERROR",
                lexeme=self.lexeme,
                line=start_line,
                column=start_col,
                literal=None,
                category="ERROR",
                token_type="LEXICAL_ERROR",
                is_error=True,
                error_message=first_error[0],
            )

        self.next_token = int(TokenCode.STRING_LIT)
        return Token(
            code=int(TokenCode.STRING_LIT),
            kind="STRING_LIT",
            lexeme=self.lexeme,
            line=start_line,
            column=start_col,
            literal="".join(decoded),
            category="LITERAL",
            token_type="STRING_LITERAL",
        )

    def _make_error_token(self, lexeme: str, line: int, column: int, message: str) -> Token:
        self.next_token = int(TokenCode.LEX_ERROR)
        self.errors.append(Diagnostic("LEXICAL", message, line, column))
        return Token(
            code=int(TokenCode.LEX_ERROR),
            kind="LEX_ERROR",
            lexeme=lexeme,
            line=line,
            column=column,
            literal=None,
            category="ERROR",
            token_type="LEXICAL_ERROR",
            is_error=True,
            error_message=message,
        )

    def _record_token(self, token: Token) -> None:
        self.tokens.append(token)
        display_lexeme = token.lexeme.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        self.trace.append(f"Next token is: {token.code:>3} ({token.kind:<14}) Next lexeme is {display_lexeme}")


# -----------------------------------------------------------------------------
# 3. SYNTAX ANALYZER (Sebesta Chapter 4.4: Recursive-Descent Parser)
# -----------------------------------------------------------------------------

class ParseError(Exception):
    def __init__(self, diagnostic: Diagnostic, preserve_current: bool = False):
        super().__init__(diagnostic.message)
        self.diagnostic = diagnostic
        self.preserve_current = preserve_current


def grammar_rule(symbol: Any, production: Any):
    """Wrap a Sebesta recursive-descent routine with Enter/Exit trace and parse-tree tracking."""

    def decorate(method: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(method)
        def wrapped(self: "Parser", *args: Any, **kwargs: Any) -> Any:
            rule_symbol = symbol(self, *args, **kwargs) if callable(symbol) else symbol
            rule_text = production(self, *args, **kwargs) if callable(production) else production
            node = self._begin_rule(rule_symbol, rule_text)
            self.trace.append(f"Enter {rule_symbol}")
            try:
                return method(self, *args, **kwargs)
            finally:
                self.trace.append(f"Exit {rule_symbol}")
                self._end_rule(node)

        return wrapped

    return decorate


class Parser:
    """
    Sebesta Chapter 4.4 top-down recursive-descent parser for CROP.

    Pulls tokens directly via `self.lex()` -> `self.lexer.lex()`, records
    `Enter <nonterminal>` / `Next token is...` / `Exit <nonterminal>` traces,
    builds both an AST (`Node`) and concrete `ParseTreeNode` for leftmost and
    rightmost derivations, and recovers at statement boundaries so multiple
    syntax errors can be queued.
    """

    STATEMENT_STARTS = {
        "LET", "INPUT", "OUTPUT", "RETURN", "IF", "FOR", "WHILE", "IDENT"
    }
    RECOVERY_BOUNDARIES = {"RIGHT_BRACE", "LIMIT_REACHED", "CLEANUP", "EOF"}

    def __init__(self, lexer: Lexer):
        self.lexer = lexer
        self.trace: list[str] = []
        self.parse_tree: Optional[ParseTreeNode] = None
        self._parse_stack: list[ParseTreeNode] = []
        self.applied_productions: list[str] = []
        self.errors: list[Diagnostic] = []

        self.prev_token: Optional[Token] = None
        self._step_count = 0
        self.next_token: Token = self.lex()

    def lex(self) -> Token:
        """Fetch the next token from the lexer and append its Sebesta trace line."""
        token = self.lexer.lex()
        display_lexeme = token.lexeme.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        self.trace.append(f"Next token is: {token.code:>3} ({token.kind:<14}) Next lexeme is {display_lexeme}")
        return token

    def _begin_rule(self, symbol: str, production: str) -> ParseTreeNode:
        node = ParseTreeNode(symbol=symbol, production=production)
        if self._parse_stack:
            self._parse_stack[-1].children.append(node)
        else:
            self.parse_tree = node
        self._parse_stack.append(node)
        return node

    def _end_rule(self, node: ParseTreeNode) -> None:
        if self._parse_stack and self._parse_stack[-1] is node:
            self._parse_stack.pop()

    def _record_terminal(self, token: Token) -> None:
        if self._parse_stack and token.code != TokenCode.EOF_TOKEN:
            self._parse_stack[-1].children.append(
                ParseTreeNode(symbol=token.kind, value=token.lexeme, terminal=True)
            )

    def _collect_applied_productions(self) -> list[str]:
        ordered: list[str] = []

        def visit(node: Optional[ParseTreeNode]) -> None:
            if node is None:
                return
            if node.production and node.production not in ordered:
                ordered.append(node.production)
            for child in node.children:
                visit(child)

        visit(self.parse_tree)
        return ordered

    def parse(self) -> Node:
        """Parse `<program>` and verify no trailing tokens remain before EOF."""
        try:
            program = self._program()
            self._consume("EOF", "Unexpected content after the CROP lifecycle.")
            return program
        finally:
            self.applied_productions = self._collect_applied_productions()

    @grammar_rule(
        "<program>",
        "<program> -> <task_header> <block> limit_reached <block> cleanup <block>",
    )
    def _program(self) -> Node:
        header = self._task_header()
        main_block = self._block("Main block")
        self._consume("LIMIT_REACHED", "A lifecycle must include a limit_reached handler after its main block.")
        limit_block = self._block("limit_reached block")
        self._consume("CLEANUP", "A lifecycle must include a cleanup block after limit_reached.")
        cleanup_block = self._block("cleanup block")
        return Node("CROP Program", [header, main_block, limit_block, cleanup_block])

    @grammar_rule(
        "<task_header>",
        "<task_header> -> task ( name : STRING_LIT , max_steps : INT_LIT )",
    )
    def _task_header(self) -> Node:
        self._consume("TASK", "A CROP program must begin with task.")
        self._consume("LEFT_PAREN", "Expected '(' after task.")
        self._consume("NAME", "Expected the reserved header field name.")
        self._consume("COLON", "Expected ':' after name.")
        name_token = self._consume("STRING_LIT", "Expected a quoted program name.")
        self._consume("COMMA", "Expected ',' between name and max_steps.")
        self._consume("MAX_STEPS", "Expected the reserved header field max_steps.")
        self._consume("COLON", "Expected ':' after max_steps.")
        steps_token = self._consume("INT_LIT", "max_steps must be a whole-number literal.")
        self._consume("RIGHT_PAREN", "Expected ')' to close the task header.")
        return Node("Task header", [
            Node("Program name", value=name_token.literal, line=name_token.line, column=name_token.column),
            Node("Maximum steps", value=steps_token.literal, line=steps_token.line, column=steps_token.column),
        ])

    @grammar_rule("<block>", "<block> -> { <stmt_list> }")
    def _block(self, label: str = "Block") -> Node:
        opening = self._consume("LEFT_BRACE", f"Expected '{{' to begin {label}.")
        statements: list[Node] = []
        list_node = ParseTreeNode(symbol="<stmt_list>")
        self._parse_stack[-1].children.append(list_node)
        self._parse_stack.append(list_node)

        while self._peek().kind not in self.RECOVERY_BOUNDARIES:
            start_step = self._step_count
            try:
                statements.append(self._stmt())
            except ParseError as exc:
                self.errors.append(exc.diagnostic)
                self._synchronize_stmt(exc)
                if self._step_count == start_step and not (
                    self._check("RIGHT_BRACE") or self._check("EOF")
                ):
                    self._advance()

        statement_nodes = list_node.children[:]
        self._end_rule(list_node)

        # Build Sebesta right-recursive <stmt_list> -> <stmt> <stmt_list> | ε
        if statement_nodes:
            current_list = list_node
            for stmt_node in statement_nodes:
                current_list.production = "<stmt_list> -> <stmt> <stmt_list>"
                next_list = ParseTreeNode(symbol="<stmt_list>")
                current_list.children = [stmt_node, next_list]
                current_list = next_list
            current_list.production = "<stmt_list> -> ε"
            current_list.epsilon = True
        else:
            list_node.production = "<stmt_list> -> ε"
            list_node.epsilon = True

        self._consume("RIGHT_BRACE", f"Expected '}}' to close {label}.")
        return Node(label, statements, line=opening.line, column=opening.column)

    def _synchronize_stmt(self, error: ParseError) -> None:
        """Panic-mode recovery: advance to the next semicolon or block boundary."""
        if error.preserve_current:
            return

        recovery_node: Optional[ParseTreeNode] = None
        if self._parse_stack:
            parent = self._parse_stack[-1]
            if parent.children and parent.children[-1].symbol == "<stmt>":
                recovery_node = ParseTreeNode(
                    symbol="<recovery>",
                    production="<recovery> -> skipped invalid tokens",
                )
                parent.children[-1].children.append(recovery_node)
                self._parse_stack.append(recovery_node)

        while not self._check("EOF"):
            if self._check("SEMICOLON"):
                self._advance()
                break
            if self._peek().kind in self.RECOVERY_BOUNDARIES:
                break
            self._advance()

        if recovery_node is not None:
            self._parse_stack.pop()

    def _stmt_production(self) -> str:
        rules = {
            "LET": "<stmt> -> <declaration>",
            "INPUT": "<stmt> -> <input_stmt>",
            "OUTPUT": "<stmt> -> <output_stmt>",
            "RETURN": "<stmt> -> <return_stmt>",
            "IF": "<stmt> -> <if_stmt>",
            "FOR": "<stmt> -> <for_stmt>",
            "WHILE": "<stmt> -> <while_stmt>",
            "IDENT": "<stmt> -> <assignment>",
        }
        return rules.get(self._peek().kind, "<stmt> -> invalid_stmt (parse error)")

    @grammar_rule("<stmt>", lambda self: self._stmt_production())
    def _stmt(self) -> Node:
        kind = self._peek().kind
        if kind == "LET":
            return self._declaration()
        if kind == "INPUT":
            return self._input_stmt()
        if kind == "OUTPUT":
            return self._output_stmt()
        if kind == "RETURN":
            return self._return_stmt()
        if kind == "IF":
            return self._if_stmt()
        if kind == "FOR":
            return self._for_stmt()
        if kind == "WHILE":
            return self._while_stmt()
        if kind == "IDENT":
            return self._assignment(semicolon=True)

        token = self._peek()
        found = token.lexeme if token.code != TokenCode.EOF_TOKEN else "end of file"
        raise self._error(
            token,
            f"Expected a statement (let, assignment, input, output, return, if, for, or while); found {found!r}.",
        )

    @grammar_rule("<declaration>", "<declaration> -> let <type> IDENT = <expr> ;")
    def _declaration(self) -> Node:
        start = self._consume("LET", "Expected 'let' to begin declaration.")
        type_rule = self._begin_rule("<type>", "<type> -> int | float | bool | string")
        self.trace.append("Enter <type>")
        try:
            type_token = self._consume("TYPE", "Expected a data type after let (int, float, bool, or string).")
        finally:
            self.trace.append("Exit <type>")
            self._end_rule(type_rule)
        name_token = self._consume("IDENT", "Expected a variable name after the data type.")
        self._consume("ASSIGN_OP", "Expected '=' in a variable declaration.")
        expression = self._expr()
        self._consume("SEMICOLON", "Expected ';' after the declaration.", anchor_missing_semicolon=True)
        return Node("Declaration", [
            Node("Type", value=type_token.lexeme, line=type_token.line, column=type_token.column),
            Node("Identifier", value=name_token.lexeme, line=name_token.line, column=name_token.column),
            expression,
        ], line=start.line, column=start.column)

    @grammar_rule(
        lambda self, semicolon: "<assignment>" if semicolon else "<assignment_part>",
        lambda self, semicolon: "<assignment> -> IDENT = <expr> ;"
        if semicolon else "<assignment_part> -> IDENT = <expr>",
    )
    def _assignment(self, semicolon: bool) -> Node:
        name_token = self._consume("IDENT", "Expected a variable name for assignment.")
        self._consume("ASSIGN_OP", "Expected '=' in assignment.")
        expression = self._expr()
        if semicolon:
            self._consume("SEMICOLON", "Expected ';' after assignment.", anchor_missing_semicolon=True)
        return Node("Assignment", [
            Node("Identifier", value=name_token.lexeme, line=name_token.line, column=name_token.column),
            expression,
        ], line=name_token.line, column=name_token.column)

    @grammar_rule("<input_stmt>", "<input_stmt> -> input ( IDENT ) ;")
    def _input_stmt(self) -> Node:
        start = self._consume("INPUT", "Expected 'input'.")
        self._consume("LEFT_PAREN", "Expected '(' after input.")
        name_token = self._consume("IDENT", "input() requires an existing variable name.")
        self._consume("RIGHT_PAREN", "Expected ')' after the input variable.")
        self._consume("SEMICOLON", "Expected ';' after input().", anchor_missing_semicolon=True)
        return Node(
            "Input",
            [Node("Identifier", value=name_token.lexeme, line=name_token.line, column=name_token.column)],
            line=start.line,
            column=start.column,
        )

    @grammar_rule("<output_stmt>", "<output_stmt> -> output ( <expr> ) ;")
    def _output_stmt(self) -> Node:
        start = self._consume("OUTPUT", "Expected 'output'.")
        self._consume("LEFT_PAREN", "Expected '(' after output.")
        expression = self._expr()
        self._consume("RIGHT_PAREN", "Expected ')' after the output expression.")
        self._consume("SEMICOLON", "Expected ';' after output().", anchor_missing_semicolon=True)
        return Node("Output", [expression], line=start.line, column=start.column)

    @grammar_rule("<return_stmt>", "<return_stmt> -> return <expr> ;")
    def _return_stmt(self) -> Node:
        start = self._consume("RETURN", "Expected 'return'.")
        expression = self._expr()
        self._consume("SEMICOLON", "Expected ';' after return.", anchor_missing_semicolon=True)
        return Node("Return", [expression], line=start.line, column=start.column)

    @grammar_rule(
        "<if_stmt>",
        "<if_stmt> -> if <parenthesized_condition> [then] <block> { else if <parenthesized_condition> [then] <block> } [ else <block> ]",
    )
    def _if_stmt(self) -> Node:
        start = self._consume("IF", "Expected 'if'.")
        branches: list[Node] = []
        condition = self._parenthesized_condition("if")
        self._match("THEN")
        branches.append(Node("If branch", [condition, self._block("If block")], line=start.line, column=start.column))

        else_block: Optional[Node] = None
        while self._match("ELSE"):
            else_token = self._previous()
            if self._match("IF"):
                branch_condition = self._parenthesized_condition("else if")
                self._match("THEN")
                branch_block = self._block("Else-if block")
                branches.append(
                    Node(
                        "Else-if branch",
                        [branch_condition, branch_block],
                        line=else_token.line,
                        column=else_token.column,
                    )
                )
            else:
                else_block = self._block("Else block")
                break

        children = branches[:]
        if else_block is not None:
            children.append(Node("Else branch", [else_block], line=else_block.line, column=else_block.column))
        return Node("If statement", children, line=start.line, column=start.column)

    @grammar_rule("<parenthesized_condition>", "<parenthesized_condition> -> ( <expr> )")
    def _parenthesized_condition(self, construct: str) -> Node:
        self._consume("LEFT_PAREN", f"Expected '(' after {construct}.")
        condition = self._expr()
        self._consume("RIGHT_PAREN", f"Expected ')' after the {construct} condition.")
        return condition

    @grammar_rule(
        "<for_stmt>",
        "<for_stmt> -> for ( <assignment_part> ; <expr> ; <assignment_part> ) <block>",
    )
    def _for_stmt(self) -> Node:
        start = self._consume("FOR", "Expected 'for'.")
        self._consume("LEFT_PAREN", "Expected '(' after for.")
        initializer = self._assignment(semicolon=False)
        self._consume("SEMICOLON", "Expected ';' after the for-loop initializer.")
        condition = self._expr()
        self._consume("SEMICOLON", "Expected ';' after the for-loop condition.")
        update = self._assignment(semicolon=False)
        self._consume("RIGHT_PAREN", "Expected ')' after the for-loop update.")
        body = self._block("For block")
        return Node("For loop", [initializer, condition, update, body], line=start.line, column=start.column)

    @grammar_rule("<while_stmt>", "<while_stmt> -> while <parenthesized_condition> <block>")
    def _while_stmt(self) -> Node:
        start = self._consume("WHILE", "Expected 'while'.")
        condition = self._parenthesized_condition("while")
        body = self._block("While block")
        return Node("While loop", [condition, body], line=start.line, column=start.column)

    # ------------------------------------------------------------------
    # Sebesta Expression Grammar (Ch. 4.4)
    # ------------------------------------------------------------------

    @grammar_rule("<expr>", "<expr> -> <logical_or>")
    def _expr(self) -> Node:
        return self._logical_or()

    @grammar_rule("<logical_or>", "<logical_or> -> <logical_and> { || <logical_and> }")
    def _logical_or(self) -> Node:
        expr = self._logical_and()
        while self._match("OR_OP"):
            op = self._previous()
            right = self._logical_and()
            expr = Node("Binary", [expr, right], value=op.lexeme, line=op.line, column=op.column)
        return expr

    @grammar_rule("<logical_and>", "<logical_and> -> <equality> { && <equality> }")
    def _logical_and(self) -> Node:
        expr = self._equality()
        while self._match("AND_OP"):
            op = self._previous()
            right = self._equality()
            expr = Node("Binary", [expr, right], value=op.lexeme, line=op.line, column=op.column)
        return expr

    @grammar_rule("<equality>", "<equality> -> <comparison> [ ( == | != ) <comparison> ]")
    def _equality(self) -> Node:
        expr = self._comparison()
        if self._match("EQ_OP", "NE_OP"):
            op = self._previous()
            right = self._comparison()
            expr = Node("Binary", [expr, right], value=op.lexeme, line=op.line, column=op.column)
            if self._check("EQ_OP") or self._check("NE_OP"):
                raise self._error(self._peek(), "Chained equality comparisons are not supported in CROP.")
        return expr

    @grammar_rule("<comparison>", "<comparison> -> <arith_expr> [ ( < | > | <= | >= ) <arith_expr> ]")
    def _comparison(self) -> Node:
        expr = self._arith_expr()
        if self._match("LT_OP", "GT_OP", "LE_OP", "GE_OP"):
            op = self._previous()
            right = self._arith_expr()
            expr = Node("Binary", [expr, right], value=op.lexeme, line=op.line, column=op.column)
            if self._peek().kind in {"LT_OP", "GT_OP", "LE_OP", "GE_OP"}:
                raise self._error(
                    self._peek(),
                    "Chained relational comparisons are not supported; join comparisons with &&.",
                )
        return expr

    @grammar_rule("<arith_expr>", "<arith_expr> -> <term> { ( + | - ) <term> }")
    def _arith_expr(self) -> Node:
        expr = self._term()
        while self._match("ADD_OP", "SUB_OP"):
            op = self._previous()
            right = self._term()
            expr = Node("Binary", [expr, right], value=op.lexeme, line=op.line, column=op.column)
        return expr

    @grammar_rule("<term>", "<term> -> <factor> { ( * | / | % ) <factor> }")
    def _term(self) -> Node:
        expr = self._factor()
        while self._match("MULT_OP", "DIV_OP", "MOD_OP"):
            op = self._previous()
            right = self._factor()
            expr = Node("Binary", [expr, right], value=op.lexeme, line=op.line, column=op.column)
        return expr

    def _factor_production(self) -> str:
        kind = self._peek().kind
        rules = {
            "NOT_OP": "<factor> -> ! <factor>",
            "SUB_OP": "<factor> -> - <factor>",
            "ADD_OP": "<factor> -> + <factor>",
            "INT_LIT": "<factor> -> INT_LIT",
            "FLOAT_LIT": "<factor> -> FLOAT_LIT",
            "STRING_LIT": "<factor> -> STRING_LIT",
            "BOOL_LIT": "<factor> -> BOOL_LIT",
            "IDENT": "<factor> -> IDENT",
            "LEFT_PAREN": "<factor> -> ( <expr> )",
        }
        return rules.get(kind, "<factor> -> invalid_factor (parse error)")

    @grammar_rule("<factor>", lambda self: self._factor_production())
    def _factor(self) -> Node:
        if self._match("NOT_OP", "SUB_OP", "ADD_OP"):
            op = self._previous()
            right = self._factor()
            return Node("Unary", [right], value=op.lexeme, line=op.line, column=op.column)

        if self._match("INT_LIT", "FLOAT_LIT", "STRING_LIT", "BOOL_LIT"):
            token = self._previous()
            return Node("Literal", value=token.literal, line=token.line, column=token.column)

        if self._match("IDENT"):
            token = self._previous()
            return Node("Identifier", value=token.lexeme, line=token.line, column=token.column)

        if self._match("LEFT_PAREN"):
            opening = self._previous()
            expression = self._expr()
            self._consume("RIGHT_PAREN", "Expected ')' after the grouped expression.")
            return Node("Group", [expression], line=opening.line, column=opening.column)

        token = self._peek()
        if token.kind == "NULL":
            raise self._error(token, "'null' is reserved but not supported in this CROP version.")
        found = token.lexeme if token.code != TokenCode.EOF_TOKEN else "end of file"
        raise self._error(token, f"Expected a value or expression; found {found!r}.")

    # ------------------------------------------------------------------
    # Lookahead helpers
    # ------------------------------------------------------------------

    def _consume(self, kind: str, message: str, *, anchor_missing_semicolon: bool = False) -> Token:
        if self._check(kind):
            return self._advance()

        current = self._peek()
        if (
            kind == "SEMICOLON"
            and anchor_missing_semicolon
            and current.kind in (self.STATEMENT_STARTS | self.RECOVERY_BOUNDARIES)
            and self.prev_token is not None
        ):
            previous = self.prev_token
            insertion_column = previous.column + max(1, len(previous.lexeme))
            found = self._found_name(current)
            diagnostic = Diagnostic(
                "SYNTAX",
                message + f" Insert ';' at the end of the preceding statement, before {found}.",
                previous.line,
                insertion_column,
            )
            raise ParseError(diagnostic, preserve_current=True)

        raise self._error(current, message + f" Found {self._found_name(current)}.")

    def _match(self, *kinds: str) -> bool:
        for kind in kinds:
            if self._check(kind):
                self._advance()
                return True
        return False

    def _check(self, kind: str) -> bool:
        return self._peek().kind == kind

    def _advance(self) -> Token:
        consumed = self.next_token
        self._record_terminal(consumed)
        self.prev_token = consumed
        self._step_count += 1
        if consumed.code != TokenCode.EOF_TOKEN:
            self.next_token = self.lex()
        return consumed

    def _peek(self) -> Token:
        return self.next_token

    def _previous(self) -> Token:
        assert self.prev_token is not None
        return self.prev_token

    def _found_name(self, token: Token) -> str:
        if token.code == TokenCode.EOF_TOKEN:
            return "end of file"
        return repr(token.lexeme) if token.lexeme else token.kind

    def _error(self, token: Token, message: str) -> ParseError:
        return ParseError(Diagnostic("SYNTAX", message, token.line, token.column))


# -----------------------------------------------------------------------------
# 4. STATIC SEMANTIC ANALYZER (Sebesta Chapter 3.4)
# -----------------------------------------------------------------------------

class SemanticAnalyzer:
    """
    Sebesta Chapter 3.4 static semantic analyzer.

    Enforces declaration-before-use, unique declarations in lifecycle scope,
    type checking with widening coercion (`int` -> `float`), boolean control
    conditions, lifecycle-section `return` constraints, and zero-divisor checks.
    """

    UNKNOWN = "unknown"
    NUMERIC = {"int", "float"}

    def __init__(self):
        self.findings: list[Diagnostic] = []
        self.symbols: dict[str, SymbolEntry] = {}
        self.section = "main"

    def analyze(self, program: Node) -> tuple[list[Diagnostic], dict[str, SymbolEntry]]:
        header, main_block, limit_block, cleanup_block = program.children
        max_steps = header.children[1]
        if max_steps.value <= 0:
            self._error(max_steps, "max_steps must be greater than zero.")

        self.section = "main"
        self._check_block(main_block)
        self.section = "limit_reached"
        self._check_block(limit_block)
        self.section = "cleanup"
        self._check_block(cleanup_block)
        return self.findings, self.symbols

    def _check_block(self, block: Node) -> None:
        for statement in block.children:
            self._check_statement(statement)

    def _check_statement(self, node: Node) -> None:
        kind = node.name
        if kind == "Declaration":
            type_node, name_node, expression = node.children
            declared_type = type_node.value
            variable_name = name_node.value
            value_type = self._check_expression(expression)
            if variable_name in self.symbols:
                self._error(name_node, f"Variable '{variable_name}' is already declared in this lifecycle.")
            else:
                if not self._assignable(declared_type, value_type):
                    self._error(
                        expression,
                        f"Cannot initialize {declared_type} variable '{variable_name}' with a {value_type} value.",
                    )
                self.symbols[variable_name] = SymbolEntry(
                    name=variable_name,
                    data_type=declared_type,
                    scope="lifecycle",
                    line=name_node.line,
                    column=name_node.column,
                )
            return

        if kind == "Assignment":
            self._check_assignment(node)
            return

        if kind == "Input":
            name_node = node.children[0]
            if name_node.value not in self.symbols:
                self._error(
                    name_node,
                    f"input() refers to undeclared variable '{name_node.value}'. Declare it with let first.",
                )
            return

        if kind == "Output":
            self._check_expression(node.children[0])
            return

        if kind == "Return":
            if self.section != "main":
                self._error(
                    node,
                    "return is supported only in the main task block; it cannot interrupt limit_reached or cleanup.",
                )
            self._check_expression(node.children[0])
            return

        if kind == "If statement":
            for branch in node.children:
                if branch.name in {"If branch", "Else-if branch"}:
                    condition, body = branch.children
                    self._require_boolean(condition, "if/else-if condition")
                    self._check_block(body)
                elif branch.name == "Else branch":
                    self._check_block(branch.children[0])
            return

        if kind == "For loop":
            initializer, condition, update, body = node.children
            self._check_assignment(initializer)
            self._require_boolean(condition, "for-loop condition")
            self._check_assignment(update)
            self._check_block(body)
            return

        if kind == "While loop":
            condition, body = node.children
            self._require_boolean(condition, "while-loop condition")
            self._check_block(body)

    def _check_assignment(self, node: Node) -> None:
        name_node, expression = node.children
        target_name = name_node.value
        value_type = self._check_expression(expression)
        if target_name not in self.symbols:
            self._error(
                name_node,
                f"Assignment uses undeclared variable '{target_name}'. Declare it with let first.",
            )
            return
        target_type = self.symbols[target_name].data_type
        if not self._assignable(target_type, value_type):
            self._error(
                expression,
                f"Cannot assign a {value_type} value to {target_type} variable '{target_name}'.",
            )

    def _check_expression(self, node: Node) -> str:
        if node.name == "Literal":
            if isinstance(node.value, bool):
                return "bool"
            if isinstance(node.value, int):
                return "int"
            if isinstance(node.value, float):
                return "float"
            if isinstance(node.value, str):
                return "string"
            return self.UNKNOWN

        if node.name == "Identifier":
            name = str(node.value)
            if name not in self.symbols:
                self._error(node, f"Variable '{name}' is used before it is declared in this lifecycle.")
                return self.UNKNOWN
            return self.symbols[name].data_type

        if node.name == "Group":
            return self._check_expression(node.children[0])

        if node.name == "Unary":
            operand_type = self._check_expression(node.children[0])
            operator = node.value
            if operand_type == self.UNKNOWN:
                return self.UNKNOWN
            if operator == "!":
                if operand_type != "bool":
                    self._error(node, f"Unary ! requires bool, not {operand_type}.")
                    return self.UNKNOWN
                return "bool"
            if operand_type not in self.NUMERIC:
                self._error(node, f"Unary {operator} requires a numeric value, not {operand_type}.")
                return self.UNKNOWN
            return operand_type

        if node.name == "Binary":
            left_node, right_node = node.children
            left_type = self._check_expression(left_node)
            right_type = self._check_expression(right_node)
            operator = node.value
            if left_type == self.UNKNOWN or right_type == self.UNKNOWN:
                return self.UNKNOWN

            if operator == "+":
                if left_type in self.NUMERIC and right_type in self.NUMERIC:
                    return "float" if "float" in {left_type, right_type} else "int"
                if left_type == right_type == "string":
                    return "string"
                self._error(
                    node,
                    f"Operator + needs two numbers or two strings; received {left_type} and {right_type}.",
                )
                return self.UNKNOWN

            if operator in {"-", "*", "/"}:
                if left_type not in self.NUMERIC or right_type not in self.NUMERIC:
                    self._error(
                        node,
                        f"Operator {operator} requires numeric operands; received {left_type} and {right_type}.",
                    )
                    return self.UNKNOWN
                if operator == "/" and self._is_zero_literal(right_node):
                    self._warning(node, "Division by a literal zero may cause a runtime error.")
                return "float" if "float" in {left_type, right_type} else "int"

            if operator == "%":
                if left_type != "int" or right_type != "int":
                    self._error(
                        node,
                        f"Operator % accepts whole numbers only; received {left_type} and {right_type}.",
                    )
                    return self.UNKNOWN
                if self._is_zero_literal(right_node):
                    self._warning(node, "Remainder by a literal zero may cause a runtime error.")
                return "int"

            if operator in {"<", ">", "<=", ">="}:
                if left_type not in self.NUMERIC or right_type not in self.NUMERIC:
                    self._error(
                        node,
                        f"Operator {operator} compares numbers only; received {left_type} and {right_type}.",
                    )
                    return self.UNKNOWN
                return "bool"

            if operator in {"==", "!="}:
                compatible = (left_type == right_type) or (
                    left_type in self.NUMERIC and right_type in self.NUMERIC
                )
                if not compatible:
                    self._error(node, f"Operator {operator} cannot compare {left_type} with {right_type}.")
                    return self.UNKNOWN
                return "bool"

            if operator in {"&&", "||"}:
                if left_type != "bool" or right_type != "bool":
                    self._error(
                        node,
                        f"Operator {operator} requires bool operands; received {left_type} and {right_type}.",
                    )
                    return self.UNKNOWN
                return "bool"

        return self.UNKNOWN

    def _require_boolean(self, expression: Node, context: str) -> None:
        result_type = self._check_expression(expression)
        if result_type not in {"bool", self.UNKNOWN}:
            self._error(expression, f"The {context} must be bool, not {result_type}.")

    def _assignable(self, target: str, source: str) -> bool:
        if source == self.UNKNOWN:
            return True
        return target == source or (target == "float" and source == "int")

    def _is_zero_literal(self, node: Node) -> bool:
        if node.name == "Group":
            return self._is_zero_literal(node.children[0])
        return (
            node.name == "Literal"
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
            and node.value == 0
        )

    def _error(self, node: Node, message: str) -> None:
        self.findings.append(Diagnostic("SEMANTIC", message, node.line, node.column, "ERROR"))

    def _warning(self, node: Node, message: str) -> None:
        self.findings.append(Diagnostic("SEMANTIC", message, node.line, node.column, "WARNING"))


# -----------------------------------------------------------------------------
# 5. PROGRESSIVE 1-ERROR-AT-A-TIME RESOLUTION TREE TRACKER
# -----------------------------------------------------------------------------

PHASE_RANK = {
    "LEXICAL": 0,
    "SYNTAX": 1,
    "SEMANTIC": 2,
}


@dataclass
class ErrorTreeState:
    resolved_chain: list[Diagnostic]
    active_error: Optional[Diagnostic]
    active_warning: Optional[Diagnostic]
    queued_error_count: int
    queued_line_count: int
    queued_warning_count: int


class ErrorTreeTracker:
    """
    Maintains a progressive, 1-error-at-a-time resolution tree.

    Only the earliest error (`(phase_rank, line, column)`) is surfaced as the
    active error row. Once resolved on a subsequent run, it joins
    `resolved_chain` and the next error becomes its child node.
    """

    def __init__(self) -> None:
        self.resolved_chain: list[Diagnostic] = []
        self.active_error: Optional[Diagnostic] = None

    def reset(self) -> None:
        self.resolved_chain.clear()
        self.active_error = None

    def update(self, diagnostics: list[Diagnostic]) -> ErrorTreeState:
        errors = sorted(
            (d for d in diagnostics if d.severity == "ERROR"),
            key=lambda d: (PHASE_RANK.get(d.phase, 99), d.line, d.column),
        )
        warnings = sorted(
            (d for d in diagnostics if d.severity == "WARNING"),
            key=lambda d: (PHASE_RANK.get(d.phase, 99), d.line, d.column),
        )

        prev = self.active_error
        if not errors:
            if prev is not None and not any(r.key() == prev.key() for r in self.resolved_chain):
                self.resolved_chain.append(prev)
            self.active_error = None
            return ErrorTreeState(
                resolved_chain=self.resolved_chain[:],
                active_error=None,
                active_warning=warnings[0] if warnings else None,
                queued_error_count=0,
                queued_line_count=0,
                queued_warning_count=max(0, len(warnings) - 1),
            )

        # If a previously resolved error was reintroduced, drop it from resolved_chain.
        current_sigs = {(e.phase, e.line, e.message) for e in errors}
        self.resolved_chain = [
            r for r in self.resolved_chain if (r.phase, r.line, r.message) not in current_sigs
        ]

        new_err = errors[0]
        if prev is not None:
            prev_rank = PHASE_RANK.get(prev.phase, 99)
            new_rank = PHASE_RANK.get(new_err.phase, 99)
            still_present = any(e.key() == prev.key() for e in errors)
            if not still_present:
                progressed_phase = new_rank > prev_rank
                progressed_location = new_rank == prev_rank and (
                    new_err.line > prev.line
                    or (new_err.line == prev.line and new_err.column > prev.column)
                )
                if progressed_phase or progressed_location:
                    if not any(r.key() == prev.key() for r in self.resolved_chain):
                        self.resolved_chain.append(prev)

        self.active_error = new_err
        remaining_errors = errors[1:]
        distinct_remaining_lines = {
            (e.phase, e.line)
            for e in remaining_errors
            if (e.phase, e.line) != (new_err.phase, new_err.line)
        }
        return ErrorTreeState(
            resolved_chain=self.resolved_chain[:],
            active_error=new_err,
            active_warning=None,
            queued_error_count=len(remaining_errors),
            queued_line_count=len(distinct_remaining_lines),
            queued_warning_count=len(warnings),
        )


# -----------------------------------------------------------------------------
# 6. PIXEL-STYLE TKINTER APPLICATION
# -----------------------------------------------------------------------------

CREAM = "#fff8e8"
DARK = "#35271f"
DARKER = "#241b17"
RED = "#d95645"
GREEN = "#4b8b45"
LIGHT_GREEN = "#91d66f"
PALE_GREEN = "#dff2c9"
YELLOW = "#f3c64d"
PALE_YELLOW = "#fdf1c7"
PALE_RED = "#fde1dc"
WHITE = "#fffdf6"
MUTED = "#8b7a68"

VALID_PROGRAM = '''task (name: "crop_demo", max_steps: 40) {
    let int count = 0;
    let float temperature = 36.5;
    let bool isReady = true;
    let string message = "Welcome to CROP";

    output(message);
    input(count);

    if (count > 0) then {
        output(count + 1);
    } else {
        output("No count entered");
    }

    for (count = 0; count < 3; count = count + 1) {
        output(count);
    }

    while (count < 5) {
        count = count + 1;
    }

    return count;
} limit_reached {
    output("Step limit reached");
} cleanup {
    output("Cleaning lifecycle");
}'''

EXAMPLES = {
    "Valid CROP program": VALID_PROGRAM,
    "Lexical errors (& and @)": '''task (name: "lex_demo", max_steps: 10) {
    let int value = 5 & 3;
    let int extra = 7 @ 2;
    output(value);
} limit_reached {
    output("Limit reached");
} cleanup {
    output("Cleanup");
}''',
    "Syntax errors (missing ;)": '''task (name: "syntax_demo", max_steps: 10) {
    let int count = 0
    let int nextVal = 1
    output(count);
} limit_reached {
    output("Limit reached");
} cleanup {
    output("Cleanup");
}''',
    "Semantic errors (types and names)": '''task (name: "semantic_demo", max_steps: 10) {
    let int count = "five";
    output(missingValue);
    if (count) {
        output("This condition is not bool");
    }
} limit_reached {
    output("Limit reached");
} cleanup {
    output("Cleanup");
}''',
    "Multi-phase errors (Lex -> Syn -> Sem)": '''task (name: "multiphase_demo", max_steps: 10) {
    let int first = 5 & 3;
    let int second = 2
    output(undeclaredVar);
} limit_reached {
    output("Limit reached");
} cleanup {
    output("Cleanup");
}''',
}


CROP_GRAMMAR_REFERENCE = r"""IMPLEMENTED CROP GRAMMAR (SEBESTA EBNF, Ch. 3 & Ch. 4)

<program>        -> <task_header> <block> limit_reached <block> cleanup <block>
<task_header>    -> task ( name : STRING_LIT , max_steps : INT_LIT )
<block>          -> { <stmt_list> }
<stmt_list>      -> <stmt> <stmt_list> | ε

<stmt>           -> <declaration> | <input_stmt> | <output_stmt> | <return_stmt>
                  | <if_stmt> | <for_stmt> | <while_stmt> | <assignment>
<declaration>    -> let <type> IDENT = <expr> ;
<type>           -> int | float | bool | string
<assignment>     -> IDENT = <expr> ;
<assignment_part>-> IDENT = <expr>
<input_stmt>     -> input ( IDENT ) ;
<output_stmt>    -> output ( <expr> ) ;
<return_stmt>    -> return <expr> ;

<if_stmt>        -> if <parenthesized_condition> [then] <block>
                    { else if <parenthesized_condition> [then] <block> }
                    [ else <block> ]
<parenthesized_condition> -> ( <expr> )
<for_stmt>       -> for ( <assignment_part> ; <expr> ; <assignment_part> ) <block>
<while_stmt>     -> while <parenthesized_condition> <block>

<expr>           -> <logical_or>
<logical_or>     -> <logical_and> { || <logical_and> }
<logical_and>    -> <equality> { && <equality> }
<equality>       -> <comparison> [ ( == | != ) <comparison> ]
<comparison>     -> <arith_expr> [ ( < | > | <= | >= ) <arith_expr> ]
<arith_expr>     -> <term> { ( + | - ) <term> }
<term>           -> <factor> { ( * | / | % ) <factor> }
<factor>         -> ( ! | - | + ) <factor>
                  | IDENT | INT_LIT | FLOAT_LIT | STRING_LIT | BOOL_LIT | ( <expr> )

SEBESTA EBNF METASYMBOLS
- ->    defines a production rule
- [ ]   optional construct (0 or 1 times)
- { }   Kleene repetition (0 or more times)
- ( | ) alternation / grouping
- ε     empty string (empty <stmt_list>)
"""


class CropAnalyzerApp:
    """Pixel-inspired GUI for Sebesta-aligned CROP Lexical, Syntax, and Semantic Analysis."""

    STATUS_COLORS = {
        "WAITING": MUTED,
        "NOT RUN": MUTED,
        "PASS": GREEN,
        "WARNING": "#d69b22",
        "ERROR": RED,
        "BLOCKED": "#c47a32",
    }

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("CROP | Pixel Language Analyzer (Sebesta Edition)")
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        window_width = max(1040, min(1340, screen_width - 60))
        window_height = max(680, min(880, screen_height - 80))
        self.root.geometry(f"{window_width}x{window_height}")
        self.root.minsize(1040, 680)
        self.root.configure(bg=CREAM)

        self.last_tokens: list[Token] = []
        self.last_tree: Optional[Node] = None
        self.last_parse_tree: Optional[ParseTreeNode] = None
        self.last_parser: Optional[Parser] = None
        self.last_symbols: dict[str, SymbolEntry] = {}
        self.last_diagnostics: list[Diagnostic] = []
        self.last_analyzed_source: Optional[str] = None
        self.error_tracker = ErrorTreeTracker()
        self.phase_status = {
            "LEXICAL": "WAITING",
            "SYNTAX": "WAITING",
            "SEMANTIC": "WAITING",
        }
        self.phase_widgets: dict[str, dict[str, tk.Label]] = {}
        self._diag_item_lines: dict[str, int] = {}
        self.active_error_line: Optional[int] = None
        self.active_error_col: Optional[int] = None

        self._configure_styles()
        self._build_interface()
        self._load_source(VALID_PROGRAM)
        self._refresh_status()
        self._show_welcome()

    # ------------------------------------------------------------------
    # Interface layout
    # ------------------------------------------------------------------

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook", background=WHITE, borderwidth=0, tabmargins=(3, 3, 3, 0))
        style.configure(
            "TNotebook.Tab",
            background="#eadfc9",
            foreground=DARK,
            padding=(12, 8),
            font=("Courier New", 9, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", GREEN)],
            foreground=[("selected", WHITE)],
        )
        style.configure(
            "Treeview",
            background=WHITE,
            fieldbackground=WHITE,
            foreground=DARK,
            rowheight=25,
            font=("Courier New", 9),
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading",
            background="#eadfc9",
            foreground=DARK,
            font=("Courier New", 9, "bold"),
            relief="flat",
        )
        style.map("Treeview", background=[("selected", "#d9edc7")], foreground=[("selected", DARK)])
        style.configure("TCombobox", padding=5, font=("Courier New", 9))

    def _build_interface(self) -> None:
        shell = tk.Frame(self.root, bg=CREAM, padx=22, pady=14)
        shell.pack(fill="both", expand=True)

        self._build_header(shell)
        self._build_toolbar(shell)
        self._build_phase_strip(shell)
        self._build_workspace(shell)

    def _build_header(self, parent: tk.Widget) -> None:
        header = tk.Frame(parent, bg=CREAM)
        header.pack(fill="x", pady=(0, 10))

        title_area = tk.Frame(header, bg=CREAM)
        title_area.pack(side="left", anchor="w")

        title_row = tk.Frame(title_area, bg=CREAM)
        title_row.pack(anchor="w")

        tk.Label(
            title_row, text="CROP", bg=CREAM, fg=RED, font=("Courier New", 27, "bold")
        ).pack(side="left")

        tk.Label(
            title_row, text="PIXEL ANALYZER", bg=CREAM, fg=GREEN, font=("Courier New", 17, "bold")
        ).pack(side="left", padx=(10, 0), pady=(8, 0))

        tk.Label(
            title_area,
            text="SEBESTA-BASED LEXICAL  /  RECURSIVE-DESCENT SYNTAX  /  STATIC SEMANTICS",
            bg=CREAM,
            fg=MUTED,
            font=("Courier New", 8, "bold"),
        ).pack(anchor="w", pady=(2, 0))

        mascot = tk.Canvas(header, width=88, height=60, bg=CREAM, highlightthickness=0)
        mascot.pack(side="right", padx=(10, 8))
        self._draw_pixel_sprout(mascot)

    def _draw_pixel_sprout(self, canvas: tk.Canvas) -> None:
        blocks = [
            (43, 40, 55, 61, DARK),
            (25, 24, 43, 39, GREEN),
            (55, 14, 76, 31, LIGHT_GREEN),
            (39, 30, 62, 44, GREEN),
            (21, 57, 80, 64, DARK),
            (29, 53, 73, 59, RED),
            (33, 10, 42, 19, YELLOW),
        ]
        for x1, y1, x2, y2, color in blocks:
            canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline=color)

    def _build_toolbar(self, parent: tk.Widget) -> None:
        outer = tk.Frame(parent, bg=DARK, padx=2, pady=2)
        outer.pack(fill="x", pady=(0, 10))
        bar = tk.Frame(outer, bg=WHITE, padx=12, pady=9)
        bar.pack(fill="x")

        tk.Label(
            bar, text="SAMPLE", bg=WHITE, fg=DARK, font=("Courier New", 9, "bold")
        ).pack(side="left", padx=(0, 7))
        self.example_choice = tk.StringVar(value="Valid CROP program")
        self.sample_box = ttk.Combobox(
            bar,
            textvariable=self.example_choice,
            values=list(EXAMPLES.keys()),
            state="readonly",
            width=33,
        )
        self.sample_box.pack(side="left")
        self.sample_box.bind("<<ComboboxSelected>>", self._select_example)

        self._button(bar, "ANALYZE ALL  ▶", self.analyze_all, YELLOW, fg=DARK).pack(
            side="right", padx=(8, 0)
        )
        self._button(bar, "CLEAR", self.clear_source, "#eadfc9", fg=DARK).pack(
            side="right", padx=(8, 0)
        )
        self._button(bar, "RUN", self.run_selected_phase, GREEN).pack(side="right", padx=(8, 0))
        self.phase_choice = tk.StringVar(value="Lexical")
        phase_box = ttk.Combobox(
            bar,
            textvariable=self.phase_choice,
            values=("Lexical", "Syntax", "Semantics"),
            state="readonly",
            width=12,
        )
        phase_box.pack(side="right")
        tk.Label(
            bar, text="RUN ONE PHASE", bg=WHITE, fg=MUTED, font=("Courier New", 8, "bold")
        ).pack(side="right", padx=(12, 6))

    def _button(
        self,
        parent: tk.Widget,
        label: str,
        command: Callable[[], None],
        color: str,
        fg: str = WHITE,
        padx: int = 13,
        pady: int = 8,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=label,
            command=command,
            bg=color,
            fg=fg,
            activebackground=LIGHT_GREEN,
            activeforeground=DARK,
            relief="flat",
            bd=0,
            padx=padx,
            pady=pady,
            highlightthickness=2,
            highlightbackground=DARK,
            highlightcolor=DARK,
            cursor="hand2",
            font=("Courier New", 9, "bold"),
        )

    def _build_phase_strip(self, parent: tk.Widget) -> None:
        strip = tk.Frame(parent, bg="#eadfc9", padx=8, pady=6)
        strip.pack(fill="x", pady=(0, 9))
        strip.grid_columnconfigure((0, 1, 2), weight=1, uniform="phase")

        for column, phase in enumerate(("LEXICAL", "SYNTAX", "SEMANTIC")):
            chip = tk.Frame(strip, bg=WHITE, padx=9, pady=5)
            chip.grid(row=0, column=column, sticky="ew", padx=3)

            pixel = tk.Label(
                chip, text="■", bg=WHITE, fg=MUTED, font=("Courier New", 11, "bold")
            )
            pixel.pack(side="left", padx=(0, 6))

            tk.Label(
                chip, text=phase, bg=WHITE, fg=DARK, font=("Courier New", 8, "bold")
            ).pack(side="left")

            status = tk.Label(
                chip,
                text="WAITING",
                bg="#eee5d8",
                fg=DARK,
                padx=6,
                pady=2,
                font=("Courier New", 7, "bold"),
            )
            status.pack(side="right")
            self.phase_widgets[phase] = {"pixel": pixel, "status": status}

    def _build_workspace(self, parent: tk.Widget) -> None:
        workspace = tk.Frame(parent, bg=CREAM)
        workspace.pack(fill="both", expand=True)
        workspace.grid_columnconfigure(0, weight=5, uniform="work")
        workspace.grid_columnconfigure(1, weight=7, uniform="work")
        workspace.grid_rowconfigure(0, weight=1)

        editor_outer = tk.Frame(workspace, bg=DARK, padx=2, pady=2)
        editor_outer.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        editor = tk.Frame(editor_outer, bg=WHITE, padx=10, pady=9)
        editor.pack(fill="both", expand=True)

        editor_head = tk.Frame(editor, bg=WHITE)
        editor_head.pack(fill="x", pady=(0, 7))
        tk.Label(
            editor_head, text="SOURCE CODE", bg=WHITE, fg=RED, font=("Courier New", 10, "bold")
        ).pack(side="left")
        tk.Label(
            editor_head,
            text="Ctrl+Enter / F5: Analyze",
            bg=WHITE,
            fg=MUTED,
            font=("Courier New", 7, "bold"),
        ).pack(side="right")

        code_frame = tk.Frame(editor, bg=DARK, padx=2, pady=2)
        code_frame.pack(fill="both", expand=True)

        self.line_numbers = tk.Text(
            code_frame,
            width=5,
            padx=5,
            pady=9,
            wrap="none",
            bg="#2d241f",
            fg="#a4937f",
            font=("Courier New", 9),
            relief="flat",
            state="disabled",
            takefocus=0,
        )
        self.line_numbers.tag_configure("error_gutter", foreground=RED, font=("Courier New", 9, "bold"))
        self.line_numbers.grid(row=0, column=0, sticky="ns")

        self.code = tk.Text(
            code_frame,
            wrap="none",
            undo=True,
            bg=DARKER,
            fg=CREAM,
            insertbackground=YELLOW,
            selectbackground=GREEN,
            selectforeground=WHITE,
            padx=10,
            pady=9,
            font=("Courier New", 9),
            relief="flat",
            tabs=(28, 56, 84, 112),
        )
        self.code.tag_configure("error_line", background="#4d2320")
        self.code.tag_configure("error_char", background=RED, foreground=WHITE)
        yscroll = ttk.Scrollbar(code_frame, orient="vertical", command=self._scroll_code)
        xscroll = ttk.Scrollbar(code_frame, orient="horizontal", command=self.code.xview)
        self.code.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.code.grid(row=0, column=1, sticky="nsew")
        yscroll.grid(row=0, column=2, sticky="ns")
        xscroll.grid(row=1, column=1, sticky="ew")
        code_frame.grid_rowconfigure(0, weight=1)
        code_frame.grid_columnconfigure(1, weight=1)

        pointer_outer = tk.Frame(editor, bg=DARK, padx=2, pady=2)
        pointer_outer.pack(fill="x", pady=(6, 0))
        self.error_pointer_box = tk.Text(
            pointer_outer,
            height=3,
            wrap="none",
            bg=DARKER,
            fg=CREAM,
            relief="flat",
            padx=8,
            pady=5,
            font=("Courier New", 9),
            state="disabled",
            takefocus=0,
        )
        self.error_pointer_box.tag_configure("pointer_head", foreground=RED, font=("Courier New", 8, "bold"))
        self.error_pointer_box.tag_configure("pointer_arrow", foreground=RED, font=("Courier New", 10, "bold"))
        self.error_pointer_box.tag_configure("pointer_code", foreground=CREAM)
        self.error_pointer_box.tag_configure("pointer_char", background=RED, foreground=WHITE, font=("Courier New", 9, "bold"))
        self.error_pointer_box.tag_configure("pointer_warn", foreground=YELLOW, font=("Courier New", 8, "bold"))
        self.error_pointer_box.tag_configure("pointer_ok", foreground=LIGHT_GREEN, font=("Courier New", 8, "bold"))
        self.error_pointer_box.pack(fill="x")

        self.code.bind("<KeyRelease>", self._on_code_change)
        self.code.bind("<<Paste>>", self._on_code_change)
        self.code.bind("<<Cut>>", self._on_code_change)
        self.code.bind("<MouseWheel>", self._on_editor_mousewheel)
        self.line_numbers.bind("<MouseWheel>", self._on_editor_mousewheel)
        self.root.bind("<Control-Return>", lambda _e: self.analyze_all())
        self.root.bind("<F5>", lambda _e: self.analyze_all())

        tk.Label(
            editor,
            text="KEYWORDS  •  RESERVED WORDS  •  TYPES  •  LITERALS  •  ERROR TOKENS SHOWN IN RED",
            bg=WHITE,
            fg=MUTED,
            font=("Courier New", 7, "bold"),
        ).pack(anchor="w", pady=(7, 0))

        results_outer = tk.Frame(workspace, bg=DARK, padx=2, pady=2)
        results_outer.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        results = tk.Frame(results_outer, bg=WHITE, padx=7, pady=7)
        results.pack(fill="both", expand=True)

        self.notebook = ttk.Notebook(results)
        self.notebook.pack(fill="both", expand=True)

        self.tokens_tab = self._make_tab("TOKENS")
        self.syntax_tab = self._make_tab("SYNTAX ANALYSIS")
        self.semantic_tab = self._make_tab("SYMBOL TABLE")
        self.diagnostics_tab = self._make_tab("DIAGNOSTICS")

        self._build_token_table(self.tokens_tab)
        self._build_syntax_tree(self.syntax_tab)
        self._build_semantic_table(self.semantic_tab)
        self._build_diagnostics(self.diagnostics_tab)

    def _make_tab(self, tab_name: str) -> tk.Frame:
        frame = tk.Frame(self.notebook, bg=WHITE)
        self.notebook.add(frame, text=tab_name)
        return frame

    def _build_token_table(self, tab: tk.Frame) -> None:
        self.token_summary = tk.Label(
            tab,
            text="No tokens yet. Run lexical analysis to populate this table.",
            bg=WHITE,
            fg=MUTED,
            font=("Courier New", 8, "bold"),
            anchor="w",
            justify="left",
            wraplength=650,
        )
        self.token_summary.pack(fill="x", padx=10, pady=(9, 3))
        tk.Label(
            tab,
            text=(
                "TOKEN CODE: Sebesta code (e.g. INT_LIT, ADD_OP, LEX_ERROR)   •   "
                "RED ROW + ▼: Active error shown inline (lexical, syntax, or semantic)\n"
                "Click any row to highlight its source line."
            ),
            bg=WHITE,
            fg=MUTED,
            font=("Courier New", 7),
            anchor="w",
        ).pack(fill="x", padx=10, pady=(0, 6))

        frame = tk.Frame(tab, bg=WHITE)
        frame.pack(fill="both", expand=True, padx=7, pady=(0, 7))

        columns = ("number", "token_code", "category", "token_type", "lexeme", "line", "column")
        self.token_tree = ttk.Treeview(frame, columns=columns, show="headings")
        specs = [
            ("number", "#", 34),
            ("token_code", "TOKEN CODE", 115),
            ("category", "CATEGORY", 130),
            ("token_type", "TOKEN TYPE", 165),
            ("lexeme", "LEXEME", 125),
            ("line", "LINE", 42),
            ("column", "COL", 42),
        ]
        for col, title, width in specs:
            self.token_tree.heading(col, text=title)
            self.token_tree.column(
                col,
                width=width,
                minwidth=34,
                stretch=(col in {"token_code", "category", "token_type", "lexeme"}),
                anchor="w" if col in {"token_code", "category", "token_type", "lexeme"} else "center",
            )

        yscroll = ttk.Scrollbar(frame, orient="vertical", command=self.token_tree.yview)
        xscroll = ttk.Scrollbar(frame, orient="horizontal", command=self.token_tree.xview)
        self.token_tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.token_tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=1)

        self.token_tree.tag_configure("odd", background="#f6f0e3", foreground=DARK)
        self.token_tree.tag_configure("even", background=WHITE, foreground=DARK)
        self.token_tree.tag_configure(
            "error_row",
            background=RED,
            foreground=WHITE,
            font=("Courier New", 9, "bold"),
        )
        self.token_tree.bind("<<TreeviewSelect>>", self._on_token_select)

    def _build_syntax_tree(self, tab: tk.Frame) -> None:
        self.syntax_summary = tk.Label(
            tab,
            text="No syntax result yet. Run syntax analysis to view the grammar output.",
            bg=WHITE,
            fg=MUTED,
            font=("Courier New", 8),
            anchor="w",
            justify="left",
            wraplength=650,
        )
        self.syntax_summary.pack(fill="x", padx=10, pady=(8, 5))

        self.syntax_notebook = ttk.Notebook(tab)
        self.syntax_notebook.pack(fill="both", expand=True, padx=7, pady=(0, 7))

        self.production_tab = tk.Frame(self.syntax_notebook, bg=WHITE)
        self.leftmost_tab = tk.Frame(self.syntax_notebook, bg=WHITE)
        self.rightmost_tab = tk.Frame(self.syntax_notebook, bg=WHITE)
        self.parse_tree_tab = tk.Frame(self.syntax_notebook, bg=WHITE)
        self.trace_tab = tk.Frame(self.syntax_notebook, bg=WHITE)
        self.syntax_notebook.add(self.production_tab, text="PRODUCTION RULES")
        self.syntax_notebook.add(self.leftmost_tab, text="LEFTMOST DERIVATION")
        self.syntax_notebook.add(self.rightmost_tab, text="RIGHTMOST DERIVATION")
        self.syntax_notebook.add(self.parse_tree_tab, text="PARSE TREE")
        self.syntax_notebook.add(self.trace_tab, text="SEBESTA TRACE")

        self.production_text = self._make_syntax_text(self.production_tab)
        self.leftmost_text = self._make_syntax_text(self.leftmost_tab)
        self.rightmost_text = self._make_syntax_text(self.rightmost_tab)
        self.trace_text = self._make_syntax_text(self.trace_tab)

        tree_frame = tk.Frame(self.parse_tree_tab, bg=WHITE)
        tree_frame.pack(fill="both", expand=True, padx=7, pady=7)
        self.syntax_tree = ttk.Treeview(tree_frame, columns=("detail",), show="tree headings")
        self.syntax_tree.heading("#0", text="GRAMMAR SYMBOL")
        self.syntax_tree.heading("detail", text="PRODUCTION / LEXEME")
        self.syntax_tree.column("#0", width=250, minwidth=150, anchor="w")
        self.syntax_tree.column("detail", width=390, minwidth=180, anchor="w")
        tree_y = ttk.Scrollbar(tree_frame, orient="vertical", command=self.syntax_tree.yview)
        tree_x = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.syntax_tree.xview)
        self.syntax_tree.configure(yscrollcommand=tree_y.set, xscrollcommand=tree_x.set)
        self.syntax_tree.grid(row=0, column=0, sticky="nsew")
        tree_y.grid(row=0, column=1, sticky="ns")
        tree_x.grid(row=1, column=0, sticky="ew")
        tree_frame.grid_rowconfigure(0, weight=1)
        tree_frame.grid_columnconfigure(0, weight=1)

        self.syntax_tree.tag_configure("nonterminal", foreground=GREEN)
        self.syntax_tree.tag_configure("terminal", foreground=RED)
        self.syntax_tree.tag_configure("epsilon", foreground=MUTED)

    def _make_syntax_text(self, parent: tk.Widget) -> tk.Text:
        frame = tk.Frame(parent, bg=WHITE)
        frame.pack(fill="both", expand=True, padx=7, pady=7)
        widget = tk.Text(
            frame,
            wrap="word",
            bg="#f6f0e3",
            fg=DARK,
            relief="flat",
            padx=12,
            pady=10,
            font=("Courier New", 8),
            state="disabled",
        )
        scroll = ttk.Scrollbar(frame, orient="vertical", command=widget.yview)
        widget.configure(yscrollcommand=scroll.set)
        widget.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        widget.tag_configure("heading", foreground=GREEN, font=("Courier New", 9, "bold"))
        widget.tag_configure("rule", foreground=DARK)
        widget.tag_configure("muted", foreground=MUTED)
        widget.tag_configure("step", foreground=RED, font=("Courier New", 8, "bold"))
        return widget

    def _build_semantic_table(self, tab: tk.Frame) -> None:
        self.symbol_summary = tk.Label(
            tab,
            text="No symbol table yet. Run semantic analysis to inspect declared variables.",
            bg=WHITE,
            fg=MUTED,
            font=("Courier New", 8),
            anchor="w",
        )
        self.symbol_summary.pack(fill="x", padx=10, pady=(6, 5))
        frame = tk.Frame(tab, bg=WHITE)
        frame.pack(fill="both", expand=True, padx=7, pady=(0, 7))
        columns = ("name", "type", "scope", "declared")
        self.symbol_tree = ttk.Treeview(frame, columns=columns, show="headings")
        for col, title, width in [
            ("name", "VARIABLE", 145),
            ("type", "DATA TYPE", 90),
            ("scope", "SCOPE", 110),
            ("declared", "LINE : COL", 90),
        ]:
            self.symbol_tree.heading(col, text=title)
            self.symbol_tree.column(col, width=width, anchor="w")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.symbol_tree.yview)
        self.symbol_tree.configure(yscrollcommand=scroll.set)
        self.symbol_tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def _build_diagnostics(self, tab: tk.Frame) -> None:
        header = tk.Frame(tab, bg=WHITE)
        header.pack(fill="x", padx=10, pady=(8, 4))

        self.diagnostic_summary = tk.Label(
            header,
            text="Ready. Analyze a CROP program to inspect the progressive error tree.",
            bg=WHITE,
            fg=MUTED,
            font=("Courier New", 8, "bold"),
            anchor="w",
            justify="left",
        )
        self.diagnostic_summary.pack(side="left", fill="x", expand=True)

        self._button(
            header,
            "RESET TREE",
            self._reset_error_tree,
            "#eadfc9",
            fg=DARK,
            padx=9,
            pady=4,
        ).pack(side="right", padx=(8, 0))

        tree_frame = tk.Frame(tab, bg=WHITE)
        tree_frame.pack(fill="both", expand=True, padx=7, pady=(0, 6))

        self.diagnostics_tree = ttk.Treeview(
            tree_frame,
            columns=("location", "detail"),
            show="tree headings",
        )
        self.diagnostics_tree.heading("#0", text="ERROR RESOLUTION TREE (1 ERROR AT A TIME)")
        self.diagnostics_tree.heading("location", text="LINE : COL")
        self.diagnostics_tree.heading("detail", text="DIAGNOSTIC / STATUS")
        self.diagnostics_tree.column("#0", width=230, minwidth=165, anchor="w")
        self.diagnostics_tree.column("location", width=95, minwidth=75, anchor="center", stretch=False)
        self.diagnostics_tree.column("detail", width=340, minwidth=180, anchor="w")

        yscroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.diagnostics_tree.yview)
        xscroll = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.diagnostics_tree.xview)
        self.diagnostics_tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.diagnostics_tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        tree_frame.grid_rowconfigure(0, weight=1)
        tree_frame.grid_columnconfigure(0, weight=1)

        self.diagnostics_tree.tag_configure(
            "active_error", background=PALE_RED, foreground=RED, font=("Courier New", 9, "bold")
        )
        self.diagnostics_tree.tag_configure(
            "resolved", background=PALE_GREEN, foreground=GREEN, font=("Courier New", 9, "bold")
        )
        self.diagnostics_tree.tag_configure("pending", background="#f6f0e3", foreground=MUTED)
        self.diagnostics_tree.tag_configure(
            "warning", background=PALE_YELLOW, foreground="#9c6a06", font=("Courier New", 9, "bold")
        )
        self.diagnostics_tree.tag_configure(
            "phase_pass", background=PALE_GREEN, foreground=GREEN, font=("Courier New", 9, "bold")
        )
        self.diagnostics_tree.tag_configure(
            "phase_error", background=PALE_RED, foreground=RED, font=("Courier New", 9, "bold")
        )
        self.diagnostics_tree.tag_configure("info", background=WHITE, foreground=MUTED)
        self.diagnostics_tree.bind("<<TreeviewSelect>>", self._on_diagnostic_select)

        detail_outer = tk.Frame(tab, bg=DARK, padx=1, pady=1)
        detail_outer.pack(fill="x", padx=7, pady=(0, 7))
        self.diagnostics_text = tk.Text(
            detail_outer,
            height=6,
            wrap="word",
            bg="#f6f0e3",
            fg=DARK,
            relief="flat",
            padx=12,
            pady=8,
            font=("Courier New", 9),
            state="disabled",
        )
        self.diagnostics_text.pack(fill="x")
        self.diagnostics_text.tag_configure("error", foreground=RED, font=("Courier New", 9, "bold"))
        self.diagnostics_text.tag_configure("warning", foreground="#a87508", font=("Courier New", 9, "bold"))
        self.diagnostics_text.tag_configure("success", foreground=GREEN, font=("Courier New", 9, "bold"))
        self.diagnostics_text.tag_configure("info", foreground=MUTED)
        self.diagnostics_text.tag_configure("heading", foreground=DARK, font=("Courier New", 9, "bold"))

    # ------------------------------------------------------------------
    # Editor helpers
    # ------------------------------------------------------------------

    def _scroll_code(self, *args: Any) -> None:
        self.code.yview(*args)
        self.line_numbers.yview(*args)

    def _on_editor_mousewheel(self, event: tk.Event) -> str:
        units = int(-event.delta / 120) if event.delta else 0
        if units == 0 and event.delta:
            units = -1 if event.delta > 0 else 1
        self.code.yview_scroll(units, "units")
        self.line_numbers.yview_scroll(units, "units")
        return "break"

    def _update_line_numbers(self) -> None:
        line_count = int(self.code.index("end-1c").split(".")[0])
        self.line_numbers.configure(state="normal")
        self.line_numbers.delete("1.0", "end")
        for number in range(1, line_count + 1):
            if number > 1:
                self.line_numbers.insert("end", "\n")
            if self.active_error_line == number:
                self.line_numbers.insert("end", f"▼{number:>3}", "error_gutter")
            else:
                self.line_numbers.insert("end", f" {number:>3}")
        self.line_numbers.configure(state="disabled")
        self.line_numbers.yview_moveto(self.code.yview()[0])

    def _highlight_error_line(self, line: Optional[int], col: Optional[int] = None) -> None:
        self.active_error_line = line
        self.active_error_col = col
        self.code.tag_remove("error_line", "1.0", "end")
        self.code.tag_remove("error_char", "1.0", "end")
        if line is not None and line >= 1:
            self.code.tag_add("error_line", f"{line}.0", f"{line}.end+1c")
            if col is not None and col >= 1:
                line_text = self.code.get(f"{line}.0", f"{line}.end")
                if col - 1 < len(line_text):
                    self.code.tag_add("error_char", f"{line}.{col - 1}", f"{line}.{col}")
                elif len(line_text) > 0:
                    self.code.tag_add("error_char", f"{line}.{len(line_text) - 1}", f"{line}.end")
        self._update_line_numbers()

    def _jump_to_line(self, line: int, col: Optional[int] = None) -> None:
        if line < 1:
            return
        self._highlight_error_line(line, col)
        self.code.see(f"{line}.0")
        self.line_numbers.yview_moveto(self.code.yview()[0])

    def _format_pointer_snippet(self, diag: Diagnostic) -> tuple[str, str, int, int]:
        raw_line = self.code.get(f"{diag.line}.0", f"{diag.line}.end")
        col_idx = max(0, diag.column - 1)
        visual_col = len(raw_line[:col_idx].expandtabs(4))
        expanded_line = raw_line.expandtabs(4)
        prefix = f"{diag.line:>3} | "
        pointer_line = " " * (len(prefix) + visual_col) + "▼"
        code_line = prefix + expanded_line
        highlight_start = len(prefix) + visual_col
        return pointer_line, code_line, highlight_start, highlight_start + 1

    def _update_error_pointer(self, diag: Optional[Diagnostic]) -> None:
        box = getattr(self, "error_pointer_box", None)
        if box is None:
            return
        box.configure(state="normal")
        box.delete("1.0", "end")
        if diag is None:
            box.insert("end", "✓ No active error pointer\n", "pointer_ok")
            box.insert("end", "Run ANALYZE ALL (Ctrl+Enter / F5) to check your CROP source.", "pointer_code")
        else:
            pointer_line, code_line, h_start, h_end = self._format_pointer_snippet(diag)
            if diag.severity == "WARNING":
                head_tag = "pointer_warn"
                label = f"▲ WARNING [{diag.phase}] Line {diag.line}, Col {diag.column}: {diag.message}"
            else:
                head_tag = "pointer_head"
                label = f"▼ ERROR [{diag.phase}] Line {diag.line}, Col {diag.column}: {diag.message}"
            box.insert("end", label + "\n", head_tag)
            box.insert("end", pointer_line + "\n", "pointer_arrow")
            box.insert("end", code_line, "pointer_code")
            if h_start < len(code_line):
                box.tag_add("pointer_char", f"3.{h_start}", f"3.{min(h_end, len(code_line))}")
        box.configure(state="disabled")

    def _on_token_select(self, _event: tk.Event) -> None:
        selection = self.token_tree.selection()
        if not selection:
            return
        values = self.token_tree.item(selection[0], "values")
        if len(values) >= 7:
            try:
                self._jump_to_line(int(values[5]), int(values[6]))
            except (TypeError, ValueError):
                pass

    def _on_diagnostic_select(self, _event: tk.Event) -> None:
        selection = self.diagnostics_tree.selection()
        if not selection:
            return
        line = self._diag_item_lines.get(selection[0])
        if line is not None:
            self._jump_to_line(line)

    def _load_source(self, source: str) -> None:
        self.last_analyzed_source = None
        self.code.delete("1.0", "end")
        self.code.insert("1.0", source)
        self._highlight_error_line(None)
        self._highlight_code()
        self._update_line_numbers()

    def _on_code_change(self, _event: Optional[tk.Event] = None) -> None:
        self._highlight_code()
        self._update_line_numbers()
        current_source = self.code.get("1.0", "end-1c")
        if self.last_analyzed_source is not None and current_source != self.last_analyzed_source:
            self._clear_outputs(reset_tree=False)
            self.last_analyzed_source = None
            self.diagnostic_summary.configure(
                text="Source modified — run ANALYZE ALL to check if the active error is resolved."
            )
            self._set_diag_detail(
                "SOURCE MODIFIED — RE-RUN TO UPDATE ERROR TREE\n\n"
                "Your resolved error history is preserved. Press ANALYZE ALL (Ctrl+Enter / F5) to check your fix.",
                style="warning",
            )

    def _select_example(self, _event: Optional[tk.Event] = None) -> None:
        selected = self.example_choice.get()
        self._load_source(EXAMPLES[selected])
        self._clear_outputs(reset_tree=True)
        self._show_info_tree(
            "SAMPLE LOADED",
            f"{selected} — Choose ANALYZE ALL to run the pipeline, or select one phase.",
        )
        self.notebook.select(self.diagnostics_tab)

    def clear_source(self) -> None:
        self.code.delete("1.0", "end")
        self._highlight_error_line(None)
        self._update_line_numbers()
        self._clear_outputs(reset_tree=True)
        self._show_info_tree(
            "SOURCE CLEARED",
            "Enter a CROP lifecycle in the editor, then run an analyzer.",
        )
        self.notebook.select(self.diagnostics_tab)

    def _reset_error_tree(self) -> None:
        self.error_tracker.reset()
        self._clear_diag_tree()
        self._highlight_error_line(None)
        self._update_error_pointer(None)
        self.diagnostic_summary.configure(text="Error resolution tree reset. Run analysis to inspect errors.")
        self._set_diag_detail("Error tree cleared. Run ANALYZE ALL to start fresh.", style="info")

    def _highlight_code(self) -> None:
        tags = ("keyword", "reserved", "type", "boolean", "string", "comment", "number", "operator")
        colors = {
            "keyword": "#f08a72",
            "reserved": "#e7a5c8",
            "type": "#8ed17c",
            "boolean": "#83c8e8",
            "string": "#f0cb68",
            "comment": "#9c9a83",
            "number": "#83c8e8",
            "operator": "#e9b7df",
        }
        for tag in tags:
            self.code.tag_remove(tag, "1.0", "end")
            self.code.tag_configure(tag, foreground=colors[tag])

        patterns = [
            ("keyword", r"\b(task|let|return|limit_reached|cleanup|if|else|for|while|then|input|output)\b"),
            ("reserved", r"\b(name|max_steps|null)\b"),
            ("type", r"\b(int|float|bool|string)\b"),
            ("boolean", r"\b(true|false)\b"),
            ("string", r'"([^"\\]|\\.)*"'),
            ("comment", r"//[^\n]*|/\*[\s\S]*?\*/"),
            ("number", r"\b\d+(?:\.\d+)?\b"),
            ("operator", r"==|!=|<=|>=|&&|\|\||[+*/%=<>!-]"),
        ]
        content = self.code.get("1.0", "end-1c")
        for tag, pattern in patterns:
            for match in re.finditer(pattern, content):
                self.code.tag_add(tag, f"1.0+{match.start()}c", f"1.0+{match.end()}c")

        self.code.tag_raise("comment")
        self.code.tag_raise("string")

    # ------------------------------------------------------------------
    # Pipeline execution
    # ------------------------------------------------------------------

    def run_selected_phase(self) -> None:
        choice = self.phase_choice.get()
        if choice == "Lexical":
            self.analyze_lexical()
        elif choice == "Syntax":
            self.analyze_syntax()
        else:
            self.analyze_semantics()

    def analyze_lexical(self) -> None:
        self._run_pipeline("LEXICAL")

    def analyze_syntax(self) -> None:
        self._run_pipeline("SYNTAX")

    def analyze_semantics(self) -> None:
        self._run_pipeline("SEMANTIC")

    def analyze_all(self) -> None:
        self._run_pipeline("ALL")

    def _run_pipeline(self, target: str) -> None:
        self._clear_outputs(reset_tree=False)
        source = self.code.get("1.0", "end-1c")
        self.last_analyzed_source = source

        # Phase 1: Sebesta Lexical Analyzer (error tokens are emitted, never omitted)
        lexer = Lexer(source)
        tokens, lexical_errors = lexer.scan_all()
        self.last_tokens = tokens
        self._display_tokens(tokens)

        visible_tokens = [token for token in tokens if token.code != TokenCode.EOF_TOKEN]
        token_count = len(visible_tokens)
        error_token_count = sum(1 for token in visible_tokens if token.is_error)
        keyword_count = sum(token.category == "KEYWORD" for token in visible_tokens)
        reserved_count = sum(token.category == "RESERVED WORD" for token in visible_tokens)
        type_count = sum(token.category == "DATA TYPE KEYWORD" for token in visible_tokens)
        literal_count = sum(token.category == "LITERAL" for token in visible_tokens)
        operator_count = sum(
            token.category in {
                "ARITHMETIC OPERATOR",
                "ASSIGNMENT OPERATOR",
                "COMPARISON OPERATOR",
                "LOGICAL OPERATOR",
            }
            for token in visible_tokens
        )
        self.token_summary.configure(
            text=(
                f"{token_count} tokens  •  {error_token_count} lexical error token(s)  •  "
                f"{keyword_count} keywords  •  {reserved_count} reserved  •  "
                f"{type_count} types  •  {literal_count} literals  •  {operator_count} operators"
            ),
            fg=RED if error_token_count > 0 else MUTED,
        )

        if lexical_errors:
            self.phase_status.update({"LEXICAL": "ERROR", "SYNTAX": "BLOCKED", "SEMANTIC": "BLOCKED"})
            self.last_diagnostics = lexical_errors[:]
            tree_state = self.error_tracker.update(lexical_errors)
            self._display_tokens(tokens, active_error=tree_state.active_error)
            self._render_error_tree(
                tree_state,
                heading="LEXICAL ANALYSIS FAILED",
                intro="Invalid lexemes remain visible as RED error rows in TOKENS. Resolve the active error below to reveal the next one.",
            )
            self._refresh_status()
            self.notebook.select(self.tokens_tab if target == "LEXICAL" else self.diagnostics_tab)
            return

        self.phase_status["LEXICAL"] = "PASS"
        if target == "LEXICAL":
            self.phase_status["SYNTAX"] = "NOT RUN"
            self.phase_status["SEMANTIC"] = "NOT RUN"
            tree_state = self.error_tracker.update([])
            self._render_error_tree(
                tree_state,
                heading="LEXICAL ANALYSIS PASSED",
                intro=f"The Sebesta lexer recognized {token_count} valid token(s). Run Syntax to check the CROP grammar.",
                passed_phase="LEXICAL",
            )
            self._refresh_status()
            self.notebook.select(self.tokens_tab)
            return

        # Phase 2: Sebesta Recursive-Descent Parser driven via Lexer.lex()
        parser = Parser(Lexer(source))
        self.last_parser = parser
        try:
            tree = parser.parse()
            self.last_tree = tree
            self.last_parse_tree = parser.parse_tree

            if parser.errors:
                self._display_syntax_analysis(parser, complete=False)
                self.syntax_summary.configure(
                    text=(
                        f"{len(parser.errors)} syntax error(s) detected via Sebesta recursive-descent recovery. "
                        "Showing 1 error at a time in Diagnostics."
                    )
                )
                self.phase_status["SYNTAX"] = "ERROR"
                self.phase_status["SEMANTIC"] = "BLOCKED"
                self.last_diagnostics = parser.errors[:]
                tree_state = self.error_tracker.update(parser.errors)
                self._display_tokens(tokens, active_error=tree_state.active_error)
                if tree_state.active_error is not None:
                    self.token_summary.configure(
                        text=(
                            f"{token_count} tokens  •  1 active {tree_state.active_error.phase} error row "
                            f"inserted at Line {tree_state.active_error.line}, Col {tree_state.active_error.column}"
                        ),
                        fg=RED,
                    )
                self._render_error_tree(
                    tree_state,
                    heading="SYNTAX ANALYSIS FAILED",
                    intro="Resolve the active syntax error below and re-analyze to reveal the next error.",
                )
                self._refresh_status()
                self.notebook.select(self.diagnostics_tab)
                return

            self._display_syntax_analysis(parser, complete=True)
            self.syntax_summary.configure(
                text=(
                    f"Syntax accepted  •  {len(parser.applied_productions)} distinct Sebesta EBNF rule(s)  •  "
                    "Trace, derivations, and parse tree generated."
                )
            )
            self.phase_status["SYNTAX"] = "PASS"
        except ParseError as exc:
            self.last_parse_tree = parser.parse_tree
            self._display_syntax_analysis(parser, complete=False)
            syntax_errors = parser.errors[:] + [exc.diagnostic]
            self.syntax_summary.configure(
                text=f"{len(syntax_errors)} syntax error(s) detected; structural error halted parsing."
            )
            self.phase_status["SYNTAX"] = "ERROR"
            self.phase_status["SEMANTIC"] = "BLOCKED"
            self.last_diagnostics = syntax_errors
            tree_state = self.error_tracker.update(syntax_errors)
            self._display_tokens(tokens, active_error=tree_state.active_error)
            if tree_state.active_error is not None:
                self.token_summary.configure(
                    text=(
                        f"{token_count} tokens  •  1 active {tree_state.active_error.phase} error row "
                        f"inserted at Line {tree_state.active_error.line}, Col {tree_state.active_error.column}"
                    ),
                    fg=RED,
                )
            self._render_error_tree(
                tree_state,
                heading="SYNTAX ANALYSIS FAILED",
                intro="Resolve the active syntax error below and re-analyze to continue.",
            )
            self._refresh_status()
            self.notebook.select(self.diagnostics_tab)
            return

        if target == "SYNTAX":
            self.phase_status["SEMANTIC"] = "NOT RUN"
            tree_state = self.error_tracker.update([])
            self._render_error_tree(
                tree_state,
                heading="SYNTAX ANALYSIS PASSED",
                intro="The Sebesta recursive-descent parser accepted the token stream. Semantic analysis has not been run.",
                passed_phase="SYNTAX",
            )
            self._refresh_status()
            self.notebook.select(self.syntax_tab)
            return

        # Phase 3: Sebesta Ch. 3.4 Static Semantic Analyzer
        semantic_analyzer = SemanticAnalyzer()
        semantic_findings, symbols = semantic_analyzer.analyze(tree)
        self.last_symbols = symbols
        self.last_diagnostics = semantic_findings[:]
        self._display_symbols(symbols)

        errors = [item for item in semantic_findings if item.severity == "ERROR"]
        warnings = [item for item in semantic_findings if item.severity == "WARNING"]
        if errors:
            semantic_status = "ERROR"
        elif warnings:
            semantic_status = "WARNING"
        else:
            semantic_status = "PASS"
        self.phase_status["SEMANTIC"] = semantic_status
        self.symbol_summary.configure(
            text=f"{len(symbols)} variable(s) registered  •  {len(errors)} error(s)  •  {len(warnings)} warning(s)."
        )

        tree_state = self.error_tracker.update(semantic_findings)
        if errors:
            self._display_tokens(tokens, active_error=tree_state.active_error)
            if tree_state.active_error is not None:
                self.token_summary.configure(
                    text=(
                        f"{token_count} tokens  •  1 active {tree_state.active_error.phase} error row "
                        f"inserted at Line {tree_state.active_error.line}, Col {tree_state.active_error.column}"
                    ),
                    fg=RED,
                )
            self._render_error_tree(
                tree_state,
                heading="SEMANTIC ANALYSIS FAILED",
                intro="Static semantics check failed. Resolve the active error below to reveal any remaining errors.",
            )
            self.notebook.select(self.diagnostics_tab)
        elif warnings:
            self._render_error_tree(
                tree_state,
                heading="SEMANTIC ANALYSIS PASSED WITH WARNINGS",
                intro="No errors remain. Review the active static warning below.",
                passed_phase="ALL",
            )
            self.notebook.select(self.diagnostics_tab)
        else:
            self._render_error_tree(
                tree_state,
                heading="ALL THREE PHASES PASSED",
                intro="Lexical, Syntax (Sebesta Ch. 4), and Static Semantics (Sebesta Ch. 3.4) all passed.",
                passed_phase="ALL",
            )
            self.notebook.select(self.semantic_tab)

        self._refresh_status()

    # ------------------------------------------------------------------
    # Results rendering
    # ------------------------------------------------------------------

    def _clear_outputs(self, *, reset_tree: bool = False) -> None:
        if reset_tree:
            self.error_tracker.reset()
            self._highlight_error_line(None)
            self._update_error_pointer(None)

        for tree in (
            getattr(self, "token_tree", None),
            getattr(self, "syntax_tree", None),
            getattr(self, "symbol_tree", None),
        ):
            if tree is not None:
                for item in tree.get_children():
                    tree.delete(item)

        if reset_tree:
            self._clear_diag_tree()

        for widget_name in ("production_text", "leftmost_text", "rightmost_text", "trace_text"):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.configure(state="normal")
                widget.delete("1.0", "end")
                widget.configure(state="disabled")

        self.last_tokens = []
        self.last_tree = None
        self.last_parse_tree = None
        self.last_parser = None
        self.last_symbols = {}
        self.last_diagnostics = []
        self.last_analyzed_source = None
        self.phase_status = {"LEXICAL": "WAITING", "SYNTAX": "WAITING", "SEMANTIC": "WAITING"}

        if hasattr(self, "token_summary"):
            self.token_summary.configure(
                text="No tokens yet. Run lexical analysis to populate this table.",
                fg=MUTED,
            )
            self.syntax_summary.configure(
                text="No syntax result yet. Run syntax analysis to view the grammar output."
            )
            self.symbol_summary.configure(
                text="No symbol table yet. Run semantic analysis to inspect declared variables."
            )
            if reset_tree:
                self.diagnostic_summary.configure(
                    text="Ready. Analyze a CROP program to inspect the progressive error tree."
                )
        self._refresh_status()

    def _clear_diag_tree(self) -> None:
        self._diag_item_lines.clear()
        tree = getattr(self, "diagnostics_tree", None)
        if tree is not None:
            for item in tree.get_children():
                tree.delete(item)

    def _display_tokens(self, tokens: list[Token], active_error: Optional[Diagnostic] = None) -> None:
        for item in self.token_tree.get_children():
            self.token_tree.delete(item)

        inserted_inline = active_error is None or active_error.phase == "LEXICAL"
        active_item: Optional[str] = None

        def insert_inline_error_row() -> str:
            assert active_error is not None
            err_code = f"{active_error.phase}_ERROR"
            is_missing_semi = "';'" in active_error.message or "semicolon" in active_error.message.lower()
            err_type = "MISSING_SEMICOLON" if is_missing_semi else f"{active_error.phase}_ERROR"
            short_msg = "▼ Missing ';'" if is_missing_semi else f"▼ {active_error.message}"
            if len(short_msg) > 38:
                short_msg = short_msg[:35] + "..."
            return self.token_tree.insert(
                "",
                "end",
                values=(
                    "▼",
                    err_code,
                    "ERROR",
                    err_type,
                    short_msg,
                    active_error.line,
                    active_error.column,
                ),
                tags=("error_row",),
            )

        for index, token in enumerate(tokens, start=1):
            if token.code == TokenCode.EOF_TOKEN:
                continue
            if (
                not inserted_inline
                and active_error is not None
                and (token.line, token.column) > (active_error.line, active_error.column)
            ):
                active_item = insert_inline_error_row()
                inserted_inline = True

            lexeme = token.lexeme.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
            if len(lexeme) > 38:
                lexeme = lexeme[:35] + "..."

            is_active_lex = (
                active_error is not None
                and active_error.phase == "LEXICAL"
                and token.is_error
                and (token.line, token.column) == (active_error.line, active_error.column)
            )
            num_label: Any = f"▼ {index}" if is_active_lex else index
            tag = "error_row" if token.is_error else ("odd" if index % 2 else "even")
            item_id = self.token_tree.insert(
                "",
                "end",
                values=(
                    num_label,
                    token.kind,
                    token.category,
                    token.token_type,
                    lexeme,
                    token.line,
                    token.column,
                ),
                tags=(tag,),
            )
            if is_active_lex or (active_item is None and token.is_error):
                active_item = item_id

        if not inserted_inline and active_error is not None:
            active_item = insert_inline_error_row()

        if active_item is not None:
            self.token_tree.see(active_item)

    def _display_syntax_analysis(self, parser: Parser, complete: bool) -> None:
        self._display_production_rules(parser.applied_productions, complete)
        self._display_sebesta_trace(parser.trace, complete)
        if complete and parser.parse_tree is not None:
            self._write_derivation(
                self.leftmost_text,
                self._build_derivation(parser.parse_tree, rightmost=False),
                "LEFTMOST DERIVATION",
            )
            self._write_derivation(
                self.rightmost_text,
                self._build_derivation(parser.parse_tree, rightmost=True),
                "RIGHTMOST DERIVATION",
            )
        else:
            note = (
                "A complete derivation is available only after the entire source passes syntax analysis.\n\n"
                "The parser displays the partial parse tree and Sebesta trace up to the errors. "
                "Resolve each error in Diagnostics and re-run to generate complete derivations."
            )
            self._set_text(self.leftmost_text, note, "muted")
            self._set_text(self.rightmost_text, note, "muted")
        self._display_parse_tree(parser.parse_tree)

    def _display_sebesta_trace(self, trace_lines: list[str], complete: bool) -> None:
        self.trace_text.configure(state="normal")
        self.trace_text.delete("1.0", "end")
        title = "SEBESTA RECURSIVE-DESCENT TRACE (Ch. 4.4)"
        if not complete:
            title += " — PARTIAL"
        self.trace_text.insert("end", title + "\n", "heading")
        self.trace_text.insert(
            "end",
            "Mirrors Sebesta's Enter <nonterminal> / Next token is / Exit <nonterminal> parser trace.\n\n",
            "muted",
        )
        for line in trace_lines:
            tag = "step" if line.startswith("Next token") else "rule"
            self.trace_text.insert("end", line + "\n", tag)
        self.trace_text.configure(state="disabled")

    def _display_production_rules(self, productions: list[str], complete: bool) -> None:
        self.production_text.configure(state="normal")
        self.production_text.delete("1.0", "end")
        heading = "APPLIED CROP PRODUCTION RULES" if complete else "PRODUCTION RULES REACHED BEFORE ERROR"
        self.production_text.insert("end", heading + "\n", "heading")
        self.production_text.insert(
            "end",
            "Entered by the Sebesta recursive-descent parser for the current source.\n\n",
            "muted",
        )
        if not productions:
            self.production_text.insert("end", "No production rule was completed.\n", "muted")
        else:
            for index, production in enumerate(productions, start=1):
                self.production_text.insert("end", f"{index:02d}.  {production}\n", "rule")
        self.production_text.insert("end", "\n", "rule")
        self.production_text.insert("end", CROP_GRAMMAR_REFERENCE, "rule")
        self.production_text.configure(state="disabled")

    def _build_derivation(self, root: ParseTreeNode, rightmost: bool) -> str:
        frontier: list[ParseTreeNode] = [root]
        lines = [f"START: {root.symbol}", ""]
        step = 0
        max_steps = 500

        def display(node: ParseTreeNode) -> str:
            if node.terminal:
                if node.value == "\n":
                    return "\\n"
                return node.value if node.value else node.symbol
            if node.epsilon:
                return "ε"
            return node.symbol

        while step < max_steps:
            candidates = [i for i, node in enumerate(frontier) if not node.terminal]
            if not candidates:
                break
            index = candidates[-1] if rightmost else candidates[0]
            selected = frontier[index]
            replacement = selected.children[:]
            if not replacement and selected.epsilon:
                replacement = [ParseTreeNode(symbol="ε", terminal=True, value="ε")]
            frontier[index:index + 1] = replacement
            step += 1
            current = " ".join(display(node) for node in frontier)
            lines.append(f"{step:03d}.  {current}")

        if step >= max_steps and any(not n.terminal and not n.epsilon for n in frontier):
            lines.append("\n[Derivation display stopped at 500 expansions to keep the interface responsive.]")
        else:
            lines.append(f"\nEND: {step} production expansion(s).")
        return "\n".join(lines)

    def _write_derivation(self, widget: tk.Text, content: str, heading: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", heading + "\n\n", "heading")
        widget.insert("end", content, "rule")
        widget.configure(state="disabled")

    def _set_text(self, widget: tk.Text, content: str, tag: str = "rule") -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", content, tag)
        widget.configure(state="disabled")

    def _display_parse_tree(self, root_node: Optional[ParseTreeNode]) -> None:
        for item in self.syntax_tree.get_children():
            self.syntax_tree.delete(item)
        if root_node is None:
            return

        def add(parent: str, node: ParseTreeNode) -> str:
            if node.terminal:
                detail = node.value
                tag = "terminal"
            elif node.epsilon:
                detail = node.production or "empty sequence"
                tag = "epsilon"
            else:
                detail = node.production
                tag = "nonterminal"
            item = self.syntax_tree.insert(
                parent,
                "end",
                text=node.symbol,
                values=(detail,),
                tags=(tag,),
            )
            for child in node.children:
                add(item, child)
            if parent == "":
                self.syntax_tree.item(item, open=True)
            return item

        add("", root_node)

    def _display_symbols(self, symbols: dict[str, SymbolEntry]) -> None:
        for entry in symbols.values():
            self.symbol_tree.insert(
                "",
                "end",
                values=(entry.name, entry.data_type, entry.scope, entry.declared_at),
            )

    def _render_error_tree(
        self,
        state: ErrorTreeState,
        *,
        heading: str,
        intro: str,
        passed_phase: Optional[str] = None,
    ) -> None:
        self._clear_diag_tree()
        parent_id = ""

        for item in state.resolved_chain:
            node_id = self.diagnostics_tree.insert(
                parent_id,
                "end",
                text=f"✓ RESOLVED [{item.phase}]",
                values=(f"{item.line}:{item.column}", item.message),
                tags=("resolved",),
                open=True,
            )
            self._diag_item_lines[node_id] = item.line
            parent_id = node_id

        if state.active_error is not None:
            err = state.active_error
            err_id = self.diagnostics_tree.insert(
                parent_id,
                "end",
                text=f"▼ ERROR [{err.phase}]",
                values=(f"{err.line}:{err.column}", err.message),
                tags=("active_error",),
                open=True,
            )
            self._diag_item_lines[err_id] = err.line
            self._highlight_error_line(err.line, err.column)
            self._update_error_pointer(err)

            if state.queued_error_count > 0:
                self.diagnostics_tree.insert(
                    err_id,
                    "end",
                    text="↳ NEXT IN QUEUE",
                    values=(
                        "...",
                        f"Resolve this error and re-analyze to reveal next ({state.queued_error_count} more error(s) across {max(1, state.queued_line_count)} line(s))",
                    ),
                    tags=("pending",),
                )
            elif err.phase != "SEMANTIC":
                self.diagnostics_tree.insert(
                    err_id,
                    "end",
                    text="↳ DOWNSTREAM PHASES",
                    values=(
                        "blocked",
                        "Resolve this error and re-analyze to unlock subsequent phases.",
                    ),
                    tags=("pending",),
                )

            pointer_line, code_line, _, _ = self._format_pointer_snippet(err)
            self.diagnostic_summary.configure(
                text=(
                    f"Showing 1 active {err.phase} error (Line {err.line}, Col {err.column})  •  "
                    f"{len(state.resolved_chain)} resolved  •  {state.queued_error_count} queued"
                )
            )
            self._set_diag_detail(
                f"{heading} — {err.phase} Line {err.line}, Col {err.column}\n"
                f"{pointer_line}\n"
                f"{code_line}\n"
                f"{err.message}\n"
                f"{intro}",
                style="error",
            )
            return

        self._highlight_error_line(None)

        if state.active_warning is not None:
            warn = state.active_warning
            self._highlight_error_line(warn.line, warn.column)
            self._update_error_pointer(warn)
            warn_id = self.diagnostics_tree.insert(
                parent_id,
                "end",
                text=f"▲ WARNING [{warn.phase}]",
                values=(f"{warn.line}:{warn.column}", warn.message),
                tags=("warning",),
                open=True,
            )
            self._diag_item_lines[warn_id] = warn.line
            if state.queued_warning_count > 0:
                self.diagnostics_tree.insert(
                    warn_id,
                    "end",
                    text="↳ NEXT WARNING",
                    values=("...", f"{state.queued_warning_count} additional warning(s) queued"),
                    tags=("pending",),
                )
            pointer_line, code_line, _, _ = self._format_pointer_snippet(warn)
            self.diagnostic_summary.configure(
                text=(
                    f"0 errors  •  Showing 1 active warning (Line {warn.line}, Col {warn.column})  •  "
                    f"{len(state.resolved_chain)} error(s) resolved"
                )
            )
            self._set_diag_detail(
                f"{heading} — WARNING [{warn.phase}] Line {warn.line}, Col {warn.column}\n"
                f"{pointer_line}\n"
                f"{code_line}\n"
                f"{warn.message}",
                style="warning",
            )
            return

        self._update_error_pointer(None)

        pass_label = "✓ ALL PHASES PASSED" if passed_phase == "ALL" else f"✓ {passed_phase or 'PHASE'} PASSED"
        self.diagnostics_tree.insert(
            parent_id,
            "end",
            text=pass_label,
            values=("OK", intro),
            tags=("phase_pass",),
            open=True,
        )
        self.diagnostic_summary.configure(
            text=f"{pass_label}  •  {len(state.resolved_chain)} previous error(s) resolved."
        )
        self._set_diag_detail(f"{heading}\n\n{intro}", style="success")

    def _show_info_tree(self, title: str, message: str) -> None:
        self._clear_diag_tree()
        self._update_error_pointer(None)
        self.diagnostics_tree.insert("", "end", text=title, values=("—", message), tags=("info",))
        self.diagnostic_summary.configure(text=message)
        self._set_diag_detail(f"{title}\n\n{message}", style="info")

    def _set_diag_detail(self, text: str, style: str = "info") -> None:
        self.diagnostics_text.configure(state="normal")
        self.diagnostics_text.delete("1.0", "end")
        first_line = True
        for line in text.splitlines():
            tag = "heading" if first_line and line.strip() else style
            self.diagnostics_text.insert("end", line + "\n", tag)
            if line.strip():
                first_line = False
        self.diagnostics_text.configure(state="disabled")

    def _refresh_status(self) -> None:
        for phase, value in self.phase_status.items():
            color = self.STATUS_COLORS.get(value, MUTED)
            self.phase_widgets[phase]["pixel"].configure(fg=color)
            self.phase_widgets[phase]["status"].configure(
                text=value,
                bg=color if value not in {"WAITING", "NOT RUN"} else "#eee5d8",
                fg=WHITE if value in {"PASS", "ERROR", "BLOCKED"} else DARK,
            )

    def _show_welcome(self) -> None:
        self._show_info_tree(
            "READY TO ANALYZE",
            "Edit CROP source and press ANALYZE ALL (Ctrl+Enter / F5). Errors appear 1 at a time as a resolution tree.",
        )
        self._set_diag_detail(
            "READY TO ANALYZE (SEBESTA EDITION)\n\n"
            "• LEXICAL: Sebesta Ch. 4.2 state machine (get_char, add_char, lookup, lex). Error tokens stay visible in RED.\n"
            "• SYNTAX: Sebesta Ch. 4.4 recursive-descent parser with trace, EBNF rules, derivations, and parse tree.\n"
            "• SEMANTICS: Sebesta Ch. 3.4 static semantics and symbol table.\n"
            "• DIAGNOSTICS: Progressive 1-error-at-a-time tree — fix an error to reveal the next one.",
            style="info",
        )
        self.notebook.select(self.diagnostics_tab)


def main() -> None:
    root = tk.Tk()
    CropAnalyzerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
