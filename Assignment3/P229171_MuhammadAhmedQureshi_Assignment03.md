# SE4001 - Software Re-Engineering | Spring 2026

## Assignment 03: Reverse Engineering

**Submitted by:** Muhammad Ahmed Qureshi | Roll No: 22P-9171  
**Submitted to:** Sir Omer Usman

---

## Q0: Legacy Code Linkage

**(a) Name of Legacy Software:** eZ Publish Legacy CMS

**(b) Answer to Q5 in Assignment 2:**  
Recommendation: **PARTIAL GO — Phased Refactor + Selective Rewrite.**  
A full rewrite is not recommended: the business logic embedded across 182,000 lines of PHP would take years to recreate safely. However, operating the system as-is is equally untenable given 3 Critical CVEs in production-facing libraries and active SQL injection vectors. The recommended path is a phased approach: (1) immediately patch or retire libraries with Critical CVEs, (2) refactor the kernel and DB layer to eliminate deprecated functions, (3) rewrite authentication and the templating engine, and (4) introduce automated testing.

**(c) Call Graph:**  
For this assignment, we use the **sample fuel injection code** provided in the assignment annexure. The code models fuel injection logic in an engine, with custom legacy-style keywords (`agar` for if, `magar` for else, `zarbay` for multiply, `kobanado` for compound assignment). The call graph is as follows:

```
main()
  |-- scanf()
  |-- adjust_engine(signal, temperature)
  |     |-- printf() [CRITICAL warning]
  |     |-- printf() [Error protocol]
  |     |-- goto ERROR_PROTOCOL
  |-- break (on EMERGENCY_STOP)
```

**(d) Function name to test:** `adjust_engine`

---

# 1. Lexical Survey (20 Marks)

## Q1: Symbol Table with Occurrence Frequencies

The lexer file `lexer_survey.l` was written using flex to tokenize the fuel injection source code into 9 categories. The code classifies tokens as: control keywords, datatype keywords, digits/numbers, operators, global variables, local variables, punctuators, function names, and other symbols.

### Lexer Survey Code (`lexer_survey.l`):

```c
%{
#include <stdio.h>
#include <string.h>

int controlkeyword = 0;
int datatypekeyword = 0;
int numbertype = 0;
int operatortype = 0;
int globalvar = 0;
int localvar = 0;
int punctuator = 0;
int funcname = 0;
int othersymbol = 0;
int totalcount = 0;

int is_global_var(const char *name) {
    if (strcmp(name, "MODE") == 0) return 1;
    if (strcmp(name, "FUEL_RATE") == 0) return 1;
    if (strcmp(name, "ERROR_COUNT") == 0) return 1;
    if (strcmp(name, "EMERGENCY_STOP") == 0) return 1;
    if (strcmp(name, "EOF") == 0) return 1;
    return 0;
}

int is_func_name(const char *name) {
    if (strcmp(name, "adjust_engine") == 0) return 1;
    if (strcmp(name, "main") == 0) return 1;
    if (strcmp(name, "printf") == 0) return 1;
    if (strcmp(name, "scanf") == 0) return 1;
    return 0;
}
%}

%%
"#include"[ \t]*"<"[a-zA-Z_\.]+>"" {
    printf("CONTROL KEYWORD: %s\n", yytext);
    controlkeyword++; totalcount++;
}
"if"|"else if"|"else"|"while"|"for"|"do"|"switch"|"case"|"break"|"continue"|"return"|"goto" {
    printf("CONTROL KEYWORD: %s\n", yytext);
    controlkeyword++; totalcount++;
}
"agar"|"magar" {
    printf("CONTROL KEYWORD: %s\n", yytext);
    controlkeyword++; totalcount++;
}
"int"|"float"|"void"|"char"|"double"|"long"|"short"|"unsigned"|"signed"|"struct" {
    printf("DATATYPE KEYWORD: %s\n", yytext);
    datatypekeyword++; totalcount++;
}
[0-9]+\.[0-9]+ { printf("NUMBER: %s\n", yytext); numbertype++; totalcount++; }
[0-9]+          { printf("NUMBER: %s\n", yytext); numbertype++; totalcount++; }
"++"|"--"|"+="|"-="|"*="|"/="|"=="|"!="|"<="|">="|"&&"|"||"|"<<"|">>" {
    printf("OPERATOR: %s\n", yytext); operatortype++; totalcount++;
}
"zarbay"|"kobanado" {
    printf("OPERATOR: %s\n", yytext); operatortype++; totalcount++;
}
[+\-*/%=<>&|!^~] { printf("OPERATOR: %s\n", yytext); operatortype++; totalcount++; }
\"[^\"]*\" { printf("STRING LITERAL: %s\n", yytext); totalcount++; othersymbol++; }
[a-zA-Z_][a-zA-Z0-9_]* {
    if (is_func_name(yytext)) {
        printf("FUNCTION NAME: %s\n", yytext); funcname++;
    } else if (is_global_var(yytext)) {
        printf("GLOBAL VARIABLE: %s\n", yytext); globalvar++;
    } else {
        printf("LOCAL VARIABLE: %s\n", yytext); localvar++;
    }
    totalcount++;
}
[{}()\[\];,:.] { printf("PUNCTUATOR: %s\n", yytext); punctuator++; totalcount++; }
"#".*    { }
[ \t\n\r]+  { }
. { printf("OTHER SYMBOL: %s\n", yytext); othersymbol++; totalcount++; }
%%

int yywrap() { return 1; }

int main(int argc, char **argv) {
    if (argc < 2) { printf("Usage: %s <input_file>\n", argv[0]); return 0; }
    FILE *fd = fopen(argv[1], "r");
    if (!fd) { printf("Error Opening File\n"); return 0; }
    yyin = fd; yylex(); fclose(fd);
    printf("\n=======================================================================\n");
    printf("                     SYMBOL TABLE SUMMARY                              \n");
    printf("=======================================================================\n");
    printf("%-25s %-20s %-20s\n", "Category Name", "Occurrence Count", "Occurrence Frequency");
    printf("-----------------------------------------------------------------------\n");
    printf("%-25s %-20d %-20.4f\n", "Control Keywords",   controlkeyword,  (float)controlkeyword / totalcount);
    printf("%-25s %-20d %-20.4f\n", "Datatype Keywords",  datatypekeyword, (float)datatypekeyword / totalcount);
    printf("%-25s %-20d %-20.4f\n", "Digits/Numbers",     numbertype,      (float)numbertype / totalcount);
    printf("%-25s %-20d %-20.4f\n", "Operators",          operatortype,    (float)operatortype / totalcount);
    printf("%-25s %-20d %-20.4f\n", "Global Variables",   globalvar,       (float)globalvar / totalcount);
    printf("%-25s %-20d %-20.4f\n", "Local Variables",    localvar,        (float)localvar / totalcount);
    printf("%-25s %-20d %-20.4f\n", "Punctuators",        punctuator,      (float)punctuator / totalcount);
    printf("%-25s %-20d %-20.4f\n", "Function Names",     funcname,        (float)funcname / totalcount);
    printf("%-25s %-20d %-20.4f\n", "Other Symbols",      othersymbol,     (float)othersymbol / totalcount);
    printf("-----------------------------------------------------------------------\n");
    printf("%-25s %-20d %-20s\n", "TOTAL", totalcount, "1.0000");
    printf("=======================================================================\n");
    return 1;
}
```

### Compilation:
```bash
flex -o lexer_survey.c lexer_survey.l
gcc -o lexer_survey lexer_survey.c
./lexer_survey fuelinjection.c
```

### Output — Symbol Table Summary:

| Category Name | Occurrence Count | Occurrence Frequency |
|---|---|---|
| Control Keywords | 15 | 0.0746 |
| Datatype Keywords | 11 | 0.0547 |
| Digits/Numbers | 21 | 0.1045 |
| Operators | 29 | 0.1443 |
| Global Variables | 20 | 0.0995 |
| Local Variables | 19 | 0.0945 |
| Punctuators | 77 | 0.3831 |
| Function Names | 6 | 0.0299 |
| Other Symbols | 3 | 0.0149 |
| **TOTAL** | **201** | **1.0000** |

**Note:** The 3 "Other Symbols" correspond to 3 string literals in the source code (format strings for `printf` and `scanf`). These are classified as string literals rather than fitting neatly into the 8 primary categories. In an ideal fully-refined lexer, string literals could be given their own category to achieve 0 in "Other Symbols."

---

# 2. Syntactic Analysis (40 Marks)

## Q2: Modified Lexer File (`lexer.l`)

The lexer was rewritten for parser integration. It returns individual tokens rather than categories. Custom keywords `agar`, `magar`, `zarbay`, and `kobanado` are mapped to their standard equivalents:

```c
%{
#include "parser.tab.h"
%}

%%
"if"                        { return IF; }
"else"                      { return ELSE; }
"while"                     { return WHILE; }
"return"                    { return RETURN; }
"goto"                      { return GOTO; }
"break"                     { return BREAK; }
"agar"                      { return IF; }
"magar"                     { return ELSE; }
"zarbay"                    { return '*'; }
"kobanado"                  { return KOBANADO; }
"int"|"float"|"void"|"char"|"double" { return TYPE; }
"EOF"                       { return EOFTOKEN; }
[a-zA-Z_][a-zA-Z0-9_]*     { return IDENTIFIER; }
[0-9]+\.[0-9]+              { return NUMBER; }
[0-9]+                      { return NUMBER; }
\"[^\"]*\"                  { return STRING; }
"&&"                        { return AND; }
"||"                        { return OR; }
"++"|"--"                   { return INCDEC; }
"=="|"!="|"<="|">="         { return COMP; }
"#".*                       { /* Ignore preprocessor directives */ }
[ \t\n\r]+                  { /* Ignore whitespace */ }
.                           { return yytext[0]; }
%%

int yywrap() { return 1; }
```

**Key modifications from the skeleton:**
- Added tokens for `WHILE`, `RETURN`, `GOTO`, `BREAK` (control structures present in the code)
- Added `KOBANADO` as a custom assignment operator token
- Added `INCDEC` for `++` and `--` operators
- Added `EOFTOKEN` for the `EOF` macro used in `scanf` comparison
- Mapped custom keywords: `agar` → `IF`, `magar` → `ELSE`, `zarbay` → `'*'`

## Q3: Modified Parser File (`parser.y`)

The grammar was extended to handle all constructs in the fuel injection code:

```c
%{
#include <stdio.h>
#include <stdlib.h>

void yyerror(const char *s);
int yylex();
extern FILE *yyin;
%}

%token IF ELSE WHILE RETURN GOTO BREAK
%token TYPE IDENTIFIER NUMBER STRING
%token AND OR COMP INCDEC
%token KOBANADO EOFTOKEN

%nonassoc "then"
%nonassoc ELSE

%right '='
%left OR
%left AND
%left COMP '<' '>'
%left '+' '-'
%left '*' '/'
%right '&'
%right INCDEC

%%

program:
    /* empty */
    | program function_def          { printf("AST: Function Definition\n"); }
    | program declaration           { printf("AST: Global Declaration\n"); }
    ;

function_def:
    TYPE IDENTIFIER '(' param_list ')' compound_stmt
    ;

declaration:
    TYPE IDENTIFIER ';'
    | TYPE IDENTIFIER '=' expr ';'
    ;

compound_stmt:
    '{' stmt_list '}'               { printf("AST: Compound Statement\n"); }
    ;

stmt_list:
    /* empty */
    | stmt_list statement
    ;

statement:
    compound_stmt
    | IF '(' expr ')' statement %prec "then"
                                    { printf("AST: IF Statement\n"); }
    | IF '(' expr ')' statement ELSE statement
                                    { printf("AST: IF-ELSE Statement\n"); }
    | WHILE '(' expr ')' statement  { printf("AST: WHILE Loop\n"); }
    | RETURN expr ';'               { printf("AST: Return Statement\n"); }
    | RETURN ';'                    { printf("AST: Return Statement (void)\n"); }
    | GOTO IDENTIFIER ';'          { printf("AST: GOTO Statement\n"); }
    | BREAK ';'                     { printf("AST: Break Statement\n"); }
    | IDENTIFIER ':' statement      { printf("AST: Label Statement\n"); }
    | TYPE IDENTIFIER ';'           { printf("AST: Local Variable Declaration\n"); }
    | TYPE IDENTIFIER '=' expr ';'  { printf("AST: Local Variable Init\n"); }
    | TYPE IDENTIFIER ',' decl_list ';'
                                    { printf("AST: Multiple Variable Declaration\n"); }
    | expr ';'                      { printf("AST: Expression Statement\n"); }
    | ';'
    ;

decl_list:
    TYPE IDENTIFIER
    | TYPE IDENTIFIER ',' decl_list
    ;

param_list:
    /* empty */
    | TYPE IDENTIFIER
    | param_list ',' TYPE IDENTIFIER
    ;

expr:
    IDENTIFIER
    | NUMBER
    | STRING
    | EOFTOKEN
    | '(' expr ')'
    | IDENTIFIER '(' arg_list ')'   { printf("AST: Function Call\n"); }
    | expr '*' expr                 { printf("AST: Multiply Operation\n"); }
    | expr '/' expr                 { printf("AST: Divide Operation\n"); }
    | expr '+' expr                 { printf("AST: Add Operation\n"); }
    | expr '-' expr                 { printf("AST: Subtract Operation\n"); }
    | expr COMP expr                { printf("AST: Comparison Operation\n"); }
    | expr '<' expr                 { printf("AST: Less-Than Operation\n"); }
    | expr '>' expr                 { printf("AST: Greater-Than Operation\n"); }
    | expr AND expr                 { printf("AST: Logical AND\n"); }
    | expr OR expr                  { printf("AST: Logical OR\n"); }
    | IDENTIFIER '=' expr           { printf("AST: Assignment\n"); }
    | IDENTIFIER KOBANADO expr      { printf("AST: Kobanado Assignment\n"); }
    | IDENTIFIER INCDEC             { printf("AST: Increment/Decrement\n"); }
    | '&' IDENTIFIER                { printf("AST: Address-Of\n"); }
    | '-' expr                      { printf("AST: Unary Minus\n"); }
    ;

arg_list:
    /* empty */
    | expr
    | arg_list ',' expr
    ;

%%

void yyerror(const char *s) {
    fprintf(stderr, "Syntactic Error: %s\n", s);
}

int main(int argc, char *argv[]) {
    if (argc > 1) {
        FILE *fp = fopen(argv[1], "r");
        if (fp) { yyin = fp; }
        else { fprintf(stderr, "Error opening file\n"); return -1; }
    } else {
        printf("Provide source code filename as argument\n"); return -1;
    }
    yyparse();
    printf("\nParsing Complete.\n");
    return 0;
}
```

**Key additions to the skeleton grammar:**
- `function_def` and `declaration` rules to handle top-level structures
- `compound_stmt` and `stmt_list` for block parsing
- `WHILE`, `RETURN`, `GOTO`, `BREAK` statement rules
- `IDENTIFIER ':' statement` for label handling (goto targets)
- `TYPE IDENTIFIER ',' decl_list` for multi-variable declarations (`int s, float t, float rate;`)
- `IDENTIFIER KOBANADO expr` for the custom `kobanado` operator
- `IDENTIFIER INCDEC` for `++`/`--`
- `'-' expr` for unary minus (e.g., `MODE = -1`)
- `EOFTOKEN` as a terminal expression

## Q4: Parser Output

**Compilation commands:**
```bash
bison -d parser.y -o parser.tab.c
flex -o lex.yy.c lexer.l
gcc -o myparser parser.tab.c lex.yy.c
./myparser fuelinjection.c
```

**Output:**
```
AST: Global Declaration
AST: Global Declaration
AST: Global Declaration
AST: Global Declaration
AST: Less-Than Operation
AST: Increment/Decrement
AST: Expression Statement
AST: GOTO Statement
AST: Compound Statement
AST: IF Statement
AST: Greater-Than Operation
AST: Assignment
AST: Expression Statement
AST: Multiply Operation
AST: Assignment
AST: Expression Statement
AST: Compound Statement
AST: Less-Than Operation
AST: Assignment
AST: Expression Statement
AST: Multiply Operation
AST: Assignment
AST: Expression Statement
AST: Compound Statement
AST: Assignment
AST: Expression Statement
AST: Less-Than Operation
AST: Kobanado Assignment
AST: Expression Statement
AST: Compound Statement
AST: Assignment
AST: Expression Statement
AST: Compound Statement
AST: IF-ELSE Statement
AST: Compound Statement
AST: IF-ELSE Statement
AST: IF-ELSE Statement
AST: Comparison Operation
AST: Greater-Than Operation
AST: Logical AND
AST: Function Call
AST: Expression Statement
AST: Assignment
AST: Expression Statement
AST: Compound Statement
AST: IF Statement
AST: Return Statement
AST: Function Call
AST: Expression Statement
AST: Label Statement
AST: Unary Minus
AST: Assignment
AST: Expression Statement
AST: Assignment
AST: Expression Statement
AST: Compound Statement
AST: Function Definition
AST: Multiple Variable Declaration
AST: Address-Of
AST: Address-Of
AST: Function Call
AST: Comparison Operation
AST: Function Call
AST: Assignment
AST: Expression Statement
AST: Break Statement
AST: IF Statement
AST: Compound Statement
AST: WHILE Loop
AST: Return Statement
AST: Compound Statement
AST: Function Definition

Parsing Complete.
```

The parser successfully parsed the entire fuel injection source code without any syntactic errors. The AST output shows a bottom-up trace of the parse tree construction.

## Q5: Parser State Machine Graph

Generated using:
```bash
bison -d --graph=parser.gv parser.y
dot -Tpng parser.gv -o parser_state_machine.png
```

The state machine graph file `parser_state_machine.gv` is included in the `graphs/` directory. The graph was successfully generated and visualized. Bison reported 9 shift/reduce conflicts, which are expected for C-like grammars with the dangling else ambiguity and expression precedence.

*(See attached file: `graphs/parser_state_machine.png`)*

---

## Q6–Q15: nuces-graph Analysis

The `nuces-graph` library was cloned, built, and used to analyze the parser state machine graph.

```bash
git clone https://github.com/omar-khan/nuces-graph
cd nuces-graph
./autogen.sh && ./configure && make && make tests
```

The `tests/dotimport` tool was run on the parser state machine graph:
```bash
LD_LIBRARY_PATH=../lib ./dotimport parser_state_machine.gv
```

### Q6: How are god object states being determined?

God object states are determined by analyzing the **fan-in** and **fan-out** of each vertex (state) in the parser's state machine graph. A state with an unusually high number of incoming transitions (fan-in) or outgoing transitions (fan-out) relative to the graph average is flagged as a "god object." Specifically, the library computes the degree (in-degree + out-degree) of each node and identifies states whose combined degree exceeds a threshold (typically the mean degree + standard deviation). These states represent parser states that handle too many transitions — they are the grammar's equivalent of "god classes" in OOP, where a single state tries to do too much.

### Q7: What are the small symbols (bullet points) that appear in vertices?

The small bullet symbols `•` (dots) in the vertices represent the **parser position marker** in each grammar rule. In LR parser theory, this is called the "dot" or "position indicator." For example, `expr: IDENTIFIER '=' • expr` means the parser has already consumed `IDENTIFIER` and `'='` and is now expecting to see an `expr`. The dot shows how far the parser has progressed through each production rule in that particular state.

### Q8: How many states have been identified as god object states?

**16 states** have been identified as god object states.

### Q9: Which states are they?

The god object states and their fan-in/fan-out characteristics are:

| # | Fan-In | Fan-Out | Description |
|---|--------|---------|-------------|
| 1 | 5 | 20 | Statement dispatch state (handles all statement types) |
| 2 | 0 | 26 | Initial program state (entry point, dispatches to all top-level rules) |
| 3 | 0 | 25 | Program-level rule state |
| 4 | 0 | 25 | Program-level rule state |
| 5 | 7 | 24 | Expression start state (entry for all expression types) |
| 6 | 1 | 25 | Expression continuation state |
| 7 | 7 | 24 | Expression start state (duplicate context) |
| 8 | 8 | 16 | Binary operator expression state |
| 9 | 8 | 16 | Binary operator expression state |
| 10 | 8 | 19 | Operator precedence resolution state |
| 11 | 8 | 19 | Operator precedence resolution state |
| 12 | 17 | 2 | High fan-in terminal (NUMBER/IDENTIFIER reduction) |
| 13 | 18 | 1 | High fan-in terminal (expression reduction target) |
| 14 | 18 | 1 | High fan-in terminal (expression reduction target) |
| 15 | 17 | 2 | High fan-in terminal |
| 16 | 18 | 1 | High fan-in terminal |

These god objects fall into two categories:
- **High fan-out states** (states 1–11): States that dispatch to many different grammar alternatives (e.g., the `expr` rule which has 18 alternatives)
- **High fan-in states** (states 12–16): Terminal/leaf states that many different expression paths converge into

### Q10: Grammar modification to reduce god states

To reduce the number of god object states, the `expr` rule (which has 18 alternatives and causes the most god states) can be factored into a hierarchy:

```
expr        → assign_expr
assign_expr → or_expr | IDENTIFIER '=' assign_expr | IDENTIFIER KOBANADO assign_expr
or_expr     → and_expr | or_expr OR and_expr
and_expr    → comp_expr | and_expr AND comp_expr
comp_expr   → add_expr | comp_expr COMP add_expr | comp_expr '<' add_expr | comp_expr '>' add_expr
add_expr    → mul_expr | add_expr '+' mul_expr | add_expr '-' mul_expr
mul_expr    → unary_expr | mul_expr '*' unary_expr | mul_expr '/' unary_expr
unary_expr  → primary | '-' unary_expr | '&' IDENTIFIER
primary     → IDENTIFIER | NUMBER | STRING | EOFTOKEN | '(' expr ')' | IDENTIFIER '(' arg_list ')'
             | IDENTIFIER INCDEC
```

This stratified approach breaks the monolithic `expr` rule into 8 smaller rules, each with 2–4 alternatives instead of one rule with 18. This would reduce fan-out from the expression-related states significantly.

### Q11: Tightly coupled states

**6 tightly coupled pairs** were identified:

| Pair | Similarity | States Involved |
|------|-----------|-----------------|
| 1 | 0.83 | Nodes 28 & 29 (expr OR and expr COMP states) |
| 2 | 0.83 | Nodes 30 & 31 (expr '<' and expr '>' states) |
| 3 | 0.81 | Nodes 14 & 11 (unary '-' expr and NUMBER terminal) |
| 4 | 0.88 | Nodes 14 & 16 (unary '-' expr and '(' expr ')' states) |
| 5 | 0.81 | Nodes 16 & 11 ('(' expr ')' and NUMBER terminal) |
| 6 | 0.88 | Nodes 16 & 14 (same as pair 4, bidirectional) |

Technically, these tightly coupled pairs indicate **duplicate or near-duplicate grammar rules** — rules whose parser states share most of the same lookahead/transition sets. For example, `expr '<' expr` and `expr '>' expr` (nodes 30 & 31) have near-identical structure, differing only in the operator token.

### Q12: Grammar modification to reduce tight coupling

To reduce tight coupling:

1. **Merge `<` and `>` with `COMP`:** Instead of having separate rules for `<`, `>`, `==`, `!=`, `<=`, `>=`, combine them all under a single `COMP` token in the lexer:
   ```
   "<"|">"|"=="|"!="|"<="|">=" { return COMP; }
   ```
   Then reduce `expr '<' expr`, `expr '>' expr`, and `expr COMP expr` to a single rule:
   ```
   expr: expr COMP expr
   ```

2. **Merge `OR` and `AND` into precedence levels only** using Bison's `%left` directives rather than separate grammar rules, since their structure is identical.

### Q13: Cliques, Maximal Cliques, and Maximum Cliques

- **Clique:** A clique in a graph is a subset of vertices such that every pair of vertices in the subset is connected by an edge. In the context of parser state machines, a clique is a set of states where every state has a direct transition to every other state in the set.

- **Maximal Clique:** A maximal clique is a clique that cannot be extended — adding any other vertex from the graph would break the "all connected" property. It is not necessarily the largest clique, just one that is as big as it can be locally.

- **Maximum Clique:** The maximum clique is the largest maximal clique in the graph (i.e., the one with the most vertices). There may be multiple maximum cliques of the same size.

In the nuces-graph code logic, cliques are used to identify **groups of tightly coupled parser states** that all share transitions with each other. Large cliques indicate ambiguity in the grammar — the parser must consider all states in the clique when resolving a single expression, leading to excessive parser activity and potential shift/reduce conflicts.

### Q14: Largest clique size and members

The **largest clique found has size 6**. Seven such maximum cliques of size 6 were identified:

- **Clique 1:** {State 14 (unary '-'), State 15 ('&' IDENTIFIER), State 16 ('(' expr ')'), State 64 (RETURN expr), State 91 (IF condition), State 92 (WHILE condition)}
- **Clique 2:** {State 13 (EOFTOKEN), State 14, State 16, State 64, State 91, State 92}
- **Clique 3:** {State 12 (STRING), State 14, State 16, State 64, State 91, State 92}
- **Clique 4:** {State 11 (NUMBER), State 14, State 16, State 64, State 91, State 92}
- **Clique 5:** {State 10 (IDENTIFIER), State 11, State 14, State 16, State 30 (expr '<'), State 31 (expr '>')}
- **Clique 6:** {State 10, State 11, State 14, State 16, State 28 (expr OR), State 29 (expr COMP)}
- **Clique 7:** {State 10, State 11, State 14, State 16, State 22 (assignment '='), State 23 (function call '(')}

These cliques show that the core expression states (IDENTIFIER, NUMBER, unary operators, parenthesized expressions) form dense interconnections with control-flow states (IF, WHILE, RETURN). This is because expressions can appear in many contexts.

### Q15: Grammar modification to reduce cliques

To reduce the number and size of maximum cliques:

1. **Separate expression contexts from statement contexts:** Instead of allowing the same `expr` rule everywhere, create `condition_expr` for use in `if(...)` and `while(...)` which excludes assignment expressions:
   ```
   condition_expr: or_expr;  /* No assignments allowed in conditions */
   statement: IF '(' condition_expr ')' statement ...
   ```

2. **Factor the grammar into precedence levels** (as described in Q10). This breaks the monolithic expression rule into a hierarchy, reducing the number of states that need to be mutually reachable.

3. **Use `%prec` directives more aggressively** to resolve ambiguities declaratively instead of adding more grammar rules, which reduces the number of states in the automaton.

With these changes, the maximum clique size could be reduced from 6 to approximately 3–4.

---

# 3. Code Flow Analysis (40 Marks)

For flow analysis, **Option 1 (clang/LLVM)** was used since the base code is C.

### Approach

The fuel injection code was first translated to standard C (replacing custom keywords with their C equivalents: `agar`→`if`, `magar`→`else`, `zarbay`→`*`, `kobanado`→`-=`) and then processed through LLVM:

```bash
# Step 1: Emit LLVM IR
clang -S -emit-llvm -O0 -Xclang -disable-O0-optnone fuelinjection_std.c

# Step 2: Apply SSA (mem2reg pass)
opt -S -passes='mem2reg' fuelinjection_std.ll -o fuelinjection_ssa.ll

# Step 3: Generate Control Flow Graph (dot-cfg pass)
opt -passes='dot-cfg' -disable-output fuelinjection_ssa.ll
```

This generated two CFG dot files:
- `.adjust_engine.dot` — CFG for the `adjust_engine` function
- `.main.dot` — CFG for the `main` function

These were converted to PNG using:
```bash
dot -Tpng .adjust_engine.dot -o cfg_adjust_engine.png
dot -Tpng .main.dot -o cfg_main.png
```

*(See attached files: `graphs/cfg_adjust_engine.png`, `graphs/cfg_main.png`)*

### Q16: God objects in the Control Flow Graph

In the CFG of `adjust_engine`, the **entry block** acts as a god object — it contains the initial `signal < 0` check and branches to either the error handling path or the temperature-based decision chain. This block has a high fan-out (2 major branches) and connects to the most subsequent blocks.

The `main` function's CFG is simpler and does not exhibit significant god object characteristics. Its entry block transitions linearly into the while-loop condition check.

**No additional god objects** were reported in the control flow graph beyond the entry blocks, as CFG nodes represent basic blocks (straight-line code sequences) rather than the full grammar states. CFGs are inherently more structured than parser state machines.

### Q17: Most coupled portion of the code

The most coupled portion of the code is the **temperature-based decision chain** in `adjust_engine`:
```c
agar(temperature > 100.0) { ... }
magar agar(temperature < 20.0) { ... }
magar { ... if (temperature < 50) { ... } else { ... } }
```

This section involves:
- **Coupling size:** 5 basic blocks in the CFG are tightly interconnected through the if-else if-else chain
- **Code involved:** Lines 14–29 of the source (`agar`/`magar` chain with nested if-else)

The nested `if` inside the `magar` block adds an additional level of coupling, resulting in a branching structure where the outcomes of temperature comparisons are all interdependent. In the CFG, these blocks form a diamond/cascade pattern with multiple merge points.

### Q18: Cyclomatic Complexity

Cyclomatic complexity is computed using the formula:

**M = E − N + 2P**

Where:
- E = number of edges in the CFG
- N = number of nodes (basic blocks)
- P = number of connected components (1 per function)

From the LLVM-generated CFGs:

**`adjust_engine` function:**
- N = 17 nodes (basic blocks)
- E = 22 edges
- P = 1
- **M = 22 − 17 + 2(1) = 7**

**`main` function:**
- N = 6 nodes
- E = 7 edges
- P = 1
- **M = 7 − 6 + 2(1) = 3**

| Function | Nodes (N) | Edges (E) | Cyclomatic Complexity (M) | Assessment |
|---|---|---|---|---|
| `adjust_engine` | 17 | 22 | **7** | Moderate complexity — has multiple branching paths (if/else if/else, goto, nested if) |
| `main` | 6 | 7 | **3** | Low complexity — simple while loop with one conditional break |

**Interpretation:** The `adjust_engine` function has a cyclomatic complexity of 7, meaning there are 7 linearly independent paths through the function. This is moderate and within acceptable limits (typically <10 is considered manageable). However, the use of `goto` and the nested branching structure contribute to this complexity. Refactoring the error handling from `goto` to early returns and splitting the temperature decision logic into a separate function would reduce the complexity to approximately 4–5 per function.

---

## Appendix A: Source Files

All source files are included in the `src/` directory:
- `fuelinjection.c` — Original fuel injection code with custom keywords
- `fuelinjection_std.c` — Standardized C version for LLVM analysis
- `lexer_survey.l` — Flex lexer for lexical survey (Q1)
- `lexer.l` — Flex lexer for parser integration (Q2)
- `parser.y` — Bison parser with grammar rules (Q3)

## Appendix B: Output Files

- `outputs/lexer_survey_output.txt` — Full lexer survey output
- `outputs/parser_output.txt` — Full parser AST output
- `outputs/nuces_graph_output.txt` — nuces-graph analysis output

## Appendix C: Graph Files

- `graphs/parser_state_machine.gv` — Bison-generated state machine (Graphviz source)
- `graphs/parser_state_machine.png` — State machine visualization
- `graphs/cfg_adjust_engine.dot` — LLVM CFG for adjust_engine (Graphviz source)
- `graphs/cfg_adjust_engine.png` — CFG visualization for adjust_engine
- `graphs/cfg_main.dot` — LLVM CFG for main (Graphviz source)
- `graphs/cfg_main.png` — CFG visualization for main

---

**Muhammad Ahmed Qureshi | 22P-9171**
