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
    IDENTIFIER                      { /* AST: Identifier */ }
    | NUMBER                        { /* AST: Number Literal */ }
    | STRING                        { /* AST: String Literal */ }
    | EOFTOKEN                      { /* AST: EOF token */ }
    | '(' expr ')'                  { /* AST: Parenthesized Expr */ }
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
        if (fp) {
            yyin = fp;
        } else {
            fprintf(stderr, "Error opening file\n");
            return -1;
        }
    } else {
        printf("Provide source code filename as argument\n");
        return -1;
    }
    yyparse();
    printf("\nParsing Complete.\n");
    return 0;
}
