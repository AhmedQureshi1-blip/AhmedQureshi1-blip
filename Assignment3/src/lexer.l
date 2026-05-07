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

int yywrap() {
    return 1;
}
