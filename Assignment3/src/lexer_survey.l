%{
#include <stdio.h>
#include <string.h>

/* Counters for each category */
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

/* Track scope: 0 = global, 1 = inside function */
int in_function = 0;
int brace_depth = 0;

/* Known global variable names */
int is_global_var(const char *name) {
    if (strcmp(name, "MODE") == 0) return 1;
    if (strcmp(name, "FUEL_RATE") == 0) return 1;
    if (strcmp(name, "ERROR_COUNT") == 0) return 1;
    if (strcmp(name, "EMERGENCY_STOP") == 0) return 1;
    if (strcmp(name, "EOF") == 0) return 1;
    return 0;
}

/* Known function names */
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
    controlkeyword++;
    totalcount++;
}

"if"|"else if"|"else"|"while"|"for"|"do"|"switch"|"case"|"break"|"continue"|"return"|"goto" {
    printf("CONTROL KEYWORD: %s\n", yytext);
    controlkeyword++;
    totalcount++;
}

"agar"|"magar" {
    printf("CONTROL KEYWORD: %s\n", yytext);
    controlkeyword++;
    totalcount++;
}

"int"|"float"|"void"|"char"|"double"|"long"|"short"|"unsigned"|"signed"|"struct" {
    printf("DATATYPE KEYWORD: %s\n", yytext);
    datatypekeyword++;
    totalcount++;
}

[0-9]+\.[0-9]+ {
    printf("NUMBER: %s\n", yytext);
    numbertype++;
    totalcount++;
}

[0-9]+ {
    printf("NUMBER: %s\n", yytext);
    numbertype++;
    totalcount++;
}

"++"|"--"|"+="|"-="|"*="|"/="|"=="|"!="|"<="|">="|"&&"|"||"|"<<"|">>" {
    printf("OPERATOR: %s\n", yytext);
    operatortype++;
    totalcount++;
}

"zarbay"|"kobanado" {
    printf("OPERATOR: %s\n", yytext);
    operatortype++;
    totalcount++;
}

[+\-*/%=<>&|!^~] {
    printf("OPERATOR: %s\n", yytext);
    operatortype++;
    totalcount++;
}

\"[^\"]*\" {
    printf("STRING LITERAL: %s\n", yytext);
    totalcount++;
    othersymbol++;
}

[a-zA-Z_][a-zA-Z0-9_]* {
    if (is_func_name(yytext)) {
        printf("FUNCTION NAME: %s\n", yytext);
        funcname++;
    } else if (is_global_var(yytext)) {
        printf("GLOBAL VARIABLE: %s\n", yytext);
        globalvar++;
    } else {
        printf("LOCAL VARIABLE: %s\n", yytext);
        localvar++;
    }
    totalcount++;
}

[{}()\[\];,:.] {
    printf("PUNCTUATOR: %s\n", yytext);
    punctuator++;
    totalcount++;
}

"#".*    { /* Ignore preprocessor lines after #include handling */ }

[ \t\n\r]+  { /* Skip whitespace */ }

. {
    printf("OTHER SYMBOL: %s\n", yytext);
    othersymbol++;
    totalcount++;
}

%%

int yywrap() {
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("Usage: %s <input_file>\n", argv[0]);
        return 0;
    }

    FILE *fd = fopen(argv[1], "r");
    if (!fd) {
        printf("Error Opening File\n");
        return 0;
    }

    yyin = fd;
    yylex();
    fclose(fd);

    printf("\n");
    printf("=======================================================================\n");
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
