#include <stdio.h>

int MODE = 0;
float FUEL_RATE = 0.0;
int ERROR_COUNT = 0;
int EMERGENCY_STOP = 0;

float adjust_engine(int signal, float temperature) {
    if (signal < 0) {
        ERROR_COUNT++;
        goto ERROR_PROTOCOL;
    }

    if (temperature > 100.0) {
        MODE = 2;
        FUEL_RATE = temperature * 0.45;
    }
    else if (temperature < 20.0) {
        MODE = 1;
        FUEL_RATE = temperature * 0.85;
    }
    else {
        MODE = 0;
        if (temperature < 50) {
            FUEL_RATE -= 25.0;
        } else {
            FUEL_RATE = 45.0;
        }
    }

    if (MODE == 2 && FUEL_RATE > 80.0) {
        printf("CRITICAL: High injection in Overheat mode!\n");
        EMERGENCY_STOP = 1;
    }
    return FUEL_RATE;

ERROR_PROTOCOL:
    printf("Signal Error detected: %d\n", signal);
    MODE = -1;
    FUEL_RATE = 0.0;
    return FUEL_RATE;
}

int main() {
    int s;
    float t, rate;
    while (scanf("%d %f", &s, &t) != EOF) {
        rate = adjust_engine(s, t);
        if (EMERGENCY_STOP) break;
    }
    return 0;
}
