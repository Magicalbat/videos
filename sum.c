// To compile with more simd, use -mavx2

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef uint64_t u64;
typedef double f64;

int main(int argc, char** argv) {
    if (argc <= 1) {
        printf("You must provide an argument\n");
        return 1;
    }

    char* unused;
    f64 x = strtod(argv[1], &unused);

    f64 sum = 0;
    for (u64 i = 0; i < 1000000000; i++) {
#pragma clang fp reassociate(on)
        sum += x;
    }

    printf("Sum: %f\n", sum);

    return 0;
}

