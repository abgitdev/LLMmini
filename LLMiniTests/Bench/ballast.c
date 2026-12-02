/* Keep a measured, wired allocation resident for the lifetime of this child. */
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

int main(void) {
    const size_t bytes = (size_t)16 << 30;
    struct rlimit limit;
    if (getrlimit(RLIMIT_MEMLOCK, &limit) != 0) {
        perror("getrlimit");
        return 1;
    }
    if (limit.rlim_max < bytes) {
        fprintf(stderr, "hard RLIMIT_MEMLOCK = %llu bytes\n", (unsigned long long)limit.rlim_max);
        return 1;
    }
    if (limit.rlim_cur < bytes) {
        limit.rlim_cur = bytes;
        if (setrlimit(RLIMIT_MEMLOCK, &limit) != 0) {
            perror("setrlimit");
            return 1;
        }
    }
    void *memory = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (memory == MAP_FAILED || mlock(memory, bytes) != 0) {
        perror(memory == MAP_FAILED ? "mmap" : "mlock");
        return 1;
    }
    printf("locked %zu\n", bytes);
    fflush(stdout);
    for (;;) pause();
}
