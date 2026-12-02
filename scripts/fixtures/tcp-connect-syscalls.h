// Redirect only this translation unit; libc and the test runner stay untouched.
#pragma once
// Darwin gives connect/close existing asm aliases. Hide those declarations
// before declaring the test-only aliases; undefine before the C++ class header.
#define socket qa_tcp_decl_socket
#define connect qa_tcp_decl_connect
#define shutdown qa_tcp_decl_shutdown
#define close qa_tcp_decl_close
#include <sys/socket.h>
#include <unistd.h>
#undef socket
#undef connect
#undef shutdown
#undef close

extern "C" int socket(int, int, int) __asm__("_qa_tcp_socket");
extern "C" int connect(int, const sockaddr*, socklen_t)
    __asm__("_qa_tcp_connect");
extern "C" int shutdown(int, int) __asm__("_qa_tcp_shutdown");
extern "C" int close(int) __asm__("_qa_tcp_close");

#ifdef QA_TCP_REAL_FDS
// Observe the actual source call immediately before the real libc++ sleep.
// Include the standard header first so only this TU's call is instrumented.
#include <thread>
extern "C" void qa_tcp_before_sleep(long long milliseconds);
#define sleep_for(duration) \
  sleep_for((qa_tcp_before_sleep((duration).count()), (duration)))
#endif
