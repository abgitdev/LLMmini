// Behavioral oracle for the actual distributed/utils.cpp, without networking.
#include <cerrno>
#include <iomanip>
#include <iostream>
#include <mach-o/dyld.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "mlx/distributed/utils.h"

namespace {
int sockets = 0, connects = 0, shutdowns = 0, closes = 0;
int succeeds_on = 0;
bool socket_fails = false, bad_call = false;
std::vector<std::pair<int, int>> callbacks;
std::vector<std::string> events;
mlx::core::distributed::detail::address_t address{};
constexpr int descriptor_base = 100000;
bool issued(int fd) { return fd > descriptor_base && fd <= descriptor_base + sockets; }
}

extern "C" int qa_tcp_socket(int domain, int type, int protocol) {
  ++sockets;
  bad_call |= domain != AF_INET || type != SOCK_STREAM || protocol != 0;
  events.push_back("socket");
  errno = EACCES;
  return socket_fails ? -1 : descriptor_base + sockets;
}
extern "C" int qa_tcp_connect(int fd, const sockaddr* addr, socklen_t length) {
  ++connects;
  bad_call |= !issued(fd) || addr != address.get() || length != address.len;
  events.push_back("connect:" + std::to_string(fd));
  errno = ECONNREFUSED;
  return connects == succeeds_on ? 0 : -1;
}
extern "C" int qa_tcp_shutdown(int fd, int how) {
  ++shutdowns;
  bad_call |= !issued(fd) || how != 2;
  events.push_back("shutdown:" + std::to_string(fd));
  return 0;
}
extern "C" int qa_tcp_close(int fd) {
  ++closes;
  bad_call |= !issued(fd);
  events.push_back("close:" + std::to_string(fd));
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string scenario = argv[1];
  int retries = 0, attempts = 0, failures = 0, cleanup = 0;
  bool invalid = false, detached = false, use_callback = true;
  std::string expected_exception = "none", expected_message;
  if (scenario == "invalid-zero" || scenario == "invalid-negative") {
    retries = scenario == "invalid-zero" ? 0 : -1;
    invalid = true;
    expected_exception = "invalid_argument";
  } else {
    retries = scenario.rfind("one-", 0) == 0 ? 1 : 5;
    if (scenario == "one-socket-error" || scenario == "five-socket-error") {
      socket_fails = true;
      attempts = 1;
      expected_exception = "runtime_error";
      expected_message = "[tcp-regression] Couldn't create socket to connect (error: " + std::to_string(EACCES) + ")";
    } else if (scenario == "one-immediate" || scenario == "five-immediate") {
      succeeds_on = 1;
      attempts = 1;
      detached = retries == 1;
      cleanup = detached ? 0 : 1;
    } else if (scenario == "one-exhausted" || scenario == "five-exhausted" || scenario == "five-exhausted-no-callback") {
      attempts = failures = retries;
      use_callback = scenario != "five-exhausted-no-callback";
      expected_exception = "runtime_error";
      expected_message = "[tcp-regression] Couldn't connect (error: " + std::to_string(ECONNREFUSED) + ")";
    } else if (scenario == "five-final-success") {
      succeeds_on = attempts = 5;
      failures = 4;
      cleanup = 1;
    } else return 2;
  }
  address.len = sizeof(address.addr);
  std::function<void(int, int)> cb;
  if (use_callback) cb = [](int attempt, int wait) {
    callbacks.emplace_back(attempt, wait);
    events.push_back("callback:" + std::to_string(attempt) + ":" + std::to_string(wait));
  };
  std::string exception = "none", message;
  bool returned = false;
  int descriptor = -1;
  try {
    auto socket = mlx::core::distributed::detail::TCPSocket::connect(
        "[tcp-regression]", address, retries, 0, cb);
    returned = true;
    // Detach every unexpected baseline return, including indeterminate values.
    // No such value can reach a real descriptor operation in this executable.
    descriptor = invalid || detached ? socket.detach() : static_cast<int>(socket);
  } catch (const std::invalid_argument& e) {
    exception = "invalid_argument"; message = e.what();
  } catch (const std::runtime_error& e) {
    exception = "runtime_error"; message = e.what();
  } catch (const std::exception& e) {
    exception = "other_std_exception"; message = e.what();
  } catch (...) {
    exception = "other_exception";
  }
  std::vector<std::string> expected_events;
  for (int i = 0; i < attempts; ++i) {
    expected_events.push_back("socket");
    if (!socket_fails) {
      expected_events.push_back("connect:" + std::to_string(descriptor_base + i + 1));
      // Failed attempts now close before callback/backoff (A1 ownership fix).
      if (i < failures)
        expected_events.push_back("close:" + std::to_string(descriptor_base + i + 1));
      if (i < failures && use_callback)
        expected_events.push_back("callback:" + std::to_string(i) + ":0");
    }
  }
  if (cleanup) {
    expected_events.push_back("shutdown:" + std::to_string(descriptor_base + attempts));
    expected_events.push_back("close:" + std::to_string(descriptor_base + attempts));
  }
  bool passed = exception == expected_exception && !bad_call && events == expected_events;
  passed &= sockets == attempts && connects == (socket_fails ? 0 : attempts);
  passed &= shutdowns == cleanup && closes == failures + cleanup;
  passed &= callbacks.size() == static_cast<size_t>(use_callback ? failures : 0);
  for (size_t i = 0; i < callbacks.size(); ++i)
    passed &= callbacks[i] == std::make_pair(static_cast<int>(i), 0);
  if (invalid) {
    passed &= !returned && message.find("num_retries") != std::string::npos &&
        message.find("positive") != std::string::npos;
  } else if (expected_exception != "none") {
    passed &= !returned && message == expected_message;
  } else {
    passed &= returned && descriptor == descriptor_base + attempts;
  }
  std::cout << "{\"scenario\":" << std::quoted(scenario)
      << ",\"passed\":" << (passed ? "true" : "false")
      << ",\"exception\":" << std::quoted(exception)
      << ",\"message\":" << std::quoted(message)
      << ",\"returned\":" << (returned ? "true" : "false")
      << ",\"descriptor\":" << descriptor
      << ",\"socketCalls\":" << sockets << ",\"connectCalls\":" << connects
      << ",\"shutdownCalls\":" << shutdowns << ",\"closeCalls\":" << closes
      << ",\"callbackCalls\":" << callbacks.size()
      << ",\"badFakeCall\":" << (bad_call ? "true" : "false") << ",\"events\":[";
  for (size_t i = 0; i < events.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << std::quoted(events[i]);
  }
  std::cout << "],\"loadedImages\":[";
  for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
    if (i) std::cout << ',';
    std::cout << std::quoted(_dyld_get_image_name(i));
  }
  std::cout << "]}\n";
  return passed ? 0 : 42;
}
