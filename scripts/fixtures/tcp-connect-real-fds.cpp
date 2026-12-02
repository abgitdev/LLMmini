// Actual utils.cpp owns real kernel sockets; connect is always a local fake.
#include <cerrno>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <mach-o/dyld.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>
#include "mlx/distributed/utils.h"

namespace {
struct Descriptor {
  int fd, generation;
  dev_t device;
  ino_t inode;
  bool failed = false, source_closed = false, verified_closed = false;
  bool fixture_closed = false, open_at_observation = false;
  int kernel_close_result = -2, reported_close_result = -2;
};
std::vector<Descriptor> descriptors;
std::vector<std::string> events;
std::vector<std::pair<int, int>> callbacks;
std::vector<int> callback_errors;
int sockets = 0, connects = 0, closes = 0, shutdowns = 0, backoffs = 0;
int succeeds_on = 0, socket_fails_on = 0, last_connect_error = 0;
bool bad_call = false, cleanup_before_callback = true;
bool cleanup_before_backoff = true, cleanup_before_next_socket = true, throw_callback = false, close_error = false;
mlx::core::distributed::detail::address_t address{};

bool is_open(int fd) { return fcntl(fd, F_GETFD) != -1; }
bool is_closed(int fd) {
  errno = 0;
  return fcntl(fd, F_GETFD) == -1 && errno == EBADF;
}
Descriptor* owned(int fd) {
  for (auto i = descriptors.rbegin(); i != descriptors.rend(); ++i)
    if (i->fd == fd && !i->source_closed && !i->fixture_closed) return &*i;
  return nullptr;
}
bool same_identity(const Descriptor& d) {
  struct stat s{};
  return fstat(d.fd, &s) == 0 && s.st_dev == d.device && s.st_ino == d.inode;
}
bool failed_closed() {
  for (const auto& d : descriptors)
    if (d.failed && !(d.source_closed && d.verified_closed)) return false;
  return true;
}
std::string event(const char* name, int generation) {
  return std::string(name) + ':' + std::to_string(generation);
}
}

extern "C" void qa_tcp_before_sleep(long long milliseconds) {
  ++backoffs;
  cleanup_before_backoff &= failed_closed();
  events.push_back("backoff:" + std::to_string(milliseconds));
}

extern "C" int qa_tcp_socket(int domain, int type, int protocol) {
  ++sockets;
  cleanup_before_next_socket &= failed_closed();
  events.push_back(event("socket", sockets));
  if (domain != AF_INET || type != SOCK_STREAM || protocol != 0) {
    bad_call = true; errno = EINVAL; return -1;
  }
  if (sockets == socket_fails_on) { errno = EACCES; return -1; }
  // No connect, bind, listen, send or network traffic: allocation only.
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) { bad_call = true; return -1; }
  struct stat s{};
  if (fstat(fd, &s) != 0) {
    ::close(fd); bad_call = true; errno = EIO; return -1;
  }
  descriptors.push_back({fd, sockets, s.st_dev, s.st_ino});
  return fd;
}
extern "C" int qa_tcp_connect(int fd, const sockaddr* addr, socklen_t length) {
  ++connects;
  auto* d = owned(fd);
  if (!d || !same_identity(*d) || addr != address.get() || length != address.len) {
    bad_call = true; errno = EBADF; return -1;
  }
  events.push_back(event("connect", d->generation));
  d->failed = connects != succeeds_on;
  last_connect_error = connects == 5 ? ETIMEDOUT : ECONNREFUSED;
  errno = last_connect_error;
  return d->failed ? -1 : 0;
}
extern "C" int qa_tcp_shutdown(int fd, int how) {
  ++shutdowns;
  auto* d = owned(fd);
  if (!d || !same_identity(*d) || how != SHUT_RDWR || d->failed) {
    bad_call = true; errno = EBADF; return -1;
  }
  events.push_back(event("shutdown", d->generation));
  // Forward only our own recorded descriptor. An unconnected socket may fail.
  return ::shutdown(fd, how);
}
extern "C" int qa_tcp_close(int fd) {
  ++closes;
  auto* d = owned(fd);
  if (!d || !same_identity(*d)) { bad_call = true; errno = EBADF; return -1; }
  events.push_back(event("close", d->generation));
  d->kernel_close_result = ::close(fd);
  // Observe EBADF immediately, before another socket can reuse this number.
  d->verified_closed = is_closed(fd);
  d->source_closed = d->kernel_close_result == 0;
  d->reported_close_result = close_error ? -1 : d->kernel_close_result;
  // Inject a released-descriptor close error; never model a retained EINTR fd.
  errno = close_error ? EINTR : EIO;
  return d->reported_close_result;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string scenario = argv[1];
  int retries = 5, wait = 0, expected_attempts = 5, failures = 5;
  bool invalid = false, detached = false, use_callback = true, fd_zero = false;
  std::string expected_exception = "runtime_error", expected_message;
  if (scenario == "invalid-zero" || scenario == "invalid-negative") {
    retries = scenario == "invalid-zero" ? 0 : -1;
    expected_attempts = failures = 0; invalid = true;
    expected_exception = "invalid_argument";
  } else if (scenario == "one-exhausted" || scenario == "fd-zero-failure") {
    retries = expected_attempts = failures = 1;
    fd_zero = scenario == "fd-zero-failure";
  } else if (scenario == "five-exhausted") {
    wait = 1; // Real 1/2/4/8/16 ms backoff, preserving callback arguments.
  } else if (scenario == "one-immediate" || scenario == "five-immediate") {
    retries = scenario == "one-immediate" ? 1 : 5;
    succeeds_on = expected_attempts = 1; failures = 0;
    detached = retries == 1; expected_exception = "none";
  } else if (scenario == "five-final-success" || scenario == "five-final-detach") {
    succeeds_on = 5; failures = 4;
    detached = scenario == "five-final-detach"; expected_exception = "none";
  } else if (scenario == "later-socket-error") {
    socket_fails_on = expected_attempts = 3; failures = 2;
  } else if (scenario == "callback-exception") {
    throw_callback = true; expected_attempts = failures = 1;
    expected_exception = "logic_error"; expected_message = "callback sentinel";
  } else if (scenario == "close-error") {
    close_error = true;
  } else if (scenario == "five-exhausted-no-callback") {
    use_callback = false;
  } else return 2;

  if (fd_zero) {
    // This executable is a dedicated child with DEVNULL stdin. Deliberately
    // replace and own its fd0; parent/controller standard descriptors are intact.
    int private_stdin = ::open("/dev/null", O_RDONLY);
    if (private_stdin < 0 || dup2(private_stdin, STDIN_FILENO) != STDIN_FILENO) return 2;
    if (private_stdin != STDIN_FILENO) ::close(private_stdin);
    if (::close(STDIN_FILENO) != 0) return 2;
  }
  address.len = sizeof(address.addr);
  std::function<void(int, int)> cb;
  if (use_callback) cb = [](int attempt, int delay) {
    int error_at_entry = errno;
    cleanup_before_callback &= failed_closed();
    callbacks.emplace_back(attempt, delay);
    callback_errors.push_back(error_at_entry);
    events.push_back("callback:" + std::to_string(attempt) + ':' + std::to_string(delay));
    errno = EDOM; // Callback must not corrupt the final connection error.
    if (throw_callback) throw std::logic_error("callback sentinel");
  };
  bool returned = false, success_open_before_release = false, detached_open = false;
  int returned_fd = -1;
  std::string exception = "none", message;
  try {
    auto socket = mlx::core::distributed::detail::TCPSocket::connect(
        "[tcp-real-fds]", address, retries, wait, cb);
    returned = true;
    returned_fd = static_cast<int>(socket);
    auto* d = owned(returned_fd);
    success_open_before_release = d && !d->failed && same_identity(*d) && is_open(returned_fd);
    if (detached) {
      returned_fd = socket.detach();
      detached_open = is_open(returned_fd);
    }
  } catch (const std::invalid_argument& e) {
    exception = "invalid_argument"; message = e.what();
  } catch (const std::logic_error& e) {
    exception = "logic_error"; message = e.what();
  } catch (const std::runtime_error& e) {
    exception = "runtime_error"; message = e.what();
  } catch (...) { exception = "unexpected"; }
  if (expected_exception == "runtime_error") {
    int error = socket_fails_on ? EACCES : expected_attempts == 5 ? ETIMEDOUT : ECONNREFUSED;
    expected_message = std::string("[tcp-real-fds] Couldn't ") +
        (socket_fails_on ? "create socket to connect" : "connect") +
        " (error: " + std::to_string(error) + ')';
  }
  int leaked_failed = 0, retained_success = 0;
  for (auto& d : descriptors) {
    // Closed generations use their immediate observation, never final fd-number
    // lookup (later attempts may have reused that number).
    if (!d.source_closed) {
      d.open_at_observation = same_identity(d) && is_open(d.fd);
      if (d.failed && d.open_at_observation) ++leaked_failed;
      if (!d.failed && d.open_at_observation) ++retained_success;
    }
  }
  std::vector<std::string> expected_events;
  int delay = wait;
  for (int i = 0; i < expected_attempts; ++i) {
    expected_events.push_back(event("socket", i + 1));
    if (i + 1 == socket_fails_on) break;
    expected_events.push_back(event("connect", i + 1));
    if (i < failures) {
      expected_events.push_back(event("close", i + 1));
      if (use_callback) expected_events.push_back("callback:" + std::to_string(i) + ':' + std::to_string(delay));
      if (delay > 0) expected_events.push_back("backoff:" + std::to_string(delay));
    }
    delay *= 2;
  }
  int destructor_cleanup = expected_exception == "none" && !detached ? 1 : 0;
  if (destructor_cleanup) {
    expected_events.push_back(event("shutdown", expected_attempts));
    expected_events.push_back(event("close", expected_attempts));
  }
  bool passed = !bad_call && events == expected_events && exception == expected_exception;
  passed &= sockets == expected_attempts && connects == expected_attempts - (socket_fails_on ? 1 : 0);
  passed &= closes == failures + destructor_cleanup && shutdowns == destructor_cleanup;
  passed &= cleanup_before_callback && cleanup_before_backoff && cleanup_before_next_socket && failed_closed() && leaked_failed == 0;
  passed &= backoffs == (wait > 0 ? failures : 0);
  passed &= callbacks.size() == static_cast<size_t>(use_callback ? failures : 0);
  delay = wait;
  for (size_t i = 0; i < callbacks.size(); ++i) {
    passed &= callbacks[i] == std::make_pair(static_cast<int>(i), delay);
    passed &= callback_errors[i] == (i == 4 ? ETIMEDOUT : ECONNREFUSED);
    delay *= 2;
  }
  if (invalid) {
    passed &= !returned && message.find("num_retries") != std::string::npos && message.find("positive") != std::string::npos;
  } else if (expected_exception != "none") {
    passed &= !returned && message == expected_message;
  } else {
    passed &= returned && success_open_before_release;
    passed &= retained_success == (detached ? 1 : 0) && (!detached || detached_open);
  }
  if (fd_zero) passed &= descriptors.size() == 1 && descriptors[0].fd == 0;
  for (const auto& d : descriptors)
    if (d.source_closed) passed &= d.verified_closed && d.kernel_close_result == 0;

  // Only after the red/green observation: release recorded live own leaks or
  // detached successful ownership. No owner descriptor or closed generation.
  int fixture_cleanups = 0;
  for (auto& d : descriptors) if (!d.source_closed && same_identity(d)) {
    d.fixture_closed = ::close(d.fd) == 0 && is_closed(d.fd);
    ++fixture_cleanups;
    passed &= d.fixture_closed;
  }
  std::cout << "{\"scenario\":" << std::quoted(scenario)
      << ",\"passed\":" << (passed ? "true" : "false")
      << ",\"exception\":" << std::quoted(exception) << ",\"message\":" << std::quoted(message)
      << ",\"returned\":" << (returned ? "true" : "false") << ",\"returnedFD\":" << returned_fd
      << ",\"socketCalls\":" << sockets << ",\"connectCalls\":" << connects
      << ",\"closeCalls\":" << closes << ",\"shutdownCalls\":" << shutdowns
      << ",\"leakedFailedBeforeFixtureCleanup\":" << leaked_failed
      << ",\"retainedSuccessBeforeFixtureCleanup\":" << retained_success
      << ",\"fixtureCleanupsAfterObservation\":" << fixture_cleanups
      << ",\"cleanupBeforeCallback\":" << (cleanup_before_callback ? "true" : "false")
      << ",\"backoffCalls\":" << backoffs
      << ",\"cleanupBeforeBackoff\":" << (cleanup_before_backoff ? "true" : "false")
      << ",\"cleanupBeforeNextSocket\":" << (cleanup_before_next_socket ? "true" : "false")
      << ",\"successOpenBeforeRelease\":" << (success_open_before_release ? "true" : "false")
      << ",\"detachedOpen\":" << (detached_open ? "true" : "false")
      << ",\"badCall\":" << (bad_call ? "true" : "false") << ",\"callbackErrnos\":[";
  for (size_t i = 0; i < callback_errors.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << callback_errors[i];
  }
  std::cout << "],\"descriptors\":[";
  for (size_t i = 0; i < descriptors.size(); ++i) {
    if (i) std::cout << ',';
    const auto& d = descriptors[i];
    std::cout << "{\"fd\":" << d.fd << ",\"generation\":" << d.generation
        << ",\"device\":" << d.device << ",\"inode\":" << d.inode
        << ",\"failedConnect\":" << (d.failed ? "true" : "false")
        << ",\"sourceClosed\":" << (d.source_closed ? "true" : "false")
        << ",\"immediateEBADF\":" << (d.verified_closed ? "true" : "false")
        << ",\"kernelCloseResult\":" << d.kernel_close_result
        << ",\"reportedCloseResult\":" << d.reported_close_result
        << ",\"openAtObservation\":" << (d.open_at_observation ? "true" : "false")
        << ",\"fixtureClosed\":" << (d.fixture_closed ? "true" : "false") << '}';
  }
  std::cout << "],\"events\":[";
  for (size_t i = 0; i < events.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << std::quoted(events[i]);
  }
  std::cout << "],\"expectedEvents\":[";
  for (size_t i = 0; i < expected_events.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << std::quoted(expected_events[i]);
  }
  std::cout << "],\"loadedImages\":[";
  for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
    if (i) std::cout << ',';
    std::cout << std::quoted(_dyld_get_image_name(i));
  }
  std::cout << "]}\n";
  return passed ? 0 : 42;
}
