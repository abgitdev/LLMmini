import Foundation
import Darwin

/// The updater's only networking surface. No shared cookies, credentials, cache,
/// authorization, referrer, model information or conversation data enters it.
struct AppUpdateNetwork: Sendable {
    enum Failure: Error, Equatable { case invalidURL, invalidResponse, status(Int), tooLarge, truncated, encodedResponse }
    enum Purpose: Sendable { case latest, asset }
    struct Policy: Sendable {
        let owner: String
        let repository: String
        let build: String
        init(owner: String, repository: String, build: String) throws {
            let allowed = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
            guard [owner, repository].allSatisfy({ !$0.isEmpty && $0.count <= 100 && $0 != "." && $0 != ".."
                && $0.unicodeScalars.allSatisfy(allowed.contains) }),
                  !build.isEmpty, build.count <= 20, build.utf8.allSatisfy({ (48...57).contains($0) }) else { throw Failure.invalidURL }
            self.owner = owner; self.repository = repository; self.build = build
        }
        var latest: URL { URL(string: "https://api.github.com/repos/\(owner)/\(repository)/releases/latest")! }
        func permits(_ url: URL, purpose: Purpose, redirected: Bool = false) -> Bool {
            guard url.absoluteString.utf8.count <= 4_096, url.scheme == "https", url.user == nil, url.password == nil,
                  url.fragment == nil, url.port == nil || url.port == 443 else { return false }
            switch purpose {
            case .latest: return url == latest
            case .asset:
                if redirected && ["release-assets.githubusercontent.com", "objects.githubusercontent.com"].contains(url.host?.lowercased() ?? "") {
                    return !url.path.isEmpty && url.path != "/"
                }
                guard url.host?.lowercased() == "github.com", url.query == nil else { return false }
                let parts = url.path.split(separator: "/", omittingEmptySubsequences: false)
                return parts.count == 7 && parts[0].isEmpty && parts[1] == Substring(owner) && parts[2] == Substring(repository)
                    && parts[3] == "releases" && parts[4] == "download"
                    && parts.suffix(2).allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." && !$0.contains("\\") }
            }
        }
        func request(_ url: URL) -> URLRequest {
            var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalAndRemoteCacheData, timeoutInterval: 180)
            request.httpMethod = "GET"
            request.setValue("LLMmini/\(build)", forHTTPHeaderField: "User-Agent")
            request.setValue("application/json, application/octet-stream", forHTTPHeaderField: "Accept")
            request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
            request.setValue("en", forHTTPHeaderField: "Accept-Language")
            return request
        }
    }
    struct Response: Sendable { let data: Data; let count: Int64 }
    typealias SessionFactory = @Sendable (any URLSessionDelegate) -> URLSession
    private let factory: SessionFactory
    init(factory: @escaping SessionFactory = { Self.ephemeralSession(delegate: $0) }) { self.factory = factory }
    private static func ephemeralSession(delegate: any URLSessionDelegate) -> URLSession {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpCookieStorage = nil; configuration.httpShouldSetCookies = false
        configuration.urlCredentialStorage = nil; configuration.urlCache = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        configuration.timeoutIntervalForRequest = 180; configuration.timeoutIntervalForResource = 300
        let queue = OperationQueue(); queue.maxConcurrentOperationCount = 1; queue.qualityOfService = .utility
        return URLSession(configuration: configuration, delegate: delegate, delegateQueue: queue)
    }
    /// A file sink is an already-created exclusive, no-follow descriptor in the
    /// updater's pinned private stage. ZIP chunks go straight to disk, not RAM.
    func fetch(_ url: URL, policy: Policy, purpose: Purpose, maximum: Int64, fileDescriptor: Int32? = nil) async throws -> Response {
        guard policy.permits(url, purpose: purpose), maximum > 0, maximum <= 256 * 1_024 * 1_024,
              fileDescriptor != nil || maximum <= 512 * 1_024 else { throw Failure.invalidURL }
        let transaction = try Transaction(policy: policy, purpose: purpose, maximum: maximum, fileDescriptor: fileDescriptor)
        return try await withTaskCancellationHandler {
            try Task.checkCancellation()
            let response = try await transaction.run(request: policy.request(url), factory: factory)
            try Task.checkCancellation()
            return response
        } onCancel: { transaction.cancel() }
    }

    private final class Transaction: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        let policy: Policy, purpose: Purpose, maximum: Int64
        private let lock = NSLock()
        private var continuation: CheckedContinuation<Response, Error>?
        private var task: URLSessionDataTask?
        private var session: URLSession?
        private var cancelled = false
        private var failure: Error?
        // Delegate callbacks are serialized on their session's delegate queue.
        private var data = Data(), count: Int64 = 0, expected: Int64 = -1, redirects = 0
        private let output: Int32?
        init(policy: Policy, purpose: Purpose, maximum: Int64, fileDescriptor: Int32?) throws {
            self.policy = policy; self.purpose = purpose; self.maximum = maximum
            if let fileDescriptor {
                let duplicate = fcntl(fileDescriptor, F_DUPFD_CLOEXEC, 0)
                guard duplicate >= 0 else { throw POSIXError(.EBADF) }
                var info = stat()
                guard fstat(duplicate, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size == 0 else {
                    close(duplicate); throw POSIXError(.EINVAL)
                }
                output = duplicate
            } else { output = nil }
            super.init()
        }
        deinit { if let output { close(output) } }
        func run(request: URLRequest, factory: SessionFactory) async throws -> Response {
            try await withCheckedThrowingContinuation { continuation in
                let session = factory(self), task = session.dataTask(with: request)
                let start = lock.withLock { () -> Bool in
                    guard !cancelled else { return false }
                    self.continuation = continuation; self.session = session; self.task = task; return true
                }
                if start { task.resume() }
                else { session.invalidateAndCancel(); continuation.resume(throwing: CancellationError()) }
            }
        }
        func cancel() {
            let task = lock.withLock { cancelled = true; return self.task }
            task?.cancel()
        }
        private func reject(_ error: Error) { if failure == nil { failure = error } }
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
            redirects += 1
            guard redirects <= 5, let url = request.url, policy.permits(url, purpose: purpose, redirected: true) else {
                reject(Failure.invalidURL); completionHandler(nil); task.cancel(); return
            }
            completionHandler(policy.request(url))
        }
        func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
            if challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust {
                completionHandler(.performDefaultHandling, nil)
            } else { completionHandler(.cancelAuthenticationChallenge, nil) }
        }
        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
            guard let response = response as? HTTPURLResponse, let url = response.url,
                  policy.permits(url, purpose: purpose, redirected: redirects > 0) else {
                reject(Failure.invalidResponse); completionHandler(.cancel); return
            }
            guard response.statusCode == 200 else { reject(Failure.status(response.statusCode)); completionHandler(.cancel); return }
            if let encoding = response.value(forHTTPHeaderField: "Content-Encoding"), encoding.lowercased() != "identity" {
                reject(Failure.encodedResponse); completionHandler(.cancel); return
            }
            expected = response.expectedContentLength
            guard expected <= maximum else { reject(Failure.tooLarge); completionHandler(.cancel); return }
            completionHandler(.allow)
        }
        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive chunk: Data) {
            guard failure == nil, Int64(chunk.count) <= maximum - count else {
                reject(Failure.tooLarge); dataTask.cancel(); return
            }
            do {
                if let output {
                    try chunk.withUnsafeBytes { bytes in
                        var written = 0
                        while written < bytes.count {
                            let result = pwrite(output, bytes.baseAddress!.advanced(by: written), bytes.count - written, off_t(count + Int64(written)))
                            if result < 0, errno == EINTR { continue }
                            guard result > 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
                            written += result
                        }
                    }
                } else { data.append(chunk) }
                count += Int64(chunk.count)
            } catch { reject(error); dataTask.cancel() }
        }
        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            if failure == nil, let error { failure = error }
            if failure == nil, expected >= 0, count != expected { failure = Failure.truncated }
            if failure == nil, let output {
                var info = stat()
                if fsync(output) != 0 || fstat(output, &info) != 0 { failure = POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
                else if info.st_size != count { failure = Failure.truncated }
            }
            let saved = lock.withLock { () -> (CheckedContinuation<Response, Error>?, Bool) in
                let result = (continuation, cancelled); continuation = nil; self.task = nil; self.session = nil; return result
            }
            session.finishTasksAndInvalidate()
            if saved.1 { saved.0?.resume(throwing: CancellationError()) }
            else if let failure { saved.0?.resume(throwing: failure) }
            else { saved.0?.resume(returning: .init(data: data, count: count)) }
        }
    }
}
