import CommonCrypto
import Darwin
import Foundation

@_silgen_name("sandbox_init")
private func initializeCommandSandbox(_ profile: UnsafePointer<CChar>, _ flags: UInt64,
                                      _ error: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> Int32

private enum HelperFailure: LocalizedError {
    case invalidRequest
    case unsafeWorkspace(String)
    case gitUnavailable
    case commandUnavailable(String)
    case executableHashMismatch

    var errorDescription: String? {
        switch self {
        case .invalidRequest: return "invalid helper request"
        case .unsafeWorkspace(let reason): return reason
        case .gitUnavailable: return "Git is unavailable; install Xcode Command Line Tools"
        case .commandUnavailable(let name): return "Required command is unavailable: \(name)"
        case .executableHashMismatch:
            return "workspace executable hash does not match the approved snapshot"
        }
    }
}

private func validatedRelativeComponents(_ label: String) throws -> [String] {
    guard !label.isEmpty,
          label.utf8.count <= 4_096,
          !label.hasPrefix("/"),
          !label.contains("\0"),
          !label.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F })
    else { throw HelperFailure.invalidRequest }
    let components = label.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
    guard !components.isEmpty,
          components.count <= 128,
          components.allSatisfy({
              !$0.isEmpty && $0 != "." && $0 != ".." && $0.utf8.count <= 255
          })
    else { throw HelperFailure.invalidRequest }
    return components
}

private func openRelative(
    _ label: String,
    rootFD: Int32,
    finalFlags: Int32,
    expectedType: mode_t
) throws -> Int32 {
    let components = try validatedRelativeComponents(label)
    var parentFD = Darwin.dup(rootFD)
    guard parentFD >= 0 else { throw HelperFailure.unsafeWorkspace("workspace descriptor is unavailable") }
    for component in components.dropLast() {
        let childFD = component.withCString {
            Darwin.openat(parentFD, $0, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
        }
        Darwin.close(parentFD)
        guard childFD >= 0 else {
            throw HelperFailure.unsafeWorkspace("unsafe command path: \(label)")
        }
        parentFD = childFD
    }
    defer { Darwin.close(parentFD) }
    let descriptor = components.last!.withCString {
        Darwin.openat(parentFD, $0, finalFlags | O_CLOEXEC | O_NOFOLLOW)
    }
    guard descriptor >= 0 else {
        throw HelperFailure.unsafeWorkspace("command path is unavailable: \(label)")
    }
    var status = stat()
    guard Darwin.fstat(descriptor, &status) == 0,
          (status.st_mode & S_IFMT) == expectedType
    else {
        Darwin.close(descriptor)
        throw HelperFailure.unsafeWorkspace("command path has the wrong file type: \(label)")
    }
    return descriptor
}

private func validateArgument(_ value: String, maximumBytes: Int = 1_024) throws {
    guard value.utf8.count <= maximumBytes,
          !value.contains("\0"),
          !value.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F })
    else { throw HelperFailure.invalidRequest }
}

private func writeAll(_ descriptor: Int32, _ buffer: UnsafeRawBufferPointer) throws {
    var remaining = buffer
    while !remaining.isEmpty {
        let count = Darwin.write(descriptor, remaining.baseAddress, remaining.count)
        if count < 0 {
            if errno == EINTR { continue }
            throw HelperFailure.unsafeWorkspace("could not write executable snapshot")
        }
        remaining = UnsafeRawBufferPointer(rebasing: remaining.dropFirst(count))
    }
}

private enum SnapshotLaunch {
    case binary
    case interpreter(executable: String, prefixArguments: [String])
}

private func snapshotLaunchKind(fileDescriptor: Int32) throws -> SnapshotLaunch {
    guard Darwin.lseek(fileDescriptor, 0, SEEK_SET) == 0 else {
        throw HelperFailure.unsafeWorkspace("could not inspect executable snapshot")
    }
    var bytes = [UInt8](repeating: 0, count: 1_024)
    let count = bytes.withUnsafeMutableBytes { raw in
        Darwin.read(fileDescriptor, raw.baseAddress, raw.count)
    }
    guard count >= 0, Darwin.lseek(fileDescriptor, 0, SEEK_SET) == 0 else {
        throw HelperFailure.unsafeWorkspace("could not inspect executable snapshot")
    }
    guard count >= 2, bytes[0] == 0x23, bytes[1] == 0x21 else {
        return .binary
    }
    let header = Data(bytes.prefix(count))
    guard let text = String(data: header, encoding: .utf8),
          let firstLine = text.split(whereSeparator: { $0.isNewline }).first
    else {
        throw HelperFailure.unsafeWorkspace("workspace executable has an invalid shebang")
    }
    let tokens = firstLine.dropFirst(2).split(whereSeparator: { $0.isWhitespace }).map(String.init)
    guard let interpreter = tokens.first,
          interpreter.hasPrefix("/"),
          interpreter.utf8.count <= 512,
          tokens.count <= 8
    else {
        throw HelperFailure.unsafeWorkspace("workspace executable has an unsafe shebang")
    }
    try tokens.forEach { try validateArgument($0, maximumBytes: 512) }
    var status = stat()
    guard Darwin.lstat(interpreter, &status) == 0,
          (status.st_mode & S_IFMT) == S_IFREG,
          (status.st_mode & (S_IXUSR | S_IXGRP | S_IXOTH)) != 0,
          interpreter.hasPrefix("/bin/") || interpreter.hasPrefix("/usr/bin/")
    else {
        throw HelperFailure.unsafeWorkspace(
            "workspace executable shebang must name an executable in /bin or /usr/bin"
        )
    }
    return .interpreter(
        executable: interpreter,
        prefixArguments: Array(tokens.dropFirst())
    )
}

#if DEBUG
/// Deterministic integration-test seam. It is compiled out of Release and can
/// only pause inside the already selected workspace scratch descriptor.
private func awaitSnapshotReplacementTestHook(
    parentFD: Int32,
    snapshotName: String
) throws {
    guard ProcessInfo.processInfo.environment["LLMINI_TEST_EXEC_SNAPSHOT_PAUSE"] == "1"
    else { return }
    let readyName = ".llmini-test-snapshot-ready"
    let continueName = ".llmini-test-snapshot-continue"
    _ = readyName.withCString { Darwin.unlinkat(parentFD, $0, 0) }
    _ = continueName.withCString { Darwin.unlinkat(parentFD, $0, 0) }
    defer {
        _ = readyName.withCString { Darwin.unlinkat(parentFD, $0, 0) }
        _ = continueName.withCString { Darwin.unlinkat(parentFD, $0, 0) }
    }
    let readyFD = readyName.withCString {
        Darwin.openat(
            parentFD,
            $0,
            O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW,
            mode_t(0o600)
        )
    }
    guard readyFD >= 0 else {
        throw HelperFailure.unsafeWorkspace("could not create snapshot test marker")
    }
    defer { Darwin.close(readyFD) }
    try Data(snapshotName.utf8).withUnsafeBytes { raw in
        try writeAll(readyFD, raw)
    }

    let deadline = Date().addingTimeInterval(10)
    while Date() < deadline {
        let continueFD = continueName.withCString {
            Darwin.openat(parentFD, $0, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
        }
        if continueFD >= 0 {
            Darwin.close(continueFD)
            return
        }
        if errno != ENOENT {
            throw HelperFailure.unsafeWorkspace("snapshot test marker is unsafe")
        }
        Darwin.usleep(1_000)
    }
    throw HelperFailure.unsafeWorkspace("snapshot replacement test timed out")
}
#endif

private func prepareWorkspaceExecutable(
    request: WorkspaceCommandRequest,
    rootFD: Int32
) throws -> PreparedCommand {
    guard let path = request.relativePath,
          let seal = request.executableSeal,
          request.scriptArguments.count <= 32,
          request.toolchainTool == nil,
          request.containerKind == nil,
          request.scheme == nil,
          request.action == nil,
          request.configuration == nil,
          request.destination == nil
    else { throw HelperFailure.invalidRequest }
    try request.scriptArguments.forEach { try validateArgument($0) }

    var originalFD: Int32 = -1
    var supportFD: Int32 = -1
    var snapParentFD: Int32 = -1
    var writeFD: Int32 = -1
    var readFD: Int32 = -1
    var snapName: String?
    var retainSnapshot = false
    defer {
        if originalFD >= 0 { Darwin.close(originalFD) }
        if writeFD >= 0 { Darwin.close(writeFD) }
        if supportFD >= 0 { Darwin.close(supportFD) }
        if !retainSnapshot {
            if snapParentFD >= 0, let snapName {
                _ = snapName.withCString { Darwin.unlinkat(snapParentFD, $0, 0) }
            }
            if snapParentFD >= 0 { Darwin.close(snapParentFD) }
            if readFD >= 0 { Darwin.close(readFD) }
        }
    }

    originalFD = try openRelative(
        path,
        rootFD: rootFD,
        finalFlags: O_RDONLY,
        expectedType: S_IFREG
    )
    var originalStatus = stat()
    guard Darwin.fstat(originalFD, &originalStatus) == 0,
          (originalStatus.st_mode & S_IXUSR) != 0,
          Int64(originalStatus.st_dev) == seal.device,
          UInt64(originalStatus.st_ino) == seal.inode,
          Int64(originalStatus.st_size) == seal.size,
          Int64(originalStatus.st_mtimespec.tv_sec) == seal.modificationSeconds,
          Int64(originalStatus.st_mtimespec.tv_nsec) == seal.modificationNanoseconds,
          // Executable seals keep ctime. A swapped helper must fail closed
          // even if size and mtime were forged.
          Int64(originalStatus.st_ctimespec.tv_sec) == seal.changeSeconds,
          Int64(originalStatus.st_ctimespec.tv_nsec) == seal.changeNanoseconds,
          seal.size <= WorkspaceExecutableHashing.maximumBytes
    else {
        throw HelperFailure.unsafeWorkspace("workspace executable identity does not match the approved file")
    }

    supportFD = try ensureDirectory(".llmini-build", in: rootFD)
    snapParentFD = try ensureDirectory("exec-snap", in: supportFD)
    snapName = UUID().uuidString
    writeFD = snapName!.withCString {
        Darwin.openat(
            snapParentFD,
            $0,
            O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW,
            mode_t(0o600)
        )
    }
    guard writeFD >= 0 else {
        throw HelperFailure.unsafeWorkspace("could not create executable snapshot")
    }

    var context = CC_SHA256_CTX()
    CC_SHA256_Init(&context)
    var copied: Int64 = 0
    var buffer = [UInt8](repeating: 0, count: 64 * 1_024)
    while true {
        let count = buffer.withUnsafeMutableBytes { raw in
            Darwin.read(originalFD, raw.baseAddress, raw.count)
        }
        if count < 0 {
            if errno == EINTR { continue }
            throw HelperFailure.unsafeWorkspace("could not read workspace executable")
        }
        if count == 0 { break }
        copied += Int64(count)
        if copied > seal.size {
            throw HelperFailure.executableHashMismatch
        }
        try buffer.withUnsafeBytes { raw in
            try writeAll(writeFD, UnsafeRawBufferPointer(start: raw.baseAddress, count: count))
        }
        _ = CC_SHA256_Update(&context, buffer, CC_LONG(count))
    }
    var digest = [UInt8](repeating: 0, count: Int(CC_SHA256_DIGEST_LENGTH))
    CC_SHA256_Final(&digest, &context)
    let hex = digest.map { String(format: "%02x", $0) }.joined()
    guard copied == seal.size, hex == seal.sha256 else {
        throw HelperFailure.executableHashMismatch
    }
    guard Darwin.fchmod(writeFD, 0o500) == 0,
          Darwin.fsync(writeFD) == 0
    else {
        throw HelperFailure.unsafeWorkspace("could not seal executable snapshot")
    }
    Darwin.close(writeFD)
    writeFD = -1

    readFD = snapName!.withCString {
        Darwin.openat(snapParentFD, $0, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
    }
    guard readFD >= 0 else {
        throw HelperFailure.unsafeWorkspace("could not reopen executable snapshot")
    }
    var snapStatus = stat()
    guard Darwin.fstat(readFD, &snapStatus) == 0,
          (snapStatus.st_mode & S_IFMT) == S_IFREG,
          Int64(snapStatus.st_size) == seal.size
    else {
        throw HelperFailure.unsafeWorkspace("executable snapshot identity is unsafe")
    }
    let verified = try WorkspaceExecutableHashing.sha256Hex(fileDescriptor: readFD)
    guard verified.hex == seal.sha256, verified.byteCount == seal.size else {
        throw HelperFailure.executableHashMismatch
    }
    let launch = try snapshotLaunchKind(fileDescriptor: readFD)
#if DEBUG
    try awaitSnapshotReplacementTestHook(
        parentFD: snapParentFD,
        snapshotName: snapName!
    )
#endif
    retainSnapshot = true
    let relativeSnapshot = ".llmini-build/exec-snap/\(snapName!)"
    return PreparedCommand(
        executable: relativeSnapshot,
        arguments: [relativeSnapshot] + request.scriptArguments,
        retainedFD: readFD,
        snapshotParentFD: snapParentFD,
        snapshotName: snapName,
        snapshotLaunch: launch,
        executableSeal: seal
    )
}

private struct PreparedCommand {
    let executable: String
    let arguments: [String]
    let retainedFD: Int32?
    let snapshotParentFD: Int32?
    let snapshotName: String?
    let snapshotLaunch: SnapshotLaunch?
    let executableSeal: WorkspaceExecutableSeal?
}

private func commandArguments(
    for request: WorkspaceCommandRequest,
    rootFD: Int32
) throws -> PreparedCommand {
    try SwiftPackageCommandPolicy.validate(
        kind: request.kind,
        action: request.action,
        testFilter: request.testFilter
    )
    try SwiftPackageTestResultPolicy.validate(
        kind: request.kind,
        action: request.action,
        token: request.testResultToken
    )
    switch request.kind {
    case .script:
        guard let path = request.relativePath,
              path.hasSuffix(".sh") || path.hasSuffix(".command"),
              request.scriptArguments.count <= 32,
              request.toolchainTool == nil,
              request.executableSeal == nil,
              request.containerKind == nil,
              request.scheme == nil,
              request.action == nil,
              request.configuration == nil,
              request.destination == nil
        else { throw HelperFailure.invalidRequest }
        try request.scriptArguments.forEach { try validateArgument($0) }
        let scriptFD = try openRelative(
            path,
            rootFD: rootFD,
            finalFlags: O_RDONLY,
            expectedType: S_IFREG
        )
        guard Darwin.fcntl(scriptFD, F_SETFD, 0) == 0 else {
            Darwin.close(scriptFD)
            throw HelperFailure.unsafeWorkspace("could not retain the verified script descriptor")
        }
        return PreparedCommand(
            executable: "/bin/sh",
            arguments: ["sh", "/dev/fd/\(scriptFD)"] + request.scriptArguments,
            retainedFD: scriptFD,
            snapshotParentFD: nil,
            snapshotName: nil,
            snapshotLaunch: nil,
            executableSeal: nil
        )

    case .workspaceExecutable:
        return try prepareWorkspaceExecutable(request: request, rootFD: rootFD)

    case .toolchain:
        guard request.relativePath == nil,
              let tool = request.toolchainTool,
              request.executableSeal == nil,
              request.containerKind == nil,
              request.scheme == nil,
              request.action == nil,
              request.configuration == nil,
              request.destination == nil
        else { throw HelperFailure.invalidRequest }
        try ToolchainCommandPolicy.validate(
            tool: tool,
            arguments: request.scriptArguments
        )
        guard let executable = tool.trustedDeveloperTool.resolve() else {
            throw HelperFailure.commandUnavailable(tool.rawValue)
        }
        return PreparedCommand(
            executable: executable,
            arguments: [executable] + request.scriptArguments,
            retainedFD: nil,
            snapshotParentFD: nil,
            snapshotName: nil,
            snapshotLaunch: nil,
            executableSeal: nil
        )

    case .xcodebuild:
        guard let path = request.relativePath,
              let containerKind = request.containerKind,
              let scheme = request.scheme,
              let action = request.action,
              request.scriptArguments.isEmpty,
              request.toolchainTool == nil,
              request.executableSeal == nil
        else { throw HelperFailure.invalidRequest }
        let expectedSuffix = containerKind == .project ? ".xcodeproj" : ".xcworkspace"
        guard path.hasSuffix(expectedSuffix) else { throw HelperFailure.invalidRequest }
        let containerFD = try openRelative(
            path,
            rootFD: rootFD,
            finalFlags: O_RDONLY | O_DIRECTORY,
            expectedType: S_IFDIR
        )
        Darwin.close(containerFD)
        try validateArgument(scheme, maximumBytes: 255)
        guard !scheme.isEmpty else { throw HelperFailure.invalidRequest }
        let configuration = request.configuration ?? "Debug"
        guard configuration == "Debug" || configuration == "Release" else {
            throw HelperFailure.invalidRequest
        }
        let destination = request.destination ?? "platform=macOS,arch=arm64"
        try validateArgument(destination, maximumBytes: 512)
        guard destination.hasPrefix("platform=macOS") else {
            throw HelperFailure.invalidRequest
        }
        guard let executable = TrustedDeveloperTool.xcodebuild.resolve() else {
            throw HelperFailure.commandUnavailable("xcodebuild")
        }
        var arguments = [
            executable,
            containerKind == .project ? "-project" : "-workspace", path,
            "-scheme", scheme,
            "-configuration", configuration,
            "-destination", destination,
            "-derivedDataPath", ".llmini-build/DerivedData",
            "-clonedSourcePackagesDirPath", ".llmini-build/SourcePackages",
            "-skipPackagePluginValidation",
            "-skipMacroValidation",
        ]
        if action == .archive {
            arguments += ["-archivePath", ".llmini-build/Archives/\(scheme).xcarchive"]
        }
        arguments.append(action.rawValue)
        return PreparedCommand(
            executable: executable,
            arguments: arguments,
            retainedFD: nil,
            snapshotParentFD: nil,
            snapshotName: nil,
            snapshotLaunch: nil,
            executableSeal: nil
        )

    case .swift:
        guard let manifestPath = request.relativePath,
              manifestPath.split(separator: "/").last == "Package.swift",
              let action = request.action,
              action == .build || action == .test,
              request.scriptArguments.isEmpty,
              request.toolchainTool == nil,
              request.executableSeal == nil,
              request.containerKind == nil,
              request.scheme == nil,
              request.destination == nil
        else { throw HelperFailure.invalidRequest }
        let manifestComponents = try validatedRelativeComponents(manifestPath)
        let packageFD: Int32
        if manifestComponents.count == 1 {
            packageFD = Darwin.dup(rootFD)
            guard packageFD >= 0 else {
                throw HelperFailure.unsafeWorkspace("package directory descriptor is unavailable")
            }
        } else {
            packageFD = try openRelative(
                manifestComponents.dropLast().joined(separator: "/"),
                rootFD: rootFD,
                finalFlags: O_RDONLY | O_DIRECTORY,
                expectedType: S_IFDIR
            )
        }
        let manifestFD = "Package.swift".withCString {
            Darwin.openat(packageFD, $0, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
        }
        guard manifestFD >= 0 else {
            Darwin.close(packageFD)
            throw HelperFailure.unsafeWorkspace(
                "Package.swift is unavailable or unsafe in the verified package directory"
            )
        }
        var manifestStatus = stat()
        guard Darwin.fstat(manifestFD, &manifestStatus) == 0,
              (manifestStatus.st_mode & S_IFMT) == S_IFREG
        else {
            Darwin.close(manifestFD)
            Darwin.close(packageFD)
            throw HelperFailure.unsafeWorkspace("Package.swift is not a regular file")
        }
        Darwin.close(manifestFD)
        var packageStatus = stat()
        guard Darwin.fstat(packageFD, &packageStatus) == 0,
              (packageStatus.st_mode & S_IFMT) == S_IFDIR
        else {
            Darwin.close(packageFD)
            throw HelperFailure.unsafeWorkspace(
                "package directory identity is unavailable"
            )
        }
        let packageIdentity = GitDirectoryIdentity(
            device: Int64(packageStatus.st_dev),
            inode: UInt64(packageStatus.st_ino),
            birthSeconds: Int64(packageStatus.st_birthtimespec.tv_sec),
            birthNanoseconds: Int64(packageStatus.st_birthtimespec.tv_nsec)
        )
        let packageParent = manifestComponents.dropLast().joined(separator: "/")
        let packageLocation = packageParent.isEmpty
            ? URL(fileURLWithPath: request.workspacePath, isDirectory: true)
                .standardizedFileURL.path
            : URL(fileURLWithPath: request.workspacePath, isDirectory: true)
                .appendingPathComponent(packageParent, isDirectory: true)
                .standardizedFileURL.path
        let scratchPath = SwiftPackageScratchPolicy.relativePath(
            packageIdentity: packageIdentity,
            packageLocation: packageLocation
        )
        guard Darwin.fcntl(packageFD, F_SETFD, 0) == 0 else {
            Darwin.close(packageFD)
            throw HelperFailure.unsafeWorkspace(
                "could not retain the verified package directory descriptor"
            )
        }
        let configuration = request.configuration ?? "debug"
        guard configuration == "debug" || configuration == "release" else {
            Darwin.close(packageFD)
            throw HelperFailure.invalidRequest
        }
        guard let executable = TrustedDeveloperTool.swift.resolve() else {
            Darwin.close(packageFD)
            throw HelperFailure.commandUnavailable("swift")
        }
        // SwiftPM receives no arbitrary model-controlled argv. The one optional
        // test filter was validated above and remains one literal argv value.
        // Automatic dependency resolution is disabled so an unavailable remote
        // dependency fails closed. The helper is not App Sandbox confined; this
        // is argv policy, not a network jail. Its package root is the retained
        // directory descriptor, not a path that can be redirected while
        // approval or helper launch is in flight.
        var arguments = [
            executable,
            action.rawValue,
            "--package-path", ".",
            "--configuration", configuration,
            "--scratch-path", scratchPath,
            "--disable-automatic-resolution",
        ]
        if let testFilter = request.testFilter {
            arguments += ["--filter", testFilter]
        }
        if let resultToken = request.testResultToken {
            arguments += [
                // SwiftPM emits the requested xUnit path only for XCTest's
                // parallel runner. One worker bounds that runner to one test at
                // a time while still producing app-owned XCTest XML.
                "--parallel", "--num-workers", "1",
                "--event-stream-output-path",
                SwiftPackageTestResultPolicy.eventStreamPath(token: resultToken),
                "--event-stream-version", "0",
                "--xunit-output",
                SwiftPackageTestResultPolicy.xUnitPath(token: resultToken),
            ]
        }
        return PreparedCommand(
            executable: executable,
            arguments: arguments,
            retainedFD: packageFD,
            snapshotParentFD: nil,
            snapshotName: nil,
            snapshotLaunch: nil,
            executableSeal: nil
        )
    }
}

private func openSafeShellOperand(_ label: String, directoryFD: Int32) throws -> (Int32, Bool) {
    let components = try validatedRelativeComponents(label)
    var parentFD = Darwin.dup(directoryFD)
    guard parentFD >= 0 else {
        throw HelperFailure.unsafeWorkspace("command directory descriptor is unavailable")
    }
    for component in components.dropLast() {
        let childFD = component.withCString {
            Darwin.openat(parentFD, $0, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
        }
        Darwin.close(parentFD)
        guard childFD >= 0 else {
            throw HelperFailure.unsafeWorkspace("unsafe command path: \(label)")
        }
        parentFD = childFD
    }
    defer { Darwin.close(parentFD) }
    let descriptor = components.last!.withCString {
        Darwin.openat(parentFD, $0, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
    }
    guard descriptor >= 0 else {
        throw HelperFailure.unsafeWorkspace("command path is unavailable or unsafe: \(label)")
    }
    var status = stat()
    guard Darwin.fstat(descriptor, &status) == 0 else {
        Darwin.close(descriptor)
        throw HelperFailure.unsafeWorkspace("command path identity is unavailable: \(label)")
    }
    let kind = status.st_mode & S_IFMT
    guard kind == S_IFREG || kind == S_IFDIR else {
        Darwin.close(descriptor)
        throw HelperFailure.unsafeWorkspace("command path is not a regular file or directory: \(label)")
    }
    guard Darwin.fcntl(descriptor, F_SETFD, 0) == 0 else {
        Darwin.close(descriptor)
        throw HelperFailure.unsafeWorkspace("could not retain verified command path: \(label)")
    }
    return (descriptor, kind == S_IFDIR)
}

private func fail(_ error: Error, status: Int32 = 70) -> Never {
    FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
    Darwin.exit(status)
}

private func exists(_ name: String, in directoryFD: Int32) -> Bool {
    var status = stat()
    let result = name.withCString { pointer in
        Darwin.fstatat(directoryFD, pointer, &status, AT_SYMLINK_NOFOLLOW)
    }
    return result == 0 || errno != ENOENT
}

private func validateIdentity(
    descriptor: Int32,
    expected: GitDirectoryIdentity,
    label: String
) throws {
    var status = stat()
    guard Darwin.fstat(descriptor, &status) == 0, (status.st_mode & S_IFMT) == S_IFDIR else {
        throw HelperFailure.unsafeWorkspace("\(label) descriptor is unavailable")
    }
    let actual = GitDirectoryIdentity(
        device: Int64(status.st_dev),
        inode: UInt64(status.st_ino),
        birthSeconds: Int64(status.st_birthtimespec.tv_sec),
        birthNanoseconds: Int64(status.st_birthtimespec.tv_nsec)
    )
    guard actual == expected else {
        throw HelperFailure.unsafeWorkspace(
            "\(label) identity changed before Git launch (expected \(expected.device):\(expected.inode), got \(actual.device):\(actual.inode))"
        )
    }
}

private func validateWorktreeAttributeFiles(
    directoryFD: Int32,
    depth: Int,
    excludedRootDirectories: Set<String>,
    scannedEntries: inout Int,
    attributeBytes: inout Int
) throws {
    guard depth <= 128 else {
        throw HelperFailure.unsafeWorkspace("workspace directory depth exceeds the safety limit")
    }
    let duplicated = Darwin.dup(directoryFD)
    guard duplicated >= 0, let directory = Darwin.fdopendir(duplicated) else {
        if duplicated >= 0 { Darwin.close(duplicated) }
        throw HelperFailure.unsafeWorkspace("workspace could not be scanned safely")
    }
    defer { Darwin.closedir(directory) }

    while let entry = Darwin.readdir(directory) {
        guard let name = DarwinDirectoryEntry.name(entry) else {
            throw HelperFailure.unsafeWorkspace("workspace could not be scanned safely")
        }
        guard name != ".", name != ".." else { continue }
        scannedEntries += 1
        guard scannedEntries <= 100_000 else {
            throw HelperFailure.unsafeWorkspace("workspace scan exceeds the safety limit")
        }
        if name == ".gitattributes" {
            attributeBytes += try GitAttributePolicy.validateFile(
                name: name, directoryFD: directoryFD, label: ".gitattributes"
            )
            guard attributeBytes <= GitAttributePolicy.maximumTotalBytes else {
                throw HelperFailure.unsafeWorkspace("Git attributes exceed the total size limit")
            }
            continue
        }
        if depth == 0, name == ".git" { continue }

        var status = stat()
        let statResult = name.withCString { pointer in
            Darwin.fstatat(directoryFD, pointer, &status, AT_SYMLINK_NOFOLLOW)
        }
        guard statResult == 0 else {
            throw HelperFailure.unsafeWorkspace("workspace changed during the safety scan")
        }
        guard (status.st_mode & S_IFMT) == S_IFDIR else { continue }
        if depth == 0, excludedRootDirectories.contains(name) { continue }
        let childFD = name.withCString { pointer in
            Darwin.openat(
                directoryFD,
                pointer,
                O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW
            )
        }
        guard childFD >= 0 else {
            throw HelperFailure.unsafeWorkspace("workspace changed during the safety scan")
        }
        do {
            defer { Darwin.close(childFD) }
            try validateWorktreeAttributeFiles(
                directoryFD: childFD,
                depth: depth + 1,
                excludedRootDirectories: excludedRootDirectories,
                scannedEntries: &scannedEntries,
                attributeBytes: &attributeBytes
            )
        }
    }
}

private func gitArguments(for operation: GitReadOperation) -> [String] {
    var arguments = [
        "git",
        "--no-pager",
        "--no-optional-locks",
        "--literal-pathspecs",
        "--no-replace-objects",
        "-c", "core.hooksPath=/dev/null",
        "-c", "core.fsmonitor=false",
        "-c", "core.excludesFile=/dev/null",
        "-c", "core.attributesFile=/dev/null",
    ]
    switch operation {
    case .repositoryInfo:
        arguments += [
            "status", "--porcelain=v2", "--branch", "-z",
            "--untracked-files=no", "--ignore-submodules=all",
        ]
    case .status:
        arguments += [
            "status", "--porcelain=v2", "--branch", "-z",
            "--untracked-files=normal", "--ignore-submodules=all",
        ]
    case .diffWorking:
        arguments += [
            "diff", "--no-ext-diff", "--no-textconv", "--no-color",
            "--ignore-submodules=all", "--src-prefix=a/", "--dst-prefix=b/", "--",
        ]
    case .diffStaged:
        arguments += [
            "diff", "--cached", "--no-ext-diff", "--no-textconv", "--no-color",
            "--ignore-submodules=all", "--src-prefix=a/", "--dst-prefix=b/", "--",
        ]
    }
    return arguments
}

private func gitArguments(for request: GitMutationRequest) throws -> [String] {
    try GitMutationPolicy.validate(
        kind: request.kind,
        paths: request.paths,
        message: request.message
    )
    var arguments = [
        "git",
        "--no-pager",
        "--literal-pathspecs",
        "--no-replace-objects",
        "-c", "core.hooksPath=/dev/null",
        "-c", "core.fsmonitor=false",
        "-c", "core.excludesFile=/dev/null",
        "-c", "core.attributesFile=/dev/null",
        "-c", "commit.gpgSign=false",
    ]
    switch request.kind {
    case .add:
        arguments += ["add", "--"] + request.paths
    case .commit:
        guard let message = request.message else { throw HelperFailure.invalidRequest }
        arguments += ["commit", "--no-verify", "--no-gpg-sign", "-m", message]
    case .restore:
        arguments += ["restore", "--source=HEAD", "--worktree", "--"] + request.paths
    }
    return arguments
}

/// Read-only plumbing never applies attributes. Inspect the index as well as
/// worktree files: Git can use staged attributes when their worktree copy is
/// absent, and restore can use attributes from its source tree.
private func validateStoredGitAttributes(
    executable: String,
    environment: [String: String],
    includeRestoreSource: Bool,
    attributeBytes: inout Int
) throws {
    func read(_ arguments: [String], limit: Int, allowedStatuses: Set<Int32> = [0]) throws -> Data {
        let process = Process()
        let output = Pipe()
        defer {
            try? output.fileHandleForReading.close()
            try? output.fileHandleForWriting.close()
        }
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = [
            "--no-pager", "--no-optional-locks", "--no-replace-objects",
            "--no-lazy-fetch",
            "-c", "core.fsmonitor=false",
            "-c", "core.hooksPath=/dev/null",
        ] + arguments
        process.environment = environment
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = output
        process.standardError = FileHandle.standardError
        try process.run()
        try output.fileHandleForWriting.close()
        var data = Data()
        while true {
            let chunk = output.fileHandleForReading.readData(ofLength: 4096)
            if chunk.isEmpty { break }
            guard data.count + chunk.count <= limit else {
                // The parent owns the helper's process group and timeout. This
                // direct child is a fixed Git plumbing command with no filters.
                Darwin.kill(process.processIdentifier, SIGKILL)
                process.waitUntilExit()
                throw HelperFailure.unsafeWorkspace("stored Git attributes exceed the safety limit")
            }
            data.append(chunk)
        }
        process.waitUntilExit()
        guard allowedStatuses.contains(process.terminationStatus) else {
            throw HelperFailure.unsafeWorkspace("stored Git attributes could not be checked")
        }
        return data
    }

    // attr.tree overrides the usual worktree/index sources. Do not silently
    // discard that repository setting and present a status with different
    // normalization semantics; an unvalidated alternate source is unavailable.
    let attributeTree = try read(
        ["config", "--null", "--get-all", "attr.tree"],
        limit: GitAttributePolicy.maximumFileBytes,
        allowedStatuses: [0, 1]
    )
    guard attributeTree.isEmpty else {
        throw HelperFailure.unsafeWorkspace("Git attr.tree attribute sources are not supported")
    }
    let index = try read([
        "ls-files", "--stage", "-z", "--",
        ".gitattributes", ":(glob)**/.gitattributes",
    ], limit: GitAttributePolicy.maximumTotalBytes)
    var sources = [index]
    if includeRestoreSource {
        sources.append(try read(["ls-tree", "-r", "-z", "HEAD"], limit: 8 * 1024 * 1024))
    }
    var inspectedObjects = Set<String>()
    for source in sources {
        for record in source.split(separator: 0) {
            guard let separator = record.firstIndex(of: 9) else {
                throw HelperFailure.unsafeWorkspace("invalid stored Git attribute record")
            }
            let pathBytes = record[record.index(after: separator)...]
            guard pathBytes.elementsEqual(".gitattributes".utf8)
                    || pathBytes.suffix(15).elementsEqual("/.gitattributes".utf8) else { continue }
            guard let path = String(bytes: pathBytes, encoding: .utf8),
                  let header = String(bytes: record[..<separator], encoding: .utf8)
            else { throw HelperFailure.unsafeWorkspace("invalid stored Git attribute path") }
            let fields = header.split(separator: " ")
            guard fields.count == 3,
                  fields[0] == "100644" || fields[0] == "100755"
            else { throw HelperFailure.unsafeWorkspace("\(path) must be a regular attribute file") }
            let object = String(fields[1] == "blob" ? fields[2] : fields[1])
            guard [40, 64].contains(object.utf8.count),
                  object.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) })
            else { throw HelperFailure.unsafeWorkspace("invalid stored Git attribute object") }
            guard inspectedObjects.insert(object).inserted else { continue }
            guard inspectedObjects.count <= 256 else {
                throw HelperFailure.unsafeWorkspace("too many stored Git attribute files")
            }
            let data = try read(["cat-file", "blob", object], limit: GitAttributePolicy.maximumFileBytes)
            attributeBytes += data.count
            guard attributeBytes <= GitAttributePolicy.maximumTotalBytes else {
                throw HelperFailure.unsafeWorkspace("Git attributes exceed the total size limit")
            }
            try GitAttributePolicy.validate(data, label: "stored \(path)")
        }
    }
}

private func ensureDirectory(_ name: String, in parentFD: Int32) throws -> Int32 {
    let result = name.withCString { Darwin.mkdirat(parentFD, $0, 0o700) }
    if result != 0 && errno != EEXIST {
        throw HelperFailure.unsafeWorkspace("could not prepare command support directory: \(String(cString: strerror(errno)))")
    }
    let descriptor = name.withCString {
        Darwin.openat(parentFD, $0, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
    }
    guard descriptor >= 0 else {
        throw HelperFailure.unsafeWorkspace("command support directory is unsafe: \(String(cString: strerror(errno)))")
    }
    return descriptor
}

private func descriptorsReferenceSameFile(_ lhs: Int32, _ rhs: Int32) -> Bool {
    var lhsStatus = stat()
    var rhsStatus = stat()
    return Darwin.fstat(lhs, &lhsStatus) == 0
        && Darwin.fstat(rhs, &rhsStatus) == 0
        && (lhsStatus.st_mode & S_IFMT) == S_IFREG
        && (rhsStatus.st_mode & S_IFMT) == S_IFREG
        && lhsStatus.st_dev == rhsStatus.st_dev
        && lhsStatus.st_ino == rhsStatus.st_ino
}

private func snapshotNameReferencesDescriptor(
    _ name: String,
    parentFD: Int32,
    descriptor: Int32
) -> Bool {
    let namedFD = name.withCString {
        Darwin.openat(parentFD, $0, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
    }
    guard namedFD >= 0 else { return false }
    defer { Darwin.close(namedFD) }
    return descriptorsReferenceSameFile(namedFD, descriptor)
}

private func unlinkVerifiedSnapshot(
    name: String,
    parentFD: Int32,
    descriptor: Int32
) throws {
    guard snapshotNameReferencesDescriptor(
        name,
        parentFD: parentFD,
        descriptor: descriptor
    ) else {
        throw HelperFailure.unsafeWorkspace(
            "executable snapshot path changed before launch"
        )
    }
    let result = name.withCString { Darwin.unlinkat(parentFD, $0, 0) }
    guard result == 0 else {
        throw HelperFailure.unsafeWorkspace("could not remove executable snapshot path")
    }
}

private func waitForChild(_ pid: pid_t) -> Int32 {
    var status: Int32 = 0
    while Darwin.waitpid(pid, &status, 0) < 0 {
        if errno == EINTR { continue }
        return 70 << 8
    }
    return status
}

private func terminateSuspendedChild(_ pid: pid_t) {
    _ = Darwin.kill(pid, SIGKILL)
    _ = waitForChild(pid)
}

private func exitWithChildStatus(_ status: Int32) -> Never {
    let terminatingSignal = status & 0x7f
    if terminatingSignal == 0 {
        Darwin._exit((status >> 8) & 0xff)
    }
    Darwin._exit(128 + terminatingSignal)
}

private func launchSnapshot(_ command: PreparedCommand) throws -> Never {
    guard let launch = command.snapshotLaunch,
          let snapshotParentFD = command.snapshotParentFD,
          let snapshotName = command.snapshotName,
          let retainedFD = command.retainedFD,
          let seal = command.executableSeal
    else { throw HelperFailure.invalidRequest }

    switch launch {
    case .interpreter(let executable, let prefixArguments):
        try unlinkVerifiedSnapshot(
            name: snapshotName,
            parentFD: snapshotParentFD,
            descriptor: retainedFD
        )
        Darwin.close(snapshotParentFD)
        guard Darwin.fcntl(retainedFD, F_SETFD, 0) == 0 else {
            Darwin.close(retainedFD)
            throw HelperFailure.unsafeWorkspace(
                "could not retain the verified script snapshot descriptor"
            )
        }
        let argv = [URL(fileURLWithPath: executable).lastPathComponent]
            + prefixArguments
            + ["/dev/fd/\(retainedFD)"]
            + Array(command.arguments.dropFirst())
        var cArguments = argv.map { strdup($0) }
        cArguments.append(nil)
        _ = executable.withCString { Darwin.execv($0, &cArguments) }
        throw HelperFailure.commandUnavailable(executable)

    case .binary:
        var attributes: posix_spawnattr_t?
        guard posix_spawnattr_init(&attributes) == 0 else {
            throw HelperFailure.unsafeWorkspace("could not prepare suspended executable launch")
        }
        defer { posix_spawnattr_destroy(&attributes) }
        guard posix_spawnattr_setflags(
            &attributes,
            Int16(POSIX_SPAWN_START_SUSPENDED)
        ) == 0 else {
            throw HelperFailure.unsafeWorkspace("could not suspend executable before verification")
        }
        var childPID: pid_t = 0
        var cArguments = command.arguments.map { strdup($0) }
        cArguments.append(nil)
        defer { cArguments.dropLast().forEach { free($0) } }
        let spawnResult = command.executable.withCString { executable in
            posix_spawn(
                &childPID,
                executable,
                nil,
                &attributes,
                &cArguments,
                environ
            )
        }
        guard spawnResult == 0 else {
            throw HelperFailure.commandUnavailable(command.executable)
        }

        do {
            var childPathBuffer = [CChar](repeating: 0, count: 4_096)
            let childPathLength = proc_pidpath(
                childPID,
                &childPathBuffer,
                UInt32(childPathBuffer.count)
            )
            guard childPathLength > 0 else {
                throw HelperFailure.unsafeWorkspace(
                    "could not verify the suspended executable image"
                )
            }
            let childPath = String(cString: childPathBuffer)
            let childImageFD = childPath.withCString {
                Darwin.open($0, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
            }
            guard childImageFD >= 0 else {
                throw HelperFailure.unsafeWorkspace(
                    "suspended executable image path is unavailable"
                )
            }
            defer { Darwin.close(childImageFD) }
            guard descriptorsReferenceSameFile(childImageFD, retainedFD) else {
                throw HelperFailure.unsafeWorkspace(
                    "executable snapshot changed before the suspended image was created"
                )
            }
            let finalDigest = try WorkspaceExecutableHashing.sha256Hex(
                fileDescriptor: retainedFD
            )
            guard finalDigest.hex == seal.sha256,
                  finalDigest.byteCount == seal.size
            else { throw HelperFailure.executableHashMismatch }
            guard Darwin.kill(childPID, SIGCONT) == 0 else {
                throw HelperFailure.unsafeWorkspace("could not resume verified executable")
            }
        } catch {
            terminateSuspendedChild(childPID)
            throw error
        }
        // Darwin kills a signed Mach-O with SIGKILL if its final link is
        // removed while a POSIX_SPAWN_START_SUSPENDED image has not resumed.
        // The suspended process is already bound to the vnode verified above,
        // so pathname replacement cannot change its main executable image.
        // Keep the 0500 name only for that image's lifetime, then remove the
        // descriptor-verified entry before returning its status.
        let childStatus = waitForChild(childPID)
        try unlinkVerifiedSnapshot(
            name: snapshotName,
            parentFD: snapshotParentFD,
            descriptor: retainedFD
        )
        Darwin.close(snapshotParentFD)
        Darwin.close(retainedFD)
        exitWithChildStatus(childStatus)
    }
}

private func executeWorkspaceCommand(_ request: WorkspaceCommandRequest) -> Never {
    do {
        let rootFD = request.workspacePath.withCString {
            Darwin.open($0, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
        }
        guard rootFD >= 0 else {
            throw HelperFailure.unsafeWorkspace("workspace root is unavailable or unsafe: " + String(cString: strerror(errno)))
        }
        defer { Darwin.close(rootFD) }
        try validateIdentity(
            descriptor: rootFD,
            expected: request.workspaceIdentity,
            label: "workspace"
        )

        let command = try commandArguments(for: request, rootFD: rootFD)
        let commandDirectoryFD: Int32
        if request.kind == .swift, let packageFD = command.retainedFD {
            commandDirectoryFD = packageFD
        } else {
            commandDirectoryFD = rootFD
        }
        let supportFD = try ensureDirectory(".llmini-build", in: commandDirectoryFD)
        defer { Darwin.close(supportFD) }
        for name in ["Home", "Tmp", "DerivedData", "SourcePackages", "Archives"] {
            let descriptor = try ensureDirectory(name, in: supportFD)
            Darwin.close(descriptor)
        }
        if let resultToken = request.testResultToken {
            let resultsFD = try ensureDirectory("TestResults", in: supportFD)
            defer { Darwin.close(resultsFD) }
            for name in ["\(resultToken).jsonl", "\(resultToken).xml"] {
                guard !exists(name, in: resultsFD) else {
                    throw HelperFailure.unsafeWorkspace(
                        "structured test result already exists before launch"
                    )
                }
            }
        }
        guard Darwin.fchdir(commandDirectoryFD) == 0 else {
            throw HelperFailure.unsafeWorkspace("could not bind command to the workspace descriptor: \(String(cString: strerror(errno)))")
        }
        let commandDirectoryPath = FileManager.default.currentDirectoryPath
        let nullInput = Darwin.open("/dev/null", O_RDONLY)
        guard nullInput >= 0, Darwin.dup2(nullInput, STDIN_FILENO) >= 0 else {
            throw HelperFailure.unsafeWorkspace("could not seal command standard input")
        }
        Darwin.close(nullInput)

        for key in ProcessInfo.processInfo.environment.keys { Darwin.unsetenv(key) }
        // SwiftPM's cwd is the retained package-directory descriptor. Keep its
        // HOME/TMP references relative to that descriptor-bound cwd too; an
        // absolute pathname obtained from getcwd can be renamed or redirected
        // after validation even though fchdir itself remains bound.
        let supportPath = request.kind == .swift
            ? ".llmini-build"
            : commandDirectoryPath + "/.llmini-build"
        var environment = [
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "HOME": supportPath + "/Home",
            "TMPDIR": supportPath + "/Tmp",
            "CI": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "/usr/bin/false",
            // SwiftPM's read-only repository probes must not refresh .git/index
            // outside managed build storage. Required Git writes remain writes
            // and are still detected by the strict workspace observation.
            "GIT_OPTIONAL_LOCKS": "0",
            "PAGER": "cat",
        ]
        if request.kind == .script, let relativePath = request.relativePath {
            // Scripts run as `sh /dev/fd/N`, so $0 and BASH_SOURCE name the
            // descriptor. Give the project-relative path, resolved from this cwd.
            environment["LLMINI_SCRIPT_PATH"] = relativePath
        }
        if let account = getpwuid(getuid()) {
            // HOME stays private for toolchain caches. Scripts still learn the
            // real account and home (e.g. for ~/Desktop) instead of failing on
            // an unset USER or guessing through dscl.
            let name = String(cString: account.pointee.pw_name)
            environment["USER"] = name
            environment["LOGNAME"] = name
            environment["LLMINI_USER_HOME"] = String(cString: account.pointee.pw_dir)
        }
        for (key, value) in environment {
            guard Darwin.setenv(key, value, 1) == 0 else {
                throw HelperFailure.unsafeWorkspace("could not prepare command environment")
            }
        }

        if command.snapshotLaunch != nil {
            try launchSnapshot(command)
        }

        var cArguments = command.arguments.map { strdup($0) }
        cArguments.append(nil)
        _ = command.executable.withCString { executable in
            Darwin.execv(executable, &cArguments)
        }
        throw HelperFailure.commandUnavailable(command.executable)
    } catch {
        fail(error)
    }
}

/// Whether `/bin/zsh` still starts under this sandbox profile on the running
/// macOS. The trial runs in a child of its own (`sandbox-exec`), because a
/// profile applied to this process cannot be taken back. It reads nothing,
/// writes nothing and inherits no descriptor but `/dev/null`.
/// The app's empty report file, or -1: only a regular, empty file of this
/// user is written to, and a link in its place is not followed.
private func openConfinementReport(_ path: String) -> Int32 {
    let descriptor = Darwin.open(path, O_WRONLY | O_NOFOLLOW | O_CLOEXEC)
    guard descriptor >= 0 else { return -1 }
    var status = stat()
    guard fstat(descriptor, &status) == 0, status.st_mode & S_IFMT == S_IFREG,
          status.st_uid == getuid(), status.st_size == 0, status.st_nlink == 1 else {
        Darwin.close(descriptor)
        return -1
    }
    return descriptor
}

private func shellStartsUnderSandbox(_ profile: String) -> Bool {
    var actions: posix_spawn_file_actions_t?
    guard posix_spawn_file_actions_init(&actions) == 0 else { return false }
    defer { posix_spawn_file_actions_destroy(&actions) }
    for descriptor in [STDIN_FILENO, STDOUT_FILENO, STDERR_FILENO] {
        guard posix_spawn_file_actions_addopen(&actions, descriptor, "/dev/null",
            descriptor == STDIN_FILENO ? O_RDONLY : O_WRONLY, 0) == 0 else { return false }
    }
    var attributes: posix_spawnattr_t?
    guard posix_spawnattr_init(&attributes) == 0 else { return false }
    defer { posix_spawnattr_destroy(&attributes) }
    // Close everything else in the child, the ownership receipt included.
    guard posix_spawnattr_setflags(&attributes, Int16(POSIX_SPAWN_CLOEXEC_DEFAULT)) == 0 else { return false }
    let arguments = ["sandbox-exec", "-p", profile, "/bin/zsh", "-f", "-c", ":"]
    var cArguments: [UnsafeMutablePointer<CChar>?] = arguments.map { strdup($0) }
    cArguments.append(nil)
    defer { for pointer in cArguments { free(pointer) } }
    var cEnvironment: [UnsafeMutablePointer<CChar>?] = [strdup("PATH=/usr/bin:/bin"), nil]
    defer { for pointer in cEnvironment { free(pointer) } }
    var pid: pid_t = 0
    guard posix_spawn(&pid, "/usr/bin/sandbox-exec", &actions, &attributes, &cArguments, &cEnvironment) == 0 else {
        return false
    }
    var status: Int32 = 0
    while waitpid(pid, &status, 0) < 0 {
        if errno != EINTR { return false }
    }
    // WIFEXITED && WEXITSTATUS == 0
    return (status & 0x7f) == 0 && ((status >> 8) & 0xff) == 0
}

/// The agent's terminal. The shell is the point, so the helper
/// checks only the workspace identity, a workspace-bound starting directory
/// and a sealed stdin; the app's access mode decides whether it runs at all.
/// HOME is the account's real home so Git finds the user's configuration.
private func executeTerminal(_ request: TerminalRequest) -> Never {
    do {
        try TerminalCommandPolicy.validate(request.terminalCommand)
        let rootFD = request.workspacePath.withCString {
            Darwin.open($0, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
        }
        guard rootFD >= 0 else {
            throw HelperFailure.unsafeWorkspace("workspace root is unavailable or unsafe: " + String(cString: strerror(errno)))
        }
        try validateIdentity(
            descriptor: rootFD,
            expected: request.workspaceIdentity,
            label: "workspace"
        )
        var workingFD = Darwin.dup(rootFD)
        Darwin.close(rootFD)
        guard workingFD >= 0 else {
            throw HelperFailure.unsafeWorkspace("working directory descriptor is unavailable")
        }
        if let workingDirectory = request.workingDirectory {
            for component in try validatedRelativeComponents(workingDirectory) {
                let child = component.withCString {
                    Darwin.openat(workingFD, $0, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
                }
                let openError = errno
                Darwin.close(workingFD)
                guard child >= 0 else {
                    throw HelperFailure.unsafeWorkspace(
                        "cwd \(workingDirectory) is not a folder inside the project; omit cwd to start in the project root: \(String(cString: strerror(openError)))"
                    )
                }
                workingFD = child
            }
        }
        guard Darwin.fchdir(workingFD) == 0 else {
            throw HelperFailure.unsafeWorkspace("could not bind the terminal to the workspace: \(String(cString: strerror(errno)))")
        }
        Darwin.close(workingFD)
        // Keep a read-only ownership receipt across exec after sealing stdin.
        // The request has reached EOF. The host retains this same pipe object,
        // so even a protected, reparented nohup child has an unambiguous owner.
        // This descriptor deliberately has no CLOEXEC flag.
        _ = Darwin.fcntl(STDIN_FILENO, F_DUPFD, 3)
        let nullInput = Darwin.open("/dev/null", O_RDONLY)
        guard nullInput >= 0, Darwin.dup2(nullInput, STDIN_FILENO) >= 0 else {
            throw HelperFailure.unsafeWorkspace("could not seal terminal standard input")
        }
        Darwin.close(nullInput)

        if let paths = request.confinedTemporaryPaths {
            let root = URL(fileURLWithPath: request.workspacePath)
            let temporary = paths.map { URL(fileURLWithPath: $0) }
            let readOnly = (request.confinedReadOnlyPaths ?? []).map { URL(fileURLWithPath: $0) }
            guard request.userShell == nil,
                  ProjectTerminalPolicy.permits(request.terminalCommand, root: root, cwd: request.workingDirectory,
                    temporaryRoots: temporary, readOnlyRoots: readOnly) else { throw HelperFailure.invalidRequest }
            let candidates = ProjectTerminalPolicy.confinedProfiles(root: root, temporaryRoots: temporary, readOnlyRoots: readOnly)
            // Only the strict profile authorizes a command that runs without
            // asking; without it the command is refused, never weakened.
            guard let level = ProjectTerminalPolicy.confinementLevel(candidates, startsShell: shellStartsUnderSandbox)?.rawValue else {
                throw HelperFailure.unsafeWorkspace(ProjectTerminalPolicy.strictConfinementUnavailable)
            }
            // Opened before the sandbox, written after it holds: the app
            // learns which profile this command really runs under.
            let report = request.confinedProfileReportPath.map(openConfinementReport) ?? -1
            defer { if report >= 0 { Darwin.close(report) } }
            var error: UnsafeMutablePointer<CChar>?
            guard candidates[level].withCString({ initializeCommandSandbox($0, 0, &error) }) == 0 else {
                throw HelperFailure.unsafeWorkspace("project command confinement unavailable")
            }
            if report >= 0 {
                var digit = UInt8(ascii: "0") + UInt8(level)
                _ = Darwin.write(report, &digit, 1)
            }
        }

        let inherited = ProcessInfo.processInfo.environment
        for key in inherited.keys { Darwin.unsetenv(key) }
        // Keep the host's exact launch ticket across the helper's deliberate
        // environment reset, including captured login-shell environments.
        if let token = inherited["LLMINI_PROCESS_OWNER"], UUID(uuidString: token) != nil {
            Darwin.setenv("LLMINI_PROCESS_OWNER", token, 1)
        }
        if let launch = request.userShell, let kind = UserShellPolicy.kind(ofShellPath: launch.shellPath) {
            let account = getpwuid(getuid()).map {
                (name: String(cString: $0.pointee.pw_name), home: String(cString: $0.pointee.pw_dir))
            }
            var environment = UserShellPolicy.environment(
                for: launch, workspacePath: request.workspacePath, account: account
            )
            if environment["TMPDIR"]?.isEmpty ?? true { environment["TMPDIR"] = inherited["TMPDIR"] ?? "/tmp" }
            for (key, value) in environment {
                guard Darwin.setenv(key, value, 1) == 0 else {
                    throw HelperFailure.unsafeWorkspace("could not prepare terminal environment")
                }
            }
            // The app asked for this snapshot. Text that is not the file the
            // app wrote must not run, and dropping the user's aliases and
            // options could change what the command does (noclobber, rm -i),
            // so a snapshot that cannot be verified stops the command here.
            if let snapshotPath = launch.snapshotPath {
                guard let verified = UserShellSnapshotSeal.openVerified(path: snapshotPath, seal: launch.snapshotSeal) else {
                    throw HelperFailure.unsafeWorkspace(UserShellPolicy.snapshotChangedMessage)
                }
                let target = UserShellPolicy.snapshotDescriptor
                if verified != target {
                    guard Darwin.fcntl(target, F_GETFD) == -1, errno == EBADF,
                          Darwin.dup2(verified, target) == target else {
                        throw HelperFailure.unsafeWorkspace("could not prepare terminal environment")
                    }
                    Darwin.close(verified)
                }
            }
            let script = UserShellPolicy.script(
                kind: kind, sourcesSnapshot: launch.snapshotPath != nil, command: request.terminalCommand
            )
            var cArguments: [UnsafeMutablePointer<CChar>?] = UserShellPolicy.arguments(kind: kind, script: script)
                .map { strdup($0) }
            cArguments.append(nil)
            _ = launch.shellPath.withCString { Darwin.execv($0, &cArguments) }
            throw HelperFailure.commandUnavailable(launch.shellPath)
        }
        var environment = [
            "PATH": "/opt/homebrew/bin:/opt/homebrew/sbin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "LANG": "en_US.UTF-8",
            "LC_ALL": "en_US.UTF-8",
            "TMPDIR": inherited["TMPDIR"] ?? "/tmp",
            "SHELL": "/bin/zsh",
            "TERM": "dumb",
            "NO_COLOR": "1",
            "CI": "1",
            "PAGER": "cat",
            "GIT_PAGER": "cat",
            // Nothing can type into an editor: a commit without -m aborts on
            // its empty message instead of waiting until the timeout.
            "GIT_EDITOR": "true",
            "EDITOR": "true",
            "VISUAL": "true",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "/usr/bin/false",
            "HOMEBREW_NO_AUTO_UPDATE": "1",
            // __pycache__ would count as a workspace change after every test run.
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "LLMINI_WORKSPACE": request.workspacePath,
        ]
        if let account = getpwuid(getuid()) {
            let name = String(cString: account.pointee.pw_name)
            environment["USER"] = name
            environment["LOGNAME"] = name
            environment["HOME"] = String(cString: account.pointee.pw_dir)
        }
        if request.confinedTemporaryPaths != nil { environment = UserShellPolicy.confinedEnvironment(environment) }
        for (key, value) in environment {
            guard Darwin.setenv(key, value, 1) == 0 else {
                throw HelperFailure.unsafeWorkspace("could not prepare terminal environment")
            }
        }
        if let temporary = request.confinedTemporaryPaths {
            Darwin.setenv("PATH", "/usr/bin:/bin", 1)
            Darwin.setenv("HOME", request.workspacePath, 1)
            // A confined command never sees the shared temporary folders: its
            // temporary files, zsh's here-documents included, go to the run's
            // private scratch folder, the only place outside the project that
            // the sandbox profile lets it write.
            if let scratch = temporary.first {
                Darwin.setenv("TMPDIR", scratch.hasSuffix("/") ? scratch : scratch + "/", 1)
                Darwin.setenv("TMPPREFIX", (scratch.hasSuffix("/") ? String(scratch.dropLast()) : scratch) + "/zsh", 1)
            } else {
                Darwin.unsetenv("TMPDIR")
            }
        }
        // -f skips personal startup files so every run starts the same way;
        // pipefail keeps `swift test | tail` failing when the tests fail.
        let argv: [String] = ["zsh", "-f", "-o", "pipefail", "-c", request.terminalCommand]
        var cArguments: [UnsafeMutablePointer<CChar>?] = argv.map { strdup($0) }
        cArguments.append(nil)
        _ = "/bin/zsh".withCString { Darwin.execv($0, &cArguments) }
        throw HelperFailure.commandUnavailable("/bin/zsh")
    } catch {
        fail(error)
    }
}

private func executeSafeShell(_ request: SafeShellRequest) -> Never {
    do {
        guard request.risk == .readOnly else {
            throw HelperFailure.unsafeWorkspace("safe shell risk declaration was rejected")
        }
        let invocation = try SafeShellCommandPolicy.validate(
            program: request.program,
            arguments: request.arguments
        )
        guard invocation.risk == request.risk else {
            throw HelperFailure.unsafeWorkspace("safe shell risk classification changed")
        }
        let rootFD = request.workspacePath.withCString {
            Darwin.open($0, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
        }
        guard rootFD >= 0 else {
            throw HelperFailure.unsafeWorkspace("workspace root is unavailable or unsafe: " + String(cString: strerror(errno)))
        }
        defer { Darwin.close(rootFD) }
        try validateIdentity(
            descriptor: rootFD,
            expected: request.workspaceIdentity,
            label: "workspace"
        )

        let workingFD: Int32
        if let workingDirectory = request.workingDirectory {
            let components = try validatedRelativeComponents(workingDirectory)
            var current = Darwin.dup(rootFD)
            guard current >= 0 else {
                throw HelperFailure.unsafeWorkspace("working directory descriptor is unavailable")
            }
            for component in components {
                let child = component.withCString {
                    Darwin.openat(current, $0, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
                }
                Darwin.close(current)
                guard child >= 0 else {
                    throw HelperFailure.unsafeWorkspace("unsafe working directory: \(workingDirectory)")
                }
                current = child
            }
            workingFD = current
        } else {
            workingFD = Darwin.dup(rootFD)
        }
        guard workingFD >= 0 else {
            throw HelperFailure.unsafeWorkspace("working directory is unavailable")
        }
        defer { Darwin.close(workingFD) }

        var retainedDescriptors: [Int32] = []
        defer { retainedDescriptors.forEach { Darwin.close($0) } }
        var arguments = invocation.arguments
        // `/dev/fd/N` is traversable only for a regular-file descriptor on
        // Darwin; the same path for a directory descriptor fails with ENOTDIR
        // whether or not a trailing slash is present. A directory operand is
        // therefore never substituted. Exactly one directory operand is
        // supported, and only for `ls`: the helper binds the process to that
        // already-verified descriptor with `fchdir` and passes the literal
        // `"."`, so the name is never resolved again and no path race exists.
        var directoryOperandFD: Int32?
        for index in invocation.pathArgumentIndexes {
            let (descriptor, isDirectory) = try openSafeShellOperand(
                arguments[index],
                directoryFD: workingFD
            )
            retainedDescriptors.append(descriptor)
            guard isDirectory else {
                arguments[index] = "/dev/fd/\(descriptor)"
                continue
            }
            guard invocation.program == .ls else {
                throw HelperFailure.unsafeWorkspace(
                    "directory operands are supported only by ls; use list_files"
                )
            }
            guard directoryOperandFD == nil else {
                throw HelperFailure.unsafeWorkspace(
                    "Use list_files for multiple directories"
                )
            }
            directoryOperandFD = descriptor
            arguments[index] = "."
        }

        guard Darwin.fchdir(directoryOperandFD ?? workingFD) == 0 else {
            throw HelperFailure.unsafeWorkspace("could not bind command cwd to the workspace: \(String(cString: strerror(errno)))")
        }
        let nullInput = Darwin.open("/dev/null", O_RDONLY)
        guard nullInput >= 0, Darwin.dup2(nullInput, STDIN_FILENO) >= 0 else {
            throw HelperFailure.unsafeWorkspace("could not seal command standard input")
        }
        Darwin.close(nullInput)

        for key in ProcessInfo.processInfo.environment.keys { Darwin.unsetenv(key) }
        let environment = [
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "HOME": request.workspacePath,
            "TMPDIR": request.workspacePath,
            "CI": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "/usr/bin/false",
            "PAGER": "cat",
        ]
        for (key, value) in environment {
            guard Darwin.setenv(key, value, 1) == 0 else {
                throw HelperFailure.unsafeWorkspace("could not prepare safe shell environment")
            }
        }

        let executable = request.program.executablePath
        guard FileManager.default.isExecutableFile(atPath: executable) else {
            throw HelperFailure.commandUnavailable(request.program.rawValue)
        }
        var cArguments = ([request.program.rawValue] + arguments).map { strdup($0) }
        cArguments.append(nil)
        _ = executable.withCString { Darwin.execv($0, &cArguments) }
        throw HelperFailure.commandUnavailable(request.program.rawValue)
    } catch {
        fail(error)
    }
}

struct LLMiniGitSandboxHelper {
    static func main() {
        guard Darwin.setpgid(0, 0) == 0 || errno == EACCES else {
            fail(HelperFailure.unsafeWorkspace("could not create Git process group"))
        }
        do {
            let requestData = FileHandle.standardInput.readDataToEndOfFile()
            guard requestData.count <= 64 * 1024 else { throw HelperFailure.invalidRequest }
            if let terminalRequest = try? JSONDecoder().decode(
                TerminalRequest.self,
                from: requestData
            ) {
                executeTerminal(terminalRequest)
            }
            if let shellRequest = try? JSONDecoder().decode(
                SafeShellRequest.self,
                from: requestData
            ) {
                executeSafeShell(shellRequest)
            }
            if let commandRequest = try? JSONDecoder().decode(
                WorkspaceCommandRequest.self,
                from: requestData
            ) {
                executeWorkspaceCommand(commandRequest)
            }
            let readRequest = try? JSONDecoder().decode(GitHelperRequest.self, from: requestData)
            let mutationRequest = try? JSONDecoder().decode(
                GitMutationRequest.self,
                from: requestData
            )
            guard (readRequest == nil) != (mutationRequest == nil) else {
                throw HelperFailure.invalidRequest
            }
            let workspacePath = readRequest?.workspacePath ?? mutationRequest!.workspacePath
            let workspaceIdentity = readRequest?.workspaceIdentity
                ?? mutationRequest!.workspaceIdentity
            let gitDirectoryIdentity = readRequest?.gitDirectoryIdentity
                ?? mutationRequest!.gitDirectoryIdentity
            let rootFD = workspacePath.withCString { path in
                Darwin.open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
            }
            guard rootFD >= 0 else {
                throw HelperFailure.unsafeWorkspace("workspace root is unavailable or unsafe: " + String(cString: strerror(errno)))
            }
            defer { Darwin.close(rootFD) }
            try validateIdentity(
                descriptor: rootFD,
                expected: workspaceIdentity,
                label: "workspace"
            )
            let gitFD = ".git".withCString { name in
                Darwin.openat(rootFD, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
            }
            guard gitFD >= 0 else {
                throw HelperFailure.unsafeWorkspace("standalone .git directory is required")
            }
            defer { Darwin.close(gitFD) }
            try validateIdentity(
                descriptor: gitFD,
                expected: gitDirectoryIdentity,
                label: ".git"
            )
            guard !exists("commondir", in: gitFD) else {
                throw HelperFailure.unsafeWorkspace("linked worktrees are not supported")
            }
            let objectsFD = "objects".withCString { name in
                Darwin.openat(gitFD, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
            }
            guard objectsFD >= 0 else {
                throw HelperFailure.unsafeWorkspace(".git/objects is missing or unsafe")
            }
            defer { Darwin.close(objectsFD) }
            let infoFD = "info".withCString { name in
                Darwin.openat(objectsFD, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
            }
            if infoFD >= 0 {
                defer { Darwin.close(infoFD) }
                guard !exists("alternates", in: infoFD) else {
                    throw HelperFailure.unsafeWorkspace("object alternates are not supported")
                }
            } else if errno != ENOENT {
                throw HelperFailure.unsafeWorkspace(".git/objects/info is unsafe")
            }
            var attributeBytes = 0
            let gitInfoFD = "info".withCString { name in
                Darwin.openat(gitFD, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
            }
            if gitInfoFD >= 0 {
                defer { Darwin.close(gitInfoFD) }
                if exists("attributes", in: gitInfoFD) {
                    attributeBytes += try GitAttributePolicy.validateFile(
                        name: "attributes", directoryFD: gitInfoFD, label: ".git/info/attributes"
                    )
                }
            } else if errno != ENOENT {
                throw HelperFailure.unsafeWorkspace(".git/info is unsafe")
            }

            let exclusions = GitAttributeScanExclusions.capture(
                rootFD: rootFD, gitFD: gitFD, additionalPaths: mutationRequest?.paths ?? []
            )
            var scannedEntries = 0
            try validateWorktreeAttributeFiles(
                directoryFD: rootFD,
                depth: 0,
                excludedRootDirectories: exclusions.rootDirectories,
                scannedEntries: &scannedEntries,
                attributeBytes: &attributeBytes
            )

            var retainedMutationFiles: [Int32] = []
            if let mutationRequest {
                try GitMutationPolicy.validate(
                    kind: mutationRequest.kind,
                    paths: mutationRequest.paths,
                    message: mutationRequest.message
                )
                for path in mutationRequest.paths {
                    retainedMutationFiles.append(
                        try openRelative(
                            path,
                            rootFD: rootFD,
                            finalFlags: O_RDONLY,
                            expectedType: S_IFREG
                        )
                    )
                }
            }
            defer { retainedMutationFiles.forEach { Darwin.close($0) } }

            guard Darwin.fchdir(rootFD) == 0 else {
                throw HelperFailure.unsafeWorkspace("could not bind Git to the workspace descriptor: \(String(cString: strerror(errno)))")
            }
            let nullInput = Darwin.open("/dev/null", O_RDONLY)
            guard nullInput >= 0, Darwin.dup2(nullInput, STDIN_FILENO) >= 0 else {
                throw HelperFailure.unsafeWorkspace("could not seal Git standard input")
            }
            Darwin.close(nullInput)

            for key in ProcessInfo.processInfo.environment.keys {
                Darwin.unsetenv(key)
            }
            let environment = [
                "PATH": "/usr/bin:/bin",
                "LANG": "C",
                "LC_ALL": "C",
                "HOME": "/var/empty",
                "XDG_CONFIG_HOME": "/var/empty",
                "GIT_CONFIG_SYSTEM": "/dev/null",
                "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_ATTR_NOSYSTEM": "1",
                "GIT_NO_LAZY_FETCH": "1",
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_OPTIONAL_LOCKS": "0",
                "GIT_PAGER": "cat",
                "PAGER": "cat",
                "GIT_DIR": ".git",
                "GIT_WORK_TREE": ".",
            ]
            for (key, value) in environment {
                guard Darwin.setenv(key, value, 1) == 0 else {
                    throw HelperFailure.unsafeWorkspace("could not prepare the Git environment")
                }
            }

            guard let gitExecutable = TrustedDeveloperTool.git.resolve() else {
                throw HelperFailure.gitUnavailable
            }
            try validateStoredGitAttributes(
                executable: gitExecutable,
                environment: environment,
                includeRestoreSource: mutationRequest?.kind == .restore,
                attributeBytes: &attributeBytes
            )
            let arguments: [String]
            if let readRequest {
                arguments = gitArguments(for: readRequest.operation)
            } else if let mutationRequest {
                arguments = try gitArguments(for: mutationRequest)
            } else {
                throw HelperFailure.invalidRequest
            }
            try exclusions.revalidate(rootFD: rootFD, gitFD: gitFD)
            var cArguments = arguments.map { strdup($0) }
            cArguments.append(nil)
            Darwin.execv(gitExecutable, &cArguments)
            throw HelperFailure.gitUnavailable
        } catch {
            fail(error)
        }
    }
}

#if DEBUG
private func restoreTestPreferenceIsolation() {
    let environment = ProcessInfo.processInfo.environment
    guard environment["LLMINI_TEST_HOST"] == "1", environment["LLMINI_TEST_PREF_ISOLATION"] == "1" else { return }
    guard let path = environment["LLMINI_TEST_FS_SANDBOX_PROFILE"] else { exit(1) }
    let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
    guard fd >= 0 else { exit(1) }
    defer { Darwin.close(fd) }
    var status = stat()
    guard fstat(fd, &status) == 0, status.st_uid == getuid(), status.st_mode & S_IFMT == S_IFREG,
          status.st_size > 0, status.st_size <= 1024 * 1024 else { exit(1) }
    var data = Data(count: Int(status.st_size)), offset = 0
    while offset < data.count {
        let count = data.withUnsafeMutableBytes { Darwin.read(fd, $0.baseAddress!.advanced(by: offset), $0.count - offset) }
        if count < 0 && errno == EINTR { continue }
        guard count > 0 else { exit(1) }
        offset += count
    }
    guard let profile = String(data: data, encoding: .utf8), !profile.contains("\0") else { exit(1) }
    var error: UnsafeMutablePointer<CChar>?
    guard profile.withCString({ initializeCommandSandbox($0, 0, &error) }) == 0 else { exit(1) }
}
#endif

// Host-owned launch handshake. Read exactly one byte so subsequent MCP/worker
// protocol input belongs unchanged to the approved executable after exec.
private func executeOwnedProcess(_ arguments: [String]) -> Never {
    guard arguments.count >= 3, arguments[2].hasPrefix("/"),
          arguments.reduce(0, { $0 + $1.utf8.count }) <= 2 * 1024 * 1024 else { exit(1) }
    var byte: UInt8 = 1
    guard Darwin.read(STDIN_FILENO, &byte, 1) == 1, byte == 0 || byte == 10 else { exit(1) }
    #if DEBUG
    restoreTestPreferenceIsolation()
    #endif
    var argv: [UnsafeMutablePointer<CChar>?] = arguments.dropFirst(2).map { strdup($0) }
    argv.append(nil)
    arguments[2].withCString { _ = Darwin.execv($0, &argv) }
    exit(1)
}

if CommandLine.arguments.dropFirst().first == "--owned-exec" {
    executeOwnedProcess(CommandLine.arguments)
}

// Relaunch is the sole intentionally post-termination child. It is created
// only after AppKit approves Quit and never polls a refused Quit indefinitely.
private func relaunchAfterExit(_ arguments: [String]) -> Never {
    guard arguments.count == 6, let pid = pid_t(arguments[2]), pid > 1, pid != getpid(),
          let seconds = UInt64(arguments[3]), seconds > 0,
          let microseconds = UInt64(arguments[4]), microseconds < 1_000_000 else { exit(1) }
    let ownApp = URL(fileURLWithPath: arguments[0]).standardizedFileURL
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let app = URL(fileURLWithPath: arguments[5]).standardizedFileURL
    guard ownApp == app, app.pathExtension == "app" else { exit(1) }
    let deadline = ProcessInfo.processInfo.systemUptime + 8
    while ProcessInfo.processInfo.systemUptime < deadline {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        let read = proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size)
        let exited: Bool
        if read == size {
            exited = info.pbi_start_tvsec != seconds || info.pbi_start_tvusec != microseconds
                || info.pbi_status == UInt32(SZOMB)
        } else { exited = Darwin.kill(pid, 0) < 0 && errno == ESRCH }
        if exited {
            var argv: [UnsafeMutablePointer<CChar>?] = [strdup("open"), strdup(app.path), nil]
            Darwin.execv("/usr/bin/open", &argv)
            exit(1)
        }
        Thread.sleep(forTimeInterval: 0.1)
    }
    exit(1)
}

if CommandLine.arguments.dropFirst().first == "--relaunch-after-exit" {
    relaunchAfterExit(CommandLine.arguments)
}
// A single blocked kqueue wait covers all journaled launches. No user code
// starts until the host has observed the one-byte readiness receipt.
private func reapAfterHostExit(_ arguments: [String]) -> Never {
    guard arguments.count == 6, let pid = pid_t(arguments[2]), pid == getppid(),
          let seconds = UInt64(arguments[3]), let micros = UInt64(arguments[4]),
          let origin = TerminalBackgroundProcesses.Identity.capture(pid),
          origin.startSeconds == seconds, origin.startMicroseconds == micros else { exit(1) }
    let queue = kqueue()
    guard queue >= 0 else { exit(1) }
    var change = kevent(ident: UInt(pid), filter: Int16(EVFILT_PROC),
        flags: UInt16(EV_ADD | EV_ENABLE | EV_ONESHOT), fflags: UInt32(NOTE_EXIT),
        data: 0, udata: nil)
    guard kevent(queue, &change, 1, nil, 0, nil) == 0 else { exit(1) }
    _ = fcntl(STDOUT_FILENO, F_SETNOSIGPIPE, 1)
    var ready: UInt8 = 1
    _ = Darwin.write(STDOUT_FILENO, &ready, 1)
    Darwin.close(STDOUT_FILENO)
    var event = kevent()
    var received: Int32
    repeat { received = kevent(queue, nil, 0, &event, 1, nil) } while received < 0 && errno == EINTR
    Darwin.close(queue)
    guard received == 1, event.ident == UInt(pid), event.fflags & UInt32(NOTE_EXIT) != 0 else { exit(1) }
    exit(TerminalBackgroundProcesses.reapAfterHostExit(at: URL(fileURLWithPath: arguments[5]), origin: origin) ? 0 : 1)
}

if CommandLine.arguments.dropFirst().first == "--reap-after-host-exit" {
    reapAfterHostExit(CommandLine.arguments)
}

LLMiniGitSandboxHelper.main()
