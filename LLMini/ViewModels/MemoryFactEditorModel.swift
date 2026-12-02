import Foundation
import Observation

@MainActor
@Observable
final class MemoryFactEditorModel {
    enum Scope: String, CaseIterable { case personal, project }
    let chat: ChatRuntimeIdentity
    let coordinator: StructuredMemoryCoordinator
    var draft = ""
    private(set) var storage: MemoryFactStorage = .session
    private(set) var scope: Scope = .personal
    private(set) var facts: [MemoryFactSnapshot] = []
    private(set) var localAvailable = false
    private(set) var projectPath: String?
    private(set) var editing: MemoryFactSnapshot?
    private(set) var isEditing = false
    private(set) var errorMessage: String?
    private(set) var contextResetError: String?
    private(set) var statusMessage: String?
    private var access: MemoryFactAccess?
    private var editAccess: MemoryFactAccess?

    init(chat: ChatRuntimeIdentity, coordinator: StructuredMemoryCoordinator) {
        self.chat = chat; self.coordinator = coordinator
    }

    var hasUnsavedChanges: Bool { isEditing && draft != (editing?.text ?? "") }
    var canSave: Bool {
        isEditing && editAccess != nil && !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && draft.utf8.count <= 2_048 && !draft.contains("\0")
            && (editing == nil || draft != editing?.text)
    }

    func refresh(projectPath: String?) {
        self.projectPath = projectPath
        do {
            storage = try coordinator.storage(for: chat)
            localAvailable = try coordinator.localAvailable(for: chat)
            let target: MemoryFactScope
            switch scope {
            case .personal: target = .personal
            case .project:
                guard let projectPath else { throw MemoryFactError.workspaceChanged }
                target = .workspace(try AgentRuntime.WorkspaceRootBinding.capture(path: projectPath))
            }
            let fresh = try coordinator.access(for: chat, scope: target)
            let rows = try coordinator.list(fresh)
            access = fresh; facts = rows
            // Existing draft keeps its original access and revision, even if
            // text returns A→B→A or the project/selector returns to its old value.
        } catch {
            access = nil; facts = []
            errorMessage = error.localizedDescription
        }
    }

    func selectStorage(_ value: MemoryFactStorage) {
        guard !hasUnsavedChanges else { return }
        do {
            let previous = try coordinator.storage(for: chat)
            let result = try coordinator.selectStorage(value, for: chat)
            storage = result.value
            if previous != result.value { contextResetError = result.contextResetError }
            discardDraft(); errorMessage = nil
            refresh(projectPath: projectPath)
        } catch { errorMessage = error.localizedDescription }
    }

    func selectScope(_ value: Scope) {
        guard !hasUnsavedChanges else { return }
        discardDraft(); scope = value; errorMessage = nil
        refresh(projectPath: projectPath)
    }

    func beginNew() {
        guard !hasUnsavedChanges, let access else { return }
        editAccess = access; editing = nil; draft = ""; isEditing = true
        errorMessage = nil; statusMessage = nil
    }

    func edit(_ fact: MemoryFactSnapshot) {
        guard !hasUnsavedChanges, let access, facts.contains(fact) else { return }
        editAccess = access; editing = fact; draft = fact.text; isEditing = true
        errorMessage = nil; statusMessage = nil
    }

    func discardDraft() {
        draft = ""; editing = nil; editAccess = nil; isEditing = false
        errorMessage = nil
        refresh(projectPath: projectPath)
    }

    func save() {
        guard canSave, let editAccess else { return }
        do {
            let result: MemoryFactCommit<MemoryFactMutation>
            if let editing { result = try coordinator.update(editing, text: draft, access: editAccess) }
            else { result = try coordinator.remember(draft, access: editAccess) }
            if result.value.didChange { contextResetError = result.contextResetError }
            errorMessage = nil
            statusMessage = result.value.didChange ? "Fact saved." : "This fact is already saved."
            discardDraft()
            refresh(projectPath: projectPath)
        } catch {
            // Never change the loaded ID/revision or discard the proposed text
            // on failed commit. Retrying cannot silently adopt a newer revision.
            errorMessage = error.localizedDescription; statusMessage = nil
        }
    }

    func deleteEditing() {
        guard let editing, let editAccess, !hasUnsavedChanges else { return }
        do {
            let result = try coordinator.delete(editing, access: editAccess)
            contextResetError = result.contextResetError
            errorMessage = nil; statusMessage = "Fact deleted."
            discardDraft(); refresh(projectPath: projectPath)
        } catch { errorMessage = error.localizedDescription; statusMessage = nil }
    }

    func retryContextReset() {
        do { try coordinator.retryContextReset(for: chat); contextResetError = nil }
        catch { contextResetError = error.localizedDescription }
    }
}
