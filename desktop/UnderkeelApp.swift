import AppKit
import Darwin
import Foundation
import UniformTypeIdentifiers
import WebKit

/// Custom WKWebView that seamlessly accepts drag-and-drop of `.gguf` model files from Finder.
final class DropWebView: WKWebView {
    var onDropGGUF: ((URL) -> Void)?

    override init(frame: CGRect, configuration: WKWebViewConfiguration) {
        super.init(frame: frame, configuration: configuration)
        registerForDraggedTypes([.fileURL])
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        registerForDraggedTypes([.fileURL])
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        if extractGGUF(from: sender) != nil {
            return .copy
        }
        return super.draggingEntered(sender)
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        if let url = extractGGUF(from: sender) {
            onDropGGUF?(url)
            return true
        }
        return super.performDragOperation(sender)
    }

    private func extractGGUF(from info: NSDraggingInfo) -> URL? {
        guard let urls = info.draggingPasteboard.readObjects(
            forClasses: [NSURL.self],
            options: [.urlReadingFileURLsOnly: true]
        ) as? [URL] else {
            return nil
        }
        return urls.first { $0.pathExtension.lowercased() == "gguf" }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, WKScriptMessageHandler, WKNavigationDelegate {
    private var window: NSWindow!
    private var webView: DropWebView!
    private var statusItem: NSStatusItem!
    private var serverProcess: Process?
    private var serverPort: UInt16 = 11434
    private var isQuitting = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.appearance = NSAppearance(named: .darkAqua)
        serverPort = findFreePort(startingAt: 11434)

        setupMainMenu()
        setupStatusBar()
        setupWindow()
        startBundledServer()
        waitForServerAndLoad()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showMainWindow()
        return true
    }

    func application(_ sender: NSApplication, openFile filename: String) -> Bool {
        let url = URL(fileURLWithPath: filename)
        if url.pathExtension.lowercased() == "gguf" {
            showMainWindow()
            importGGUFFile(url: url)
            return true
        }
        return false
    }

    func applicationWillTerminate(_ notification: Notification) {
        isQuitting = true
        stopBundledServer()
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        if isQuitting {
            return true
        }
        // Keep the local OpenAI/Ollama infra server running in the menu bar when closing the window.
        sender.orderOut(nil)
        return false
    }

    // MARK: - Window & WebView

    private func setupWindow() {
        let rect = NSRect(x: 0, y: 0, width: 1340, height: 860)
        window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = "Underkeel Studio"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.backgroundColor = NSColor(calibratedRed: 0.043, green: 0.055, blue: 0.078, alpha: 1.0)
        window.minSize = NSSize(width: 920, height: 620)
        window.center()
        window.delegate = self

        let config = WKWebViewConfiguration()
        config.userContentController.add(self, name: "underkeel")
        config.preferences.setValue(true, forKey: "developerExtrasEnabled")

        webView = DropWebView(frame: rect, configuration: config)
        webView.autoresizingMask = [.width, .height]
        webView.setValue(false, forKey: "drawsBackground")
        webView.navigationDelegate = self
        webView.onDropGGUF = { [weak self] url in
            self?.importGGUFFile(url: url)
        }

        let splash = """
        <!doctype html><html><body style="margin:0;height:100vh;display:flex;align-items:center;justify-content:center;background:#0b0e14;color:#9aa6bc;font-family:-apple-system,system-ui;flex-direction:column;gap:12px;">
        <div style="font-size:18px;font-weight:700;color:#eef2f8;">Underkeel Studio</div>
        <div style="font-size:13px;">Starting Apple Silicon Metal server on port \(serverPort)…</div>
        </body></html>
        """
        webView.loadHTMLString(splash, baseURL: nil)

        window.contentView = webView
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc private func showMainWindow() {
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc private func reloadWebView() {
        if let url = URL(string: "http://127.0.0.1:\(serverPort)/") {
            webView.load(URLRequest(url: url))
        }
    }

    @objc private func openInBrowser() {
        if let url = URL(string: "http://127.0.0.1:\(serverPort)/") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func copyOpenAIBase() {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString("http://127.0.0.1:\(serverPort)/v1", forType: .string)
    }

    @objc private func copyOllamaBase() {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString("http://127.0.0.1:\(serverPort)/api", forType: .string)
    }

    @objc private func quitApp() {
        isQuitting = true
        stopBundledServer()
        NSApp.terminate(nil)
    }

    // MARK: - Native Menu Bar & Status Bar

    private func setupMainMenu() {
        let mainMenu = NSMenu()

        // App Menu
        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "About Underkeel Studio", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Hide Underkeel Studio", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit Underkeel Studio", action: #selector(quitApp), keyEquivalent: "q")
        appItem.submenu = appMenu
        mainMenu.addItem(appItem)

        // File Menu
        let fileItem = NSMenuItem()
        let fileMenu = NSMenu(title: "File")
        fileMenu.addItem(withTitle: "Import .gguf Model…", action: #selector(openImportDialog), keyEquivalent: "o")
        fileMenu.addItem(withTitle: "Open Studio in Web Browser", action: #selector(openInBrowser), keyEquivalent: "b")
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        fileItem.submenu = fileMenu
        mainMenu.addItem(fileItem)

        // Edit Menu (enables Cmd+C/V/X/A/Z in WKWebView!)
        let editItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu
        mainMenu.addItem(editItem)

        // View Menu
        let viewItem = NSMenuItem()
        let viewMenu = NSMenu(title: "View")
        viewMenu.addItem(withTitle: "Reload Studio", action: #selector(reloadWebView), keyEquivalent: "r")
        viewItem.submenu = viewMenu
        mainMenu.addItem(viewItem)

        NSApp.mainMenu = mainMenu
    }

    private func setupStatusBar() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let btn = statusItem.button {
            if let img = NSImage(systemSymbolName: "cpu.fill", accessibilityDescription: "Underkeel") {
                img.isTemplate = true
                btn.image = img
            } else {
                btn.title = "UK"
            }
            btn.toolTip = "Underkeel Metal Server (port \(serverPort))"
        }
        let menu = NSMenu()
        let infoItem = NSMenuItem(title: "Underkeel Server · :\(serverPort) (Online)", action: nil, keyEquivalent: "")
        infoItem.isEnabled = false
        menu.addItem(infoItem)
        menu.addItem(.separator())
        menu.addItem(withTitle: "Show Underkeel Studio", action: #selector(showMainWindow), keyEquivalent: "")
        menu.addItem(withTitle: "Import .gguf Model…", action: #selector(openImportDialog), keyEquivalent: "")
        menu.addItem(.separator())
        menu.addItem(withTitle: "Copy OpenAI API URL (/v1)", action: #selector(copyOpenAIBase), keyEquivalent: "")
        menu.addItem(withTitle: "Copy Ollama API URL (/api)", action: #selector(copyOllamaBase), keyEquivalent: "")
        menu.addItem(withTitle: "Open in Web Browser", action: #selector(openInBrowser), keyEquivalent: "")
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit Underkeel", action: #selector(quitApp), keyEquivalent: "")
        statusItem.menu = menu
    }

    // MARK: - JS Bridge & Seamless Finder Import

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any],
              let action = body["action"] as? String else { return }
        if action == "importFile" {
            openImportDialog()
        }
    }

    @objc private func openImportDialog() {
        showMainWindow()
        let panel = NSOpenPanel()
        panel.title = "Import Local GGUF Model"
        panel.prompt = "Import into Underkeel"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if let ggufType = UTType(filenameExtension: "gguf") {
            panel.allowedContentTypes = [ggufType]
        }
        panel.beginSheetModal(for: window) { [weak self] resp in
            if resp == .OK, let url = panel.url {
                self?.importGGUFFile(url: url)
            }
        }
    }

    private func importGGUFFile(url: URL) {
        guard let endpoint = URL(string: "http://127.0.0.1:\(serverPort)/api/import") else { return }
        var req = URLRequest(url: endpoint)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let payload: [String: Any] = ["path": url.path, "copy": false]
        req.httpBody = try? JSONSerialization.data(withJSONObject: payload)

        URLSession.shared.dataTask(with: req) { [weak self] data, _, err in
            let jsonText: String
            if let err = err {
                let escaped = err.localizedDescription.replacingOccurrences(of: "\"", with: "\\\"")
                jsonText = "{\"error\":\"\(escaped)\"}"
            } else if let data = data, let str = String(data: data, encoding: .utf8) {
                jsonText = str
            } else {
                jsonText = "{\"error\":\"Empty server response\"}"
            }
            DispatchQueue.main.async {
                self?.webView.evaluateJavaScript("window.__underkeelImported && window.__underkeelImported(\(jsonText));", completionHandler: nil)
            }
        }.resume()
    }

    // MARK: - Bundled Underkeel Infra Server Management

    private func findFreePort(startingAt start: UInt16) -> UInt16 {
        for candidate in start..<(start + 32) {
            let fd = socket(AF_INET, SOCK_STREAM, 0)
            if fd < 0 { continue }
            var yes: Int32 = 1
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
            var addr = sockaddr_in()
            addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            addr.sin_family = sa_family_t(AF_INET)
            addr.sin_port = candidate.bigEndian
            addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
            let ok = withUnsafePointer(to: &addr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0
                }
            }
            close(fd)
            if ok { return candidate }
        }
        return start
    }

    private func locateUnderkeelBinary() -> URL? {
        if let resURL = Bundle.main.url(forResource: "underkeel", withExtension: nil),
           FileManager.default.isExecutableFile(atPath: resURL.path) {
            return resURL
        }
        let bundleDir = Bundle.main.bundleURL.deletingLastPathComponent()
        let fallbacks = [
            bundleDir.appendingPathComponent("underkeel"),
            bundleDir.appendingPathComponent("../../target/release/underkeel").standardized,
            URL(fileURLWithPath: "/usr/local/bin/underkeel"),
        ]
        for f in fallbacks where FileManager.default.isExecutableFile(atPath: f.path) {
            return f
        }
        return nil
    }

    private func startBundledServer() {
        guard let bin = locateUnderkeelBinary() else {
            let alert = NSAlert()
            alert.messageText = "Underkeel Server Binary Not Found"
            alert.informativeText = "Expected bundled `underkeel` binary inside Underkeel.app/Contents/Resources/underkeel."
            alert.runModal()
            return
        }
        let proc = Process()
        proc.executableURL = bin
        proc.arguments = ["serve", "--host", "127.0.0.1", "--port", "\(serverPort)", "--kv", "q8_0"]
        var env = ProcessInfo.processInfo.environment
        env["UNDERKEEL_KV"] = "q8_0"
        proc.environment = env

        let logDir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs")
        try? FileManager.default.createDirectory(at: logDir, withIntermediateDirectories: true)
        let logURL = logDir.appendingPathComponent("UnderkeelStudio.log")
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        if let fh = try? FileHandle(forWritingTo: logURL) {
            fh.seekToEndOfFile()
            proc.standardOutput = fh
            proc.standardError = fh
        }
        do {
            try proc.run()
            serverProcess = proc
        } catch {
            NSLog("Failed to start underkeel server: %@", error.localizedDescription)
        }
    }

    private func stopBundledServer() {
        guard let proc = serverProcess else { return }
        if proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(1.5)
            while proc.isRunning && Date() < deadline {
                usleep(20_000)
            }
            if proc.isRunning {
                kill(proc.processIdentifier, SIGKILL)
            }
        }
        serverProcess = nil
    }

    private func waitForServerAndLoad(attempt: Int = 0) {
        guard let healthURL = URL(string: "http://127.0.0.1:\(serverPort)/health") else { return }
        let task = URLSession.shared.dataTask(with: healthURL) { [weak self] _, resp, _ in
            guard let self = self else { return }
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                DispatchQueue.main.async {
                    if let url = URL(string: "http://127.0.0.1:\(self.serverPort)/") {
                        self.webView.load(URLRequest(url: url))
                    }
                }
            } else if attempt < 80 {
                DispatchQueue.global().asyncAfter(deadline: .now() + 0.06) {
                    self.waitForServerAndLoad(attempt: attempt + 1)
                }
            }
        }
        task.resume()
    }
}

// Entrypoint
let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = AppDelegate()
app.delegate = delegate
app.run()
