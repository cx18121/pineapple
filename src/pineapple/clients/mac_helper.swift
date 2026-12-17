import AppKit
import ApplicationServices
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ScreenCaptureKit

final class FrameStore: NSObject, SCStreamOutput, @unchecked Sendable {
    private let lock = NSLock()
    private var latestBGRA = Data()
    private var width: Int = 0
    private var height: Int = 0
    private var seq: UInt32 = 0
    private let readySem = DispatchSemaphore(value: 0)
    private var signaled = false

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }

        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let rowBytes = w * 4
        var packed = Data(count: rowBytes * h)
        packed.withUnsafeMutableBytes { dstRaw in
            guard let dst = dstRaw.baseAddress else { return }
            if bpr == rowBytes {
                memcpy(dst, base, rowBytes * h)
            } else {
                for row in 0..<h {
                    memcpy(dst.advanced(by: row * rowBytes), base.advanced(by: row * bpr), rowBytes)
                }
            }
        }

        lock.lock()
        latestBGRA = packed
        width = w
        height = h
        seq &+= 1
        let shouldSignal = !signaled
        signaled = true
        lock.unlock()
        if shouldSignal { readySem.signal() }
    }

    func waitFirstFrame(timeoutSec: Double) -> Bool {
        return readySem.wait(timeout: .now() + timeoutSec) == .success
    }

    func snapshot() -> (Int, Int, UInt32, Data) {
        lock.lock()
        let out = (width, height, seq, latestBGRA)
        lock.unlock()
        return out
    }
}

final class AbortWatcher: @unchecked Sendable {
    private let lock = NSLock()
    private var abortedFlag = false
    private(set) var hotkeyOk = false

    func markAborted() {
        lock.lock()
        abortedFlag = true
        lock.unlock()
    }

    func isAborted() -> Bool {
        lock.lock()
        let v = abortedFlag
        lock.unlock()
        return v
    }

    func start() {
        let ready = DispatchSemaphore(value: 0)
        let thread = Thread { [weak self] in
            guard let self = self else { ready.signal(); return }
            let mask: CGEventMask = 1 << CGEventType.keyDown.rawValue
            let refcon = Unmanaged.passUnretained(self).toOpaque()
            let cb: CGEventTapCallBack = { _, type, event, userInfo in
                if type == .keyDown, let userInfo = userInfo {
                    let keyCode = event.getIntegerValueField(.keyboardEventKeycode)
                    let flags = event.flags
                    let wantCmdShift = flags.contains(.maskCommand) && flags.contains(.maskShift)
                    if keyCode == 47 && wantCmdShift {
                        let watcher = Unmanaged<AbortWatcher>.fromOpaque(userInfo).takeUnretainedValue()
                        watcher.markAborted()
                    }
                }
                return Unmanaged.passUnretained(event)
            }
            guard let tap = CGEvent.tapCreate(
                tap: .cgSessionEventTap,
                place: .headInsertEventTap,
                options: .listenOnly,
                eventsOfInterest: mask,
                callback: cb,
                userInfo: refcon
            ) else {
                self.hotkeyOk = false
                ready.signal()
                return
            }
            let src = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
            CFRunLoopAddSource(CFRunLoopGetCurrent(), src, .commonModes)
            CGEvent.tapEnable(tap: tap, enable: true)
            self.hotkeyOk = true
            ready.signal()
            CFRunLoopRun()
        }
        thread.start()
        _ = ready.wait(timeout: .now() + 1.0)
    }
}

func writeAll(_ fd: Int32, _ data: Data) {
    data.withUnsafeBytes { raw in
        guard let ptr = raw.baseAddress else { return }
        var sent = 0
        while sent < data.count {
            let n = write(fd, ptr.advanced(by: sent), data.count - sent)
            if n <= 0 { break }
            sent += n
        }
    }
}

func writeLine(_ text: String) {
    if let data = (text + "\n").data(using: .utf8) {
        writeAll(STDOUT_FILENO, data)
    }
}

let eventSource = CGEventSource(stateID: .privateState)

func postHover(x: Double, y: Double) {
    let pt = CGPoint(x: x, y: y)
    if let move = CGEvent(mouseEventSource: eventSource, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left) {
        move.flags = []
        move.post(tap: .cghidEventTap)
    }
}

func postMouseClick(x: Double, y: Double, button: CGMouseButton, clickCount: Int64) {
    let pt = CGPoint(x: x, y: y)
    let downType: CGEventType = (button == .right) ? .rightMouseDown : .leftMouseDown
    let upType: CGEventType = (button == .right) ? .rightMouseUp : .leftMouseUp
    postHover(x: x, y: y)
    for c in 1...clickCount {
        if let down = CGEvent(mouseEventSource: eventSource, mouseType: downType, mouseCursorPosition: pt, mouseButton: button) {
            down.flags = []
            down.setIntegerValueField(.mouseEventClickState, value: c)
            down.post(tap: .cghidEventTap)
        }
        if let up = CGEvent(mouseEventSource: eventSource, mouseType: upType, mouseCursorPosition: pt, mouseButton: button) {
            up.flags = []
            up.setIntegerValueField(.mouseEventClickState, value: c)
            up.post(tap: .cghidEventTap)
        }
    }
}

func postDrag(x1: Double, y1: Double, x2: Double, y2: Double) {
    let p1 = CGPoint(x: x1, y: y1)
    let p2 = CGPoint(x: x2, y: y2)
    postHover(x: x1, y: y1)
    usleep(15_000)
    if let down = CGEvent(mouseEventSource: eventSource, mouseType: .leftMouseDown, mouseCursorPosition: p1, mouseButton: .left) {
        down.flags = []
        down.post(tap: .cghidEventTap)
    }
    let steps = 12
    for i in 1...steps {
        let t = Double(i) / Double(steps)
        let pt = CGPoint(x: x1 + (x2 - x1) * t, y: y1 + (y2 - y1) * t)
        if let drag = CGEvent(mouseEventSource: eventSource, mouseType: .leftMouseDragged, mouseCursorPosition: pt, mouseButton: .left) {
            drag.flags = []
            drag.post(tap: .cghidEventTap)
        }
        usleep(8_000)
    }
    if let up = CGEvent(mouseEventSource: eventSource, mouseType: .leftMouseUp, mouseCursorPosition: p2, mouseButton: .left) {
        up.flags = []
        up.post(tap: .cghidEventTap)
    }
}

func postScroll(x: Double, y: Double, dy: Int32) {
    postHover(x: x, y: y)
    if let ev = CGEvent(scrollWheelEvent2Source: eventSource, units: .pixel, wheelCount: 1, wheel1: dy, wheel2: 0, wheel3: 0) {
        ev.flags = []
        ev.post(tap: .cghidEventTap)
    }
}

let asciiKeyMap: [Character: (CGKeyCode, Bool)] = [
    "a": (0, false), "b": (11, false), "c": (8, false), "d": (2, false), "e": (14, false),
    "f": (3, false), "g": (5, false), "h": (4, false), "i": (34, false), "j": (38, false),
    "k": (40, false), "l": (37, false), "m": (46, false), "n": (45, false), "o": (31, false),
    "p": (35, false), "q": (12, false), "r": (15, false), "s": (1, false), "t": (17, false),
    "u": (32, false), "v": (9, false), "w": (13, false), "x": (7, false), "y": (16, false),
    "z": (6, false),
    "0": (29, false), "1": (18, false), "2": (19, false), "3": (20, false), "4": (21, false),
    "5": (23, false), "6": (22, false), "7": (26, false), "8": (28, false), "9": (25, false),
    " ": (49, false), "-": (27, false), "=": (24, false), "[": (33, false), "]": (30, false),
    "\\": (42, false), ";": (41, false), "'": (39, false), ",": (43, false), ".": (47, false),
    "/": (44, false), "`": (50, false),
    "!": (18, true), "@": (19, true), "#": (20, true), "$": (21, true), "%": (23, true),
    "^": (22, true), "&": (26, true), "*": (28, true), "(": (25, true), ")": (29, true),
    "_": (27, true), "+": (24, true), "{": (33, true), "}": (30, true), "|": (42, true),
    ":": (41, true), "\"": (39, true), "<": (43, true), ">": (47, true), "?": (44, true),
    "~": (50, true)
]

let specialKeyMap: [String: CGKeyCode] = [
    "return": 36, "enter": 36, "tab": 48, "space": 49, "backspace": 51, "delete": 51,
    "escape": 53, "esc": 53, "left": 123, "right": 124, "down": 125, "up": 126,
    "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97,
    "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111
]

func postKey(_ code: CGKeyCode, flags: CGEventFlags = []) {
    if let down = CGEvent(keyboardEventSource: eventSource, virtualKey: code, keyDown: true),
       let up = CGEvent(keyboardEventSource: eventSource, virtualKey: code, keyDown: false) {
        down.flags = flags
        up.flags = flags
        down.post(tap: .cghidEventTap)
        up.post(tap: .cghidEventTap)
    }
}

func snapshotPasteboard(_ pb: NSPasteboard) -> [[(NSPasteboard.PasteboardType, Data)]] {
    var saved: [[(NSPasteboard.PasteboardType, Data)]] = []
    for item in pb.pasteboardItems ?? [] {
        var pairs: [(NSPasteboard.PasteboardType, Data)] = []
        for t in item.types {
            if let d = item.data(forType: t) {
                pairs.append((t, d))
            }
        }
        if !pairs.isEmpty { saved.append(pairs) }
    }
    return saved
}

func restorePasteboard(_ pb: NSPasteboard, _ saved: [[(NSPasteboard.PasteboardType, Data)]]) {
    pb.clearContents()
    guard !saved.isEmpty else { return }
    var items: [NSPasteboardItem] = []
    for pairs in saved {
        let item = NSPasteboardItem()
        for (t, d) in pairs {
            item.setData(d, forType: t)
        }
        items.append(item)
    }
    pb.writeObjects(items)
}

func postTextViaClipboard(_ text: String) {
    let pb = NSPasteboard.general
    let saved = snapshotPasteboard(pb)
    pb.clearContents()
    pb.setString(text, forType: .string)
    usleep(20_000)
    postKey(9, flags: .maskCommand)
    usleep(200_000)
    restorePasteboard(pb, saved)
}

func postTextKeystrokes(_ text: String) {
    for ch in text {
        if ch == "\n" || ch == "\r" {
            postKey(36)
            usleep(4_000)
            continue
        }
        let lower = Character(String(ch).lowercased())
        let isUpper = String(ch) != String(lower)
        if let (code, baseShift) = asciiKeyMap[ch] ?? (isUpper ? asciiKeyMap[lower].map { ($0.0, true) } : nil) {
            postKey(code, flags: baseShift ? .maskShift : [])
        } else {
            var u = Array(String(ch).utf16)
            if let down = CGEvent(keyboardEventSource: eventSource, virtualKey: 0, keyDown: true),
               let up = CGEvent(keyboardEventSource: eventSource, virtualKey: 0, keyDown: false) {
                down.flags = []
                up.flags = []
                down.keyboardSetUnicodeString(stringLength: u.count, unicodeString: &u)
                up.keyboardSetUnicodeString(stringLength: u.count, unicodeString: &u)
                down.post(tap: .cghidEventTap)
                up.post(tap: .cghidEventTap)
            }
        }
        usleep(4_000)
    }
}

func postText(_ text: String, replace: Bool = false) {
    if replace {
        postKey(0, flags: .maskCommand)
        usleep(20_000)
        postKey(51)
        usleep(20_000)
    }
    guard !text.isEmpty else { return }
    let needsPaste = text.count >= 200 || !text.allSatisfy({ $0.isASCII })
    if needsPaste {
        postTextViaClipboard(text)
    } else {
        postTextKeystrokes(text)
    }
}

func postKeyCombo(_ combo: String) {
    let parts = combo.lowercased().split(separator: "+").map(String.init)
    guard let keyName = parts.last else { return }
    let code: CGKeyCode
    if let special = specialKeyMap[keyName] {
        code = special
    } else if keyName.count == 1, let ch = keyName.first, let mapped = asciiKeyMap[ch] {
        code = mapped.0
    } else {
        return
    }
    var flags: CGEventFlags = []
    for p in parts.dropLast() {
        switch p {
        case "cmd", "command", "super", "meta": flags.insert(.maskCommand)
        case "ctrl", "control": flags.insert(.maskControl)
        case "alt", "option", "opt": flags.insert(.maskAlternate)
        case "shift": flags.insert(.maskShift)
        default: break
        }
    }
    postKey(code, flags: flags)
}

func waitUntilFrontmost(_ targets: [String], timeoutMs: Int = 600) {
    let steps = max(1, timeoutMs / 20)
    for _ in 0..<steps {
        let front = (NSWorkspace.shared.frontmostApplication?.localizedName ?? "").lowercased()
        if !front.isEmpty && targets.contains(where: { front == $0 || front.contains($0) || $0.contains(front) }) {
            usleep(60_000)
            return
        }
        usleep(20_000)
    }
}

func openOrFocusApp(_ rawName: String) -> Bool {
    let trimmed = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return false }
    let alt = trimmed.lowercased().hasPrefix("apple ") ? String(trimmed.dropFirst(6)) : trimmed
    let targets = [trimmed.lowercased(), alt.lowercased()]
    let running = NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }
    for app in running {
        let name = (app.localizedName ?? "").lowercased()
        if targets.contains(name) || targets.contains(where: { name.contains($0) || $0.contains(name) }) {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/usr/bin/open")
            p.arguments = ["-a", app.localizedName ?? alt]
            try? p.run()
            p.waitUntilExit()
            app.activate()
            waitUntilFrontmost(targets)
            return true
        }
    }
    for candidate in [trimmed, alt] {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        p.arguments = ["-a", candidate]
        p.standardError = FileHandle.nullDevice
        try? p.run()
        p.waitUntilExit()
        if p.terminationStatus == 0 {
            waitUntilFrontmost(targets)
            return true
        }
    }
    return false
}

func currentEnvState() -> String {
    var active = NSWorkspace.shared.frontmostApplication?.localizedName ?? "Unknown"
    var seenVis = Set<String>()
    var visApps: [String] = []
    if let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] {
        for win in list {
            let layer = (win[kCGWindowLayer as String] as? Int) ?? -1
            guard layer == 0, let owner = win[kCGWindowOwnerName as String] as? String, !owner.isEmpty else { continue }
            if owner == "Window Server" || owner == "Dock" || owner == "Control Center" { continue }
            if active == "Unknown" {
                active = owner
            }
            if !seenVis.contains(owner) {
                seenVis.insert(owner)
                visApps.append(owner)
            }
            if visApps.count >= 5 { break }
        }
    }
    let regularPids = Set(
        NSWorkspace.shared.runningApplications
            .filter { $0.activationPolicy == .regular }
            .map { $0.processIdentifier }
    )
    var seenAll = Set<String>()
    var allApps: [String] = []
    if let listAll = CGWindowListCopyWindowInfo([.optionAll, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] {
        for win in listAll {
            let layer = (win[kCGWindowLayer as String] as? Int) ?? -1
            let pid = (win[kCGWindowOwnerPID as String] as? pid_t) ?? -1
            guard layer == 0, regularPids.contains(pid),
                  let owner = win[kCGWindowOwnerName as String] as? String, !owner.isEmpty, owner != "Finder" else { continue }
            if !seenAll.contains(owner) {
                seenAll.insert(owner)
                allApps.append(owner)
            }
            if allApps.count >= 8 { break }
        }
    }
    return "Active app: \(active) | Visible: \(visApps.joined(separator: ", ")) | Open: \(allApps.joined(separator: ", "))"
}

func jsonEscape(_ s: String) -> String {
    if let d = try? JSONSerialization.data(withJSONObject: [s]),
       let str = String(data: d, encoding: .utf8), str.count >= 2 {
        return String(str.dropFirst().dropLast())
    }
    return "\"\""
}

let reqW = CommandLine.arguments.count > 1 ? (Int(CommandLine.arguments[1]) ?? 1280) : 1280
let reqH = CommandLine.arguments.count > 2 ? (Int(CommandLine.arguments[2]) ?? 832) : 832

let mainId = CGMainDisplayID()
let bounds = CGDisplayBounds(mainId)
let screenOk = CGPreflightScreenCaptureAccess()
let axOk = AXIsProcessTrusted()

let abortWatcher = AbortWatcher()
if axOk {
    abortWatcher.start()
}

let store = FrameStore()
var activeStream: SCStream? = nil
let setupGroup = DispatchGroup()
var setupError: String? = nil

if screenOk {
    setupGroup.enter()
    Task {
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            guard let display = content.displays.first(where: { $0.displayID == mainId }) ?? content.displays.first else {
                setupError = "No display found"
                setupGroup.leave()
                return
            }
            let filter = SCContentFilter(display: display, excludingWindows: [])
            let cfg = SCStreamConfiguration()
            cfg.width = reqW
            cfg.height = reqH
            cfg.pixelFormat = kCVPixelFormatType_32BGRA
            cfg.showsCursor = true
            cfg.capturesAudio = false
            cfg.queueDepth = 3
            cfg.minimumFrameInterval = CMTime(value: 1, timescale: 30)

            let stream = SCStream(filter: filter, configuration: cfg, delegate: nil)
            let q = DispatchQueue(label: "pineapple.scstream", qos: .userInteractive)
            try stream.addStreamOutput(store, type: .screen, sampleHandlerQueue: q)
            try await stream.startCapture()
            activeStream = stream
        } catch {
            setupError = "\(error)"
        }
        setupGroup.leave()
    }
    setupGroup.wait()
    if setupError == nil {
        _ = store.waitFirstFrame(timeoutSec: 3.0)
    }
}

while let line = readLine() {
    let parts = line.split(separator: " ", maxSplits: 5).map(String.init)
    guard let cmd = parts.first else { continue }
    switch cmd {
    case "INFO":
        let snap = store.snapshot()
        let errJson = setupError.map { jsonEscape($0) } ?? "null"
        writeLine("{\"cap_w\":\(snap.0),\"cap_h\":\(snap.1),\"logical_w\":\(Int(bounds.width)),\"logical_h\":\(Int(bounds.height)),\"screen_ok\":\(screenOk),\"ax_ok\":\(axOk),\"hotkey_ok\":\(abortWatcher.hotkeyOk),\"error\":\(errJson)}")
    case "ENV_STATE":
        writeLine("{\"state\":\(jsonEscape(currentEnvState()))}")
    case "ABORT_STATUS":
        writeLine("{\"aborted\":\(abortWatcher.isAborted()),\"hotkey_ok\":\(abortWatcher.hotkeyOk)}")
    case "FRAME":
        let (w, h, seq, data) = store.snapshot()
        var hdr = Data(capacity: 16)
        let vals: [UInt32] = [UInt32(w).bigEndian, UInt32(h).bigEndian, seq.bigEndian, UInt32(data.count).bigEndian]
        vals.withUnsafeBytes { hdr.append(contentsOf: $0) }
        writeAll(STDOUT_FILENO, hdr)
        writeAll(STDOUT_FILENO, data)
    case "HOVER":
        if parts.count >= 3, let x = Double(parts[1]), let y = Double(parts[2]) {
            postHover(x: x, y: y)
        }
        writeLine("OK")
    case "CLICK":
        if parts.count >= 3, let x = Double(parts[1]), let y = Double(parts[2]) {
            postMouseClick(x: x, y: y, button: .left, clickCount: 1)
        }
        writeLine("OK")
    case "DOUBLE_CLICK":
        if parts.count >= 3, let x = Double(parts[1]), let y = Double(parts[2]) {
            postMouseClick(x: x, y: y, button: .left, clickCount: 2)
        }
        writeLine("OK")
    case "TRIPLE_CLICK":
        if parts.count >= 3, let x = Double(parts[1]), let y = Double(parts[2]) {
            postMouseClick(x: x, y: y, button: .left, clickCount: 3)
        }
        writeLine("OK")
    case "RIGHT_CLICK":
        if parts.count >= 3, let x = Double(parts[1]), let y = Double(parts[2]) {
            postMouseClick(x: x, y: y, button: .right, clickCount: 1)
        }
        writeLine("OK")
    case "DRAG":
        if parts.count >= 5, let x1 = Double(parts[1]), let y1 = Double(parts[2]),
           let x2 = Double(parts[3]), let y2 = Double(parts[4]) {
            postDrag(x1: x1, y1: y1, x2: x2, y2: y2)
        }
        writeLine("OK")
    case "TYPE", "TYPE_REPLACE":
        if parts.count >= 4, let x = Double(parts[1]), let y = Double(parts[2]),
           let raw = Data(base64Encoded: parts[3]), let txt = String(data: raw, encoding: .utf8) {
            postMouseClick(x: x, y: y, button: .left, clickCount: 1)
            usleep(30_000)
            postText(txt, replace: cmd == "TYPE_REPLACE")
        }
        writeLine("OK")
    case "TYPE_RAW", "TYPE_RAW_REPLACE":
        if parts.count >= 2, let raw = Data(base64Encoded: parts[1]), let txt = String(data: raw, encoding: .utf8) {
            postText(txt, replace: cmd == "TYPE_RAW_REPLACE")
        }
        writeLine("OK")
    case "KEY":
        if parts.count >= 2 {
            postKeyCombo(parts[1])
        }
        writeLine("OK")
    case "OPEN_APP":
        if parts.count >= 2, let raw = Data(base64Encoded: parts[1]), let name = String(data: raw, encoding: .utf8) {
            writeLine(openOrFocusApp(name) ? "OK" : "ERR")
        } else {
            writeLine("ERR")
        }
    case "SCROLL":
        if parts.count >= 4, let x = Double(parts[1]), let y = Double(parts[2]), let dy = Int32(parts[3]) {
            postScroll(x: x, y: y, dy: dy)
        }
        writeLine("OK")
    case "QUIT":
        exit(0)
    default:
        writeLine("ERR")
    }
}
