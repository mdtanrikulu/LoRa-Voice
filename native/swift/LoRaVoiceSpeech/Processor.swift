import Foundation

/// What the processor of this phone can do.
enum Processor {
    /// The engine is compiled with dot product and half precision instructions for 64-bit ARM, and a processor
    /// without them stops the app at the first of them. iPhones have them from the iPhone 11 on.
    static let hasWhatTheEngineNeeds: Bool = {
        #if !arch(arm64)
            // For other processors the engine is compiled without anything special.
            return true
        #elseif canImport(Darwin)
            return has("hw.optional.arm.FEAT_DotProd") && has("hw.optional.arm.FEAT_FP16")
        #elseif os(Linux) || os(Android)
            // Half precision, with and without vectors, and the dot product, as the kernel names them.
            guard let information = try? String(contentsOfFile: "/proc/cpuinfo", encoding: .utf8),
                  let line = information.split(separator: "\n").first(where: { $0.hasPrefix("Features") })
            else {
                return false
            }
            let features = Set(line.split(whereSeparator: { $0 == " " || $0 == "\t" || $0 == ":" }).map(String.init))
            return features.isSuperset(of: ["fphp", "asimdhp", "asimddp"])
        #else
            return false
        #endif
    }()

    #if canImport(Darwin)
        /// What the system says of a feature. One that it does not know of is not there.
        private static func has(_ feature: String) -> Bool {
            var value: Int32 = 0
            var size = MemoryLayout<Int32>.size
            return sysctlbyname(feature, &value, &size, nil, 0) == 0 && value != 0
        }
    #endif
}
