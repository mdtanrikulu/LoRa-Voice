#!/usr/bin/env python3
"""Writes LoRaVoice.xcodeproj, the project that Xcode opens.

Run it after adding, renaming or removing a file in Sources/LoRaVoice or in Resources, and after choosing a team
in Xcode:

    python3 ios/app/tools/make_project.py
    python3 ios/app/tools/make_project.py --check    # only says whether the project is up to date

The project is plain text and holds nothing of a person or a machine. Who signs the app is said in
Local.xcconfig, which git ignores: see Signing.xcconfig.
"""

import hashlib
import re
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
SOURCES = APP / "Sources" / "LoRaVoice"
RESOURCES = APP / "Resources"
PROJECT = APP / "LoRaVoice.xcodeproj" / "project.pbxproj"
# What the app uses of the packages of this repository: where each one is, seen from here, and its products.
# ../../native is the speech engine. Its sources are fetched once with native/tools/fetch_engine.py.
LOCAL = [
    ("../core", ["LoRaVoiceModel", "LoRaVoiceListening", "LoRaVoiceNode", "LoRaVoiceRadio", "LoRaVoiceProtocol"]),
    ("../../native", ["LoRaVoiceSpeech"]),
]
PRODUCTS = [product for _, products in LOCAL for product in products]
# What it uses from elsewhere: the product, where its package is, and the one version of it that is used.
REMOTE = [("MoonshineVoice", "https://github.com/moonshine-ai/moonshine-swift", "0.1.6")]


def ident(key: str) -> str:
    """The same 24 signs for the same thing every time, so that the project only changes when the files do."""
    return hashlib.sha1(f"LoRaVoice:{key}".encode()).hexdigest()[:24].upper()


def quoted(name: str) -> str:
    """A name as the project file writes it: in quotes unless it is made of plain signs only."""
    return name if re.fullmatch(r"[A-Za-z0-9_./$]+", name) else f'"{name}"'


def local_ident(path: str) -> str:
    """The identifier of a package of this repository. The first one keeps the identifier it had when it was
    the only one, so that the project does not change for those who have it open."""
    return ident("package") if path == LOCAL[0][0] else ident("package:" + path)


def package_name(url: str) -> str:
    """What Xcode calls a package from elsewhere: the last part of where it is."""
    return url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")


def file_type(name: str) -> str:
    """What Xcode calls a file of the resources."""
    kinds = {".xcassets": "folder.assetcatalog", ".txt": "text", ".json": "text.json"}
    return kinds.get(Path(name).suffix, "file")


def settings(pairs: dict, indent: str) -> str:
    lines = []
    for key in sorted(pairs):
        value = pairs[key]
        if isinstance(value, list):
            inner = "".join(f"{indent}\t{item},\n" for item in value)
            lines.append(f"{indent}{key} = (\n{inner}{indent});\n")
        else:
            lines.append(f"{indent}{key} = {value};\n")
    return "".join(lines)


def sorted_as_xcode_does(text: str) -> str:
    """Xcode keeps the objects of every section in the order of their identifiers, and writes the file again
    if they are not. Written like that from the start, the file stays as it is when Xcode opens it."""

    def in_order(section: re.Match) -> str:
        body = section.group(2)
        starts = [found.start() for found in re.finditer(r"^\t\t[0-9A-F]{24} ", body, re.M)]
        objects = [body[start:end] for start, end in zip(starts, starts[1:] + [len(body)])]
        return section.group(1) + "".join(sorted(objects)) + section.group(3)

    return re.sub(r"(/\* Begin \w+ section \*/\n)(.*?)(/\* End \w+ section \*/\n)", in_order, text, flags=re.S)


# The warnings that Xcode recommends. Without them it offers to change the project every time it is opened.
WARNINGS = [
    "CLANG_WARN_BLOCK_CAPTURE_AUTORELEASING", "CLANG_WARN_BOOL_CONVERSION", "CLANG_WARN_COMMA",
    "CLANG_WARN_CONSTANT_CONVERSION", "CLANG_WARN_DEPRECATED_OBJC_IMPLEMENTATIONS", "CLANG_WARN_EMPTY_BODY",
    "CLANG_WARN_ENUM_CONVERSION", "CLANG_WARN_INFINITE_RECURSION", "CLANG_WARN_INT_CONVERSION",
    "CLANG_WARN_NON_LITERAL_NULL_CONVERSION", "CLANG_WARN_OBJC_IMPLICIT_RETAIN_SELF",
    "CLANG_WARN_OBJC_LITERAL_CONVERSION", "CLANG_WARN_QUOTED_INCLUDE_IN_FRAMEWORK_HEADER",
    "CLANG_WARN_RANGE_LOOP_ANALYSIS", "CLANG_WARN_STRICT_PROTOTYPES", "CLANG_WARN_SUSPICIOUS_MOVE",
    "CLANG_WARN_UNREACHABLE_CODE", "CLANG_WARN__DUPLICATE_METHOD_MATCH", "GCC_WARN_64_TO_32_BIT_CONVERSION",
    "GCC_WARN_ABOUT_RETURN_TYPE", "GCC_WARN_UNDECLARED_SELECTOR", "GCC_WARN_UNINITIALIZED_AUTOS",
    "GCC_WARN_UNUSED_FUNCTION", "GCC_WARN_UNUSED_VARIABLE",
]


def project() -> str:
    files = sorted(path.name for path in SOURCES.glob("*.swift"))
    if not files:
        sys.exit(f"no Swift files in {SOURCES}")
    # The fonts, their licence, the lists of models, and the pictures and colours that iOS itself shows: the icon
    # and the launch screen.
    resources = sorted(path.name for path in RESOURCES.iterdir() if not path.name.startswith("."))
    products = PRODUCTS + [product for product, _, _ in REMOTE]

    shared = {
        "ALWAYS_SEARCH_USER_PATHS": "NO",
        "CLANG_ENABLE_MODULES": "YES",
        "COPY_PHASE_STRIP": "NO",
        "ENABLE_STRICT_OBJC_MSGSEND": "YES",
        "ENABLE_USER_SCRIPT_SANDBOXING": "YES",
        "GCC_NO_COMMON_BLOCKS": "YES",
        # The speech engine needs 16.4: see native/Package.swift.
        "IPHONEOS_DEPLOYMENT_TARGET": "16.4",
        "SDKROOT": "iphoneos",
        "STRING_CATALOG_GENERATE_SYMBOLS": "YES",
    }
    shared.update({warning: "YES" for warning in WARNINGS})
    debug = dict(shared, **{
        "DEBUG_INFORMATION_FORMAT": "dwarf",
        "ENABLE_TESTABILITY": "YES",
        "GCC_OPTIMIZATION_LEVEL": "0",
        "ONLY_ACTIVE_ARCH": "YES",
        "SWIFT_ACTIVE_COMPILATION_CONDITIONS": '"DEBUG $(inherited)"',
        "SWIFT_OPTIMIZATION_LEVEL": '"-Onone"',
    })
    release = dict(shared, **{
        "DEBUG_INFORMATION_FORMAT": '"dwarf-with-dsym"',
        "ENABLE_NS_ASSERTIONS": "NO",
        "SWIFT_COMPILATION_MODE": "wholemodule",
        "VALIDATE_PRODUCT": "YES",
    })
    app = {
        "ASSETCATALOG_COMPILER_APPICON_NAME": "AppIcon",
        "CLANG_ENABLE_OBJC_WEAK": "YES",
        "CODE_SIGN_STYLE": "Automatic",
        "CURRENT_PROJECT_VERSION": "1",
        # What Info.plist does not say, Xcode adds: the name of the program, the version and the like.
        "GENERATE_INFOPLIST_FILE": "YES",
        "INFOPLIST_FILE": "Info.plist",
        "INFOPLIST_KEY_UIApplicationSceneManifest_Generation": "YES",
        "LD_RUNPATH_SEARCH_PATHS": ['"$(inherited)"', '"@executable_path/Frameworks"'],
        "MARKETING_VERSION": "0.1.0",
        "PRODUCT_BUNDLE_IDENTIFIER": "com.loravoice.app",
        "PRODUCT_NAME": '"$(TARGET_NAME)"',
        "SUPPORTED_PLATFORMS": '"iphoneos iphonesimulator"',
        "SWIFT_EMIT_LOC_STRINGS": "YES",
        # Swift 5 rules: the libraries of Apple that the app uses predate the strict checks of Swift 6, and
        # everything in the app runs on the main thread. ../core keeps the rules of Swift 6.
        "SWIFT_VERSION": "5.0",
        "TARGETED_DEVICE_FAMILY": "1",
    }

    t = "\t\t"
    out = ["// !$*UTF8*$!\n{\n\tarchiveVersion = 1;\n\tclasses = {\n\t};\n\tobjectVersion = 60;\n\tobjects = {\n\n"]

    out.append("/* Begin PBXBuildFile section */\n")
    for name in files:
        out.append(
            f"{t}{ident('build:' + name)} /* {name} in Sources */ = "
            f"{{isa = PBXBuildFile; fileRef = {ident('file:' + name)} /* {name} */; }};\n"
        )
    for product in products:
        out.append(
            f"{t}{ident('link:' + product)} /* {product} in Frameworks */ = "
            f"{{isa = PBXBuildFile; productRef = {ident('product:' + product)} /* {product} */; }};\n"
        )
    for name in resources:
        out.append(
            f"{t}{ident('bundle:' + name)} /* {name} in Resources */ = "
            f"{{isa = PBXBuildFile; fileRef = {ident('resource:' + name)} /* {name} */; }};\n"
        )
    out.append("/* End PBXBuildFile section */\n\n")

    out.append("/* Begin PBXFileReference section */\n")
    for name in files:
        out.append(
            f"{t}{ident('file:' + name)} /* {name} */ = {{isa = PBXFileReference; "
            f'lastKnownFileType = sourcecode.swift; path = {name}; sourceTree = "<group>"; }};\n'
        )
    for name in resources:
        out.append(
            f"{t}{ident('resource:' + name)} /* {name} */ = {{isa = PBXFileReference; "
            f'lastKnownFileType = {file_type(name)}; path = {quoted(name)}; sourceTree = "<group>"; }};\n'
        )
    out.append(
        f"{t}{ident('plist')} /* Info.plist */ = {{isa = PBXFileReference; "
        f'lastKnownFileType = text.plist.xml; path = Info.plist; sourceTree = "<group>"; }};\n'
    )
    out.append(
        f"{t}{ident('signing')} /* Signing.xcconfig */ = {{isa = PBXFileReference; "
        f'lastKnownFileType = text.xcconfig; path = Signing.xcconfig; sourceTree = "<group>"; }};\n'
    )
    out.append(
        f"{t}{ident('app')} /* LoRaVoice.app */ = {{isa = PBXFileReference; "
        f"explicitFileType = wrapper.application; includeInIndex = 0; path = LoRaVoice.app; "
        f"sourceTree = BUILT_PRODUCTS_DIR; }};\n"
    )
    out.append("/* End PBXFileReference section */\n\n")

    out.append("/* Begin PBXFrameworksBuildPhase section */\n")
    out.append(f"{t}{ident('frameworks')} /* Frameworks */ = {{\n{t}\tisa = PBXFrameworksBuildPhase;\n")
    out.append(f"{t}\tbuildActionMask = 2147483647;\n{t}\tfiles = (\n")
    for product in products:
        out.append(f"{t}\t\t{ident('link:' + product)} /* {product} in Frameworks */,\n")
    out.append(f"{t}\t);\n{t}\trunOnlyForDeploymentPostprocessing = 0;\n{t}}};\n")
    out.append("/* End PBXFrameworksBuildPhase section */\n\n")

    out.append("/* Begin PBXGroup section */\n")
    out.append(f"{t}{ident('group:main')} = {{\n{t}\tisa = PBXGroup;\n{t}\tchildren = (\n")
    out.append(f"{t}\t\t{ident('group:sources')} /* LoRaVoice */,\n")
    out.append(f"{t}\t\t{ident('group:resources')} /* Resources */,\n")
    out.append(f"{t}\t\t{ident('plist')} /* Info.plist */,\n")
    out.append(f"{t}\t\t{ident('signing')} /* Signing.xcconfig */,\n")
    out.append(f"{t}\t\t{ident('group:products')} /* Products */,\n")
    out.append(f'{t}\t);\n{t}\tsourceTree = "<group>";\n{t}}};\n')
    out.append(f"{t}{ident('group:sources')} /* LoRaVoice */ = {{\n{t}\tisa = PBXGroup;\n{t}\tchildren = (\n")
    for name in files:
        out.append(f"{t}\t\t{ident('file:' + name)} /* {name} */,\n")
    out.append(f'{t}\t);\n{t}\tname = LoRaVoice;\n{t}\tpath = Sources/LoRaVoice;\n{t}\tsourceTree = "<group>";\n{t}}};\n')
    out.append(f"{t}{ident('group:resources')} /* Resources */ = {{\n{t}\tisa = PBXGroup;\n{t}\tchildren = (\n")
    for name in resources:
        out.append(f"{t}\t\t{ident('resource:' + name)} /* {name} */,\n")
    out.append(f'{t}\t);\n{t}\tpath = Resources;\n{t}\tsourceTree = "<group>";\n{t}}};\n')
    out.append(f"{t}{ident('group:products')} /* Products */ = {{\n{t}\tisa = PBXGroup;\n{t}\tchildren = (\n")
    out.append(f"{t}\t\t{ident('app')} /* LoRaVoice.app */,\n")
    out.append(f'{t}\t);\n{t}\tname = Products;\n{t}\tsourceTree = "<group>";\n{t}}};\n')
    out.append("/* End PBXGroup section */\n\n")

    out.append("/* Begin PBXNativeTarget section */\n")
    out.append(f"{t}{ident('target')} /* LoRaVoice */ = {{\n{t}\tisa = PBXNativeTarget;\n")
    out.append(
        f"{t}\tbuildConfigurationList = {ident('configs:target')} "
        f'/* Build configuration list for PBXNativeTarget "LoRaVoice" */;\n'
    )
    out.append(f"{t}\tbuildPhases = (\n{t}\t\t{ident('sources')} /* Sources */,\n")
    out.append(f"{t}\t\t{ident('frameworks')} /* Frameworks */,\n{t}\t\t{ident('resources')} /* Resources */,\n{t}\t);\n")
    out.append(f"{t}\tbuildRules = (\n{t}\t);\n{t}\tdependencies = (\n{t}\t);\n{t}\tname = LoRaVoice;\n")
    out.append(f"{t}\tpackageProductDependencies = (\n")
    for product in products:
        out.append(f"{t}\t\t{ident('product:' + product)} /* {product} */,\n")
    out.append(f"{t}\t);\n{t}\tproductName = LoRaVoice;\n")
    out.append(f"{t}\tproductReference = {ident('app')} /* LoRaVoice.app */;\n")
    out.append(f'{t}\tproductType = "com.apple.product-type.application";\n{t}}};\n')
    out.append("/* End PBXNativeTarget section */\n\n")

    out.append("/* Begin PBXProject section */\n")
    out.append(f"{t}{ident('project')} /* Project object */ = {{\n{t}\tisa = PBXProject;\n")
    out.append(f"{t}\tattributes = {{\n{t}\t\tBuildIndependentTargetsInParallel = 1;\n")
    out.append(f"{t}\t\tLastSwiftUpdateCheck = 1600;\n{t}\t\tLastUpgradeCheck = 2630;\n")
    out.append(f"{t}\t\tTargetAttributes = {{\n{t}\t\t\t{ident('target')} = {{\n")
    out.append(f"{t}\t\t\t\tCreatedOnToolsVersion = 16.0;\n{t}\t\t\t}};\n{t}\t\t}};\n{t}\t}};\n")
    out.append(
        f"{t}\tbuildConfigurationList = {ident('configs:project')} "
        f'/* Build configuration list for PBXProject "LoRaVoice" */;\n'
    )
    out.append(f'{t}\tcompatibilityVersion = "Xcode 15.0";\n{t}\tdevelopmentRegion = en;\n')
    out.append(f"{t}\thasScannedForEncodings = 0;\n{t}\tknownRegions = (\n{t}\t\ten,\n{t}\t\tBase,\n{t}\t);\n")
    out.append(f"{t}\tmainGroup = {ident('group:main')};\n")
    out.append(f"{t}\tpackageReferences = (\n")
    for path, _ in LOCAL:
        out.append(f'{t}\t\t{local_ident(path)} /* XCLocalSwiftPackageReference "{path}" */,\n')
    for _, url, _ in REMOTE:
        out.append(
            f"{t}\t\t{ident('package:' + url)} "
            f'/* XCRemoteSwiftPackageReference "{package_name(url)}" */,\n'
        )
    out.append(f"{t}\t);\n")
    out.append(f"{t}\tproductRefGroup = {ident('group:products')} /* Products */;\n")
    out.append(f'{t}\tprojectDirPath = "";\n{t}\tprojectRoot = "";\n')
    out.append(f"{t}\ttargets = (\n{t}\t\t{ident('target')} /* LoRaVoice */,\n{t}\t);\n{t}}};\n")
    out.append("/* End PBXProject section */\n\n")

    out.append("/* Begin PBXResourcesBuildPhase section */\n")
    out.append(f"{t}{ident('resources')} /* Resources */ = {{\n{t}\tisa = PBXResourcesBuildPhase;\n")
    out.append(f"{t}\tbuildActionMask = 2147483647;\n{t}\tfiles = (\n")
    for name in resources:
        out.append(f"{t}\t\t{ident('bundle:' + name)} /* {name} in Resources */,\n")
    out.append(f"{t}\t);\n{t}\trunOnlyForDeploymentPostprocessing = 0;\n{t}}};\n")
    out.append("/* End PBXResourcesBuildPhase section */\n\n")

    out.append("/* Begin PBXSourcesBuildPhase section */\n")
    out.append(f"{t}{ident('sources')} /* Sources */ = {{\n{t}\tisa = PBXSourcesBuildPhase;\n")
    out.append(f"{t}\tbuildActionMask = 2147483647;\n{t}\tfiles = (\n")
    for name in files:
        out.append(f"{t}\t\t{ident('build:' + name)} /* {name} in Sources */,\n")
    out.append(f"{t}\t);\n{t}\trunOnlyForDeploymentPostprocessing = 0;\n{t}}};\n")
    out.append("/* End PBXSourcesBuildPhase section */\n\n")

    out.append("/* Begin XCBuildConfiguration section */\n")
    # The team that signs the app comes from Signing.xcconfig, so that it is never written here.
    signing = f"{t}\tbaseConfigurationReference = {ident('signing')} /* Signing.xcconfig */;\n"
    for key, name, pairs, base in [
        ("config:project:debug", "Debug", debug, ""),
        ("config:project:release", "Release", release, ""),
        ("config:target:debug", "Debug", app, signing),
        ("config:target:release", "Release", app, signing),
    ]:
        out.append(f"{t}{ident(key)} /* {name} */ = {{\n{t}\tisa = XCBuildConfiguration;\n{base}{t}\tbuildSettings = {{\n")
        out.append(settings(pairs, f"{t}\t\t"))
        out.append(f"{t}\t}};\n{t}\tname = {name};\n{t}}};\n")
    out.append("/* End XCBuildConfiguration section */\n\n")

    out.append("/* Begin XCConfigurationList section */\n")
    for owner, kind in [("project", "PBXProject"), ("target", "PBXNativeTarget")]:
        out.append(
            f"{t}{ident('configs:' + owner)} "
            f'/* Build configuration list for {kind} "LoRaVoice" */ = {{\n{t}\tisa = XCConfigurationList;\n'
        )
        out.append(f"{t}\tbuildConfigurations = (\n{t}\t\t{ident(f'config:{owner}:debug')} /* Debug */,\n")
        out.append(f"{t}\t\t{ident(f'config:{owner}:release')} /* Release */,\n{t}\t);\n")
        out.append(f"{t}\tdefaultConfigurationIsVisible = 0;\n{t}\tdefaultConfigurationName = Release;\n{t}}};\n")
    out.append("/* End XCConfigurationList section */\n\n")

    out.append("/* Begin XCLocalSwiftPackageReference section */\n")
    for path, _ in LOCAL:
        out.append(
            f'{t}{local_ident(path)} /* XCLocalSwiftPackageReference "{path}" */ = {{\n'
            f"{t}\tisa = XCLocalSwiftPackageReference;\n{t}\trelativePath = {quoted(path)};\n{t}}};\n"
        )
    out.append("/* End XCLocalSwiftPackageReference section */\n\n")

    out.append("/* Begin XCRemoteSwiftPackageReference section */\n")
    for _, url, version in REMOTE:
        out.append(
            f'{t}{ident("package:" + url)} /* XCRemoteSwiftPackageReference "{package_name(url)}" */ = {{\n'
            f'{t}\tisa = XCRemoteSwiftPackageReference;\n{t}\trepositoryURL = "{url}";\n'
            f"{t}\trequirement = {{\n{t}\t\tkind = exactVersion;\n{t}\t\tversion = {version};\n{t}\t}};\n{t}}};\n"
        )
    out.append("/* End XCRemoteSwiftPackageReference section */\n\n")

    out.append("/* Begin XCSwiftPackageProductDependency section */\n")
    for product in PRODUCTS:
        out.append(
            f"{t}{ident('product:' + product)} /* {product} */ = {{\n"
            f"{t}\tisa = XCSwiftPackageProductDependency;\n{t}\tproductName = {product};\n{t}}};\n"
        )
    for product, url, _ in REMOTE:
        out.append(
            f"{t}{ident('product:' + product)} /* {product} */ = {{\n"
            f"{t}\tisa = XCSwiftPackageProductDependency;\n"
            f'{t}\tpackage = {ident("package:" + url)} /* XCRemoteSwiftPackageReference "{package_name(url)}" */;\n'
            f"{t}\tproductName = {product};\n{t}}};\n"
        )
    out.append("/* End XCSwiftPackageProductDependency section */\n")

    out.append(f"\t}};\n\trootObject = {ident('project')} /* Project object */;\n}}\n")
    return sorted_as_xcode_does("".join(out))


def main() -> None:
    text = project()
    if "--check" in sys.argv[1:]:
        if not PROJECT.exists() or PROJECT.read_text() != text:
            sys.exit(f"{PROJECT} is out of date: run ios/app/tools/make_project.py")
        return
    PROJECT.parent.mkdir(exist_ok=True)
    keep_team_out_of_the_project()
    PROJECT.write_text(text)


def keep_team_out_of_the_project() -> None:
    """Xcode writes the team into the project when it is chosen there. It moves to Local.xcconfig, which git
    ignores, before the project is written again without it."""
    local = APP / "Local.xcconfig"
    if not PROJECT.exists() or local.exists():
        return
    teams = set(re.findall(r"DEVELOPMENT_TEAM = (\w+);", PROJECT.read_text()))
    if len(teams) == 1:
        local.write_text(f"// Yours alone: git ignores this file.\nDEVELOPMENT_TEAM = {teams.pop()}\n")


if __name__ == "__main__":
    main()
