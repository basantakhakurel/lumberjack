//! On Windows, embed the icon and version information in the executable.

fn main() {
    println!("cargo:rerun-if-changed=../../packaging/icons/lumberjack.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("../../packaging/icons/lumberjack.ico")
            .set("ProductName", "Lumberjack")
            .set("FileDescription", "Lumberjack")
            .set("LegalCopyright", "GPL-3.0-or-later");
        if let Err(e) = res.compile() {
            panic!("embedding the Windows icon failed: {e}");
        }
    }
}
