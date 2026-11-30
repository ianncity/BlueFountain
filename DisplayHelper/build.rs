//! Embeds generic Windows file metadata.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let mut res = winresource::WindowsResource::new();
    res.set("FileDescription", "Display Helper");
    res.set("ProductName", "Display Helper");
    res.set("CompanyName", "Display Helper Project");
    res.set("InternalName", "display_helper");
    res.set("OriginalFilename", "display_helper.exe");
    res.set("FileVersion", "1.0.0.0");
    res.set("ProductVersion", "1.0.0");
    res.set("LegalCopyright", "Copyright (C) 2026 Display Helper Project");
    res.set_language(0x0409);
    res.compile().expect("failed to compile Windows resources");
}
