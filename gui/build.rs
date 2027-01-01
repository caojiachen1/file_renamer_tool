fn main() {
    const ICON: &str = "../assets/FileRenamer.ico";
    println!("cargo:rerun-if-changed={ICON}");
    winresource::WindowsResource::new()
        .set_icon(ICON)
        .compile()
        .unwrap();
}
