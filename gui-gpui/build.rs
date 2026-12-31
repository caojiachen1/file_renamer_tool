fn main() {
    println!("cargo:rerun-if-changed=../gui/icon.ico");
    winresource::WindowsResource::new()
        .set_icon("../gui/icon.ico")
        .compile()
        .unwrap();
}
