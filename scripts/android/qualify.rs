// Standalone debug test launcher. The library is loaded from the fresh test directory.
#[link(name = "hierarchos_android")]
extern "C" {
    fn hierarchos_qualify() -> i32;
}

fn main() {
    std::process::exit(unsafe { hierarchos_qualify() })
}
