fn main() {
    if let Ok(aomenc) = std::env::var("DEP_ZENAV1_AOM_ORACLE_AOMENC") {
        println!("cargo:rustc-env=ZENAV1_AOMENC={aomenc}");
    }
}
