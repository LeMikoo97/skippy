use std::io::Write as _;
fn main() {
    if let Err(error) = skippy_model_package::layer_job::run(&mut std::io::stdout().lock()) {
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(
            stderr,
            "layer job operation incomplete; inspect receipts for confirmed or uncertain mutation evidence"
        );
        // Job logs are the only place an operator sees why a publish failed.
        let _ = writeln!(stderr, "cause: {error:#}");
        std::process::exit(1);
    }
}
