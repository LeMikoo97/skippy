use super::spawn_owned;
use std::io::{BufRead, BufReader, Read};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const SLEEPER: &str = "owned::tests::owned_sleeper_fixture";
const PARENT: &str = "owned::tests::owned_parent_fixture";

fn fixture(name: &str, variable: &str) -> Command {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", name, "--nocapture"])
        .env(variable, "1");
    command
}

#[test]
fn owned_sleeper_fixture() {
    if std::env::var_os("SKIPPY_OWNED_SLEEPER").is_some() {
        std::thread::sleep(Duration::from_secs(120));
    }
}

/// Starts a sleeping grandchild that inherits this process's stdout, then sleeps.
#[test]
fn owned_parent_fixture() {
    if std::env::var_os("SKIPPY_OWNED_PARENT").is_none() {
        return;
    }
    let mut grandchild = fixture(SLEEPER, "SKIPPY_OWNED_SLEEPER").spawn().unwrap();
    println!("grandchild started");
    std::thread::sleep(Duration::from_secs(120));
    let _ = grandchild.kill();
    let _ = grandchild.wait();
}

#[test]
fn a_process_that_exits_on_its_own_finishes_with_its_status() {
    let mut owned = spawn_owned(&mut fixture(SLEEPER, "SKIPPY_OWNED_UNUSED")).unwrap();
    let until = Instant::now() + Duration::from_secs(60);
    let status = loop {
        if let Some(status) = owned.try_finish().unwrap() {
            break status;
        }
        assert!(Instant::now() < until, "the fixture must exit on its own");
        std::thread::sleep(Duration::from_millis(10));
    };
    assert!(status.success());
    assert_eq!(owned.try_finish().unwrap(), Some(status));
}

/// Stopping kills the whole tree: once it returns, nothing still holds the
/// stdout the leader and its grandchild share.
#[test]
fn stop_kills_the_whole_tree() {
    let mut command = fixture(PARENT, "SKIPPY_OWNED_PARENT");
    command.stdout(Stdio::piped()).stderr(Stdio::null());
    let mut owned = spawn_owned(&mut command).unwrap();
    let mut stdout = BufReader::new(command_stdout(&mut owned));
    let mut line = String::new();
    while line.trim_end() != "grandchild started" {
        line.clear();
        assert_ne!(
            stdout.read_line(&mut line).unwrap(),
            0,
            "the fixture must start"
        );
    }

    let status = owned.stop().unwrap();
    assert!(!status.success());
    let (closed_tx, closed_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut rest = Vec::new();
        let _ = stdout.read_to_end(&mut rest);
        let _ = closed_tx.send(());
    });
    closed_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("no process of the stopped tree may keep its stdout open");
}

fn command_stdout(owned: &mut super::OwnedProcess) -> std::process::ChildStdout {
    owned.child.stdout().expect("piped stdout")
}
