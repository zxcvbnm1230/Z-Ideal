//! Z Ideal editor process entry point and script asset build commands.
#![forbid(unsafe_code)]

use std::{
    env,
    ffi::OsString,
    path::PathBuf,
    process::ExitCode,
    thread,
    time::{Duration, Instant},
};

use z_ideal_assets::ScriptBuildPipeline;
use z_ideal_editor::ScriptPackageBuildScheduler;

mod gui;

enum Command {
    Launch,
    Help,
    CookScripts {
        source: PathBuf,
        output: PathBuf,
    },
    WatchScripts {
        source: PathBuf,
        output: PathBuf,
        debounce: Duration,
    },
}

fn main() -> ExitCode {
    if let Err(error) = z_ideal_core::logging::initialize_logging(None) {
        eprintln!("failed to initialize logging: {error}");
        return ExitCode::FAILURE;
    }

    match parse_command(env::args_os().skip(1)) {
        Ok(Command::Help) => {
            print_help();
            ExitCode::SUCCESS
        }
        Ok(Command::CookScripts { source, output }) => {
            match ScriptBuildPipeline::default().cook(&source, &output) {
                Ok(manifest) => {
                    tracing::info!(
                        source = %source.display(),
                        output = %output.display(),
                        scripts = manifest.scripts.len(),
                        api_version = manifest.script_api_version,
                        "cooked Lua script package"
                    );
                    println!(
                        "Cooked {} Lua scripts into {}",
                        manifest.scripts.len(),
                        output.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    tracing::error!(%error, "Lua script package cooking failed");
                    eprintln!("script package build failed: {error}");
                    ExitCode::FAILURE
                }
            }
        }
        Ok(Command::WatchScripts {
            source,
            output,
            debounce,
        }) => watch_scripts(source, output, debounce),
        Ok(Command::Launch) => {
            tracing::info!(
                version = env!("CARGO_PKG_VERSION"),
                subsystem = z_ideal_editor::CRATE_NAME,
                "launching Z Ideal graphical editor"
            );
            match gui::run() {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    tracing::error!(%error, "graphical editor exited with an error");
                    eprintln!("editor failed: {error}");
                    ExitCode::FAILURE
                }
            }
        }
        Err(error) => {
            eprintln!("{error}");
            eprintln!("Run z-ideal-editor-app --help for usage.");
            ExitCode::from(2)
        }
    }
}

fn watch_scripts(source: PathBuf, output: PathBuf, debounce: Duration) -> ExitCode {
    let mut scheduler = ScriptPackageBuildScheduler::new(source.clone(), output, debounce);
    println!(
        "Watching Lua scripts in {} (debounce: {} ms). Press Ctrl-C to stop.",
        source.display(),
        debounce.as_millis()
    );
    loop {
        match scheduler.poll(Instant::now()) {
            Ok(Some(build)) => {
                println!(
                    "Built script package generation {} at {} ({} scripts)",
                    build.generation(),
                    build.package().directory().display(),
                    build.package().len()
                );
                tracing::info!(
                    generation = build.generation(),
                    package = %build.package().directory().display(),
                    scripts = build.package().len(),
                    "published verified script package"
                );
            }
            Ok(None) => {}
            Err(error) => {
                tracing::error!(%error, "automatic script package rebuild failed");
                eprintln!("script package rebuild failed: {error}");
                thread::sleep(Duration::from_millis(500));
            }
        }
        thread::sleep(Duration::from_millis(100));
    }
}

fn parse_command(args: impl IntoIterator<Item = OsString>) -> Result<Command, String> {
    let mut args = args.into_iter();
    let Some(command) = args.next() else {
        return Ok(Command::Launch);
    };
    match command.to_str() {
        Some("--help" | "-h" | "help") => Ok(Command::Help),
        Some("cook-scripts" | "watch-scripts") => {
            let watching = command == "watch-scripts";
            let mut source = None;
            let mut output = None;
            let mut debounce_ms = 250_u64;
            let mut debounce_seen = false;
            while let Some(option) = args.next() {
                let option_name = option
                    .to_str()
                    .ok_or_else(|| "command options must be valid UTF-8".to_owned())?;
                let value = args
                    .next()
                    .ok_or_else(|| format!("missing value for {option_name}"))?;
                match option_name {
                    "--source" if source.is_none() => source = Some(PathBuf::from(value)),
                    "--output" if output.is_none() => output = Some(PathBuf::from(value)),
                    "--source" | "--output" => {
                        return Err(format!("duplicate option: {option_name}"));
                    }
                    "--debounce-ms" if watching && !debounce_seen => {
                        let text = value
                            .to_str()
                            .ok_or_else(|| "debounce must be a non-negative integer".to_owned())?;
                        debounce_ms = text
                            .parse()
                            .map_err(|_| format!("invalid debounce duration: {text}"))?;
                        debounce_seen = true;
                    }
                    "--debounce-ms" if watching => {
                        return Err("duplicate option: --debounce-ms".to_owned());
                    }
                    "--debounce-ms" => {
                        return Err("--debounce-ms is only valid with watch-scripts".to_owned());
                    }
                    _ => return Err(format!("unknown option: {option_name}")),
                }
            }
            let source = source.ok_or_else(|| "missing required --source".to_owned())?;
            let output = output.ok_or_else(|| "missing required --output".to_owned())?;
            if watching {
                Ok(Command::WatchScripts {
                    source,
                    output,
                    debounce: Duration::from_millis(debounce_ms),
                })
            } else {
                Ok(Command::CookScripts { source, output })
            }
        }
        Some(other) => Err(format!("unknown command: {other}")),
        None => Err("command name must be valid UTF-8".to_owned()),
    }
}

fn print_help() {
    println!(
        "Z Ideal Editor\n\
         Usage:\n\
           z-ideal-editor-app\n\
           z-ideal-editor-app --help\n\
           z-ideal-editor-app cook-scripts --source <directory> --output <new-directory>\n\
           z-ideal-editor-app watch-scripts --source <directory> --output <package-root> [--debounce-ms <milliseconds>]\n\
         \n\
         Commands:\n\
           (no command) Launch the graphical editor.\n\
           cook-scripts  Discover, validate and cook Lua sources into a versioned package.\n\
           watch-scripts Poll, debounce and publish verified immutable packages when Lua sources change.\n\
         \n\
         cook-scripts requires a new output directory. watch-scripts creates unique generation directories under its output root."
    );
}

#[cfg(test)]
mod tests {
    use super::{Command, parse_command};
    use std::{ffi::OsString, path::Path, time::Duration};

    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn no_arguments_selects_graphical_editor_launch() {
        assert!(matches!(parse_command([]), Ok(Command::Launch)));
    }

    #[test]
    fn parses_help_aliases() {
        assert!(matches!(
            parse_command(args(&["--help"])),
            Ok(Command::Help)
        ));
        assert!(matches!(parse_command(args(&["-h"])), Ok(Command::Help)));
        assert!(matches!(parse_command(args(&["help"])), Ok(Command::Help)));
    }

    #[test]
    fn parses_script_cooking_paths() {
        assert!(matches!(
            parse_command(args(&["cook-scripts", "--source", "assets/scripts", "--output", "build/scripts"])),
            Ok(Command::CookScripts { source, output })
                if source == Path::new("assets/scripts") && output == Path::new("build/scripts")
        ));
    }

    #[test]
    fn parses_script_watch_with_default_and_custom_debounce() {
        assert!(matches!(
            parse_command(args(&["watch-scripts", "--source", "scripts", "--output", "build"])),
            Ok(Command::WatchScripts { source, output, debounce })
                if source == Path::new("scripts") && output == Path::new("build") && debounce == Duration::from_millis(250)
        ));
        assert!(matches!(
            parse_command(args(&["watch-scripts", "--source", "scripts", "--output", "build", "--debounce-ms", "40"])),
            Ok(Command::WatchScripts { debounce, .. }) if debounce == Duration::from_millis(40)
        ));
    }

    #[test]
    fn rejects_missing_duplicate_unknown_and_misplaced_options() {
        assert!(parse_command(args(&["cook-scripts", "--source", "scripts"])).is_err());
        assert!(
            parse_command(args(&[
                "cook-scripts",
                "--source",
                "a",
                "--source",
                "b",
                "--output",
                "out"
            ]))
            .is_err()
        );
        assert!(
            parse_command(args(&[
                "cook-scripts",
                "--source",
                "a",
                "--output",
                "out",
                "--force"
            ]))
            .is_err()
        );
        assert!(
            parse_command(args(&[
                "cook-scripts",
                "--source",
                "a",
                "--output",
                "out",
                "--debounce-ms",
                "1"
            ]))
            .is_err()
        );
        assert!(
            parse_command(args(&[
                "watch-scripts",
                "--source",
                "a",
                "--output",
                "out",
                "--debounce-ms",
                "bad"
            ]))
            .is_err()
        );
        assert!(
            parse_command(args(&[
                "watch-scripts",
                "--source",
                "a",
                "--output",
                "out",
                "--debounce-ms",
                "1",
                "--debounce-ms",
                "2"
            ]))
            .is_err()
        );
        assert!(parse_command(args(&["not-a-command"])).is_err());
    }
}
