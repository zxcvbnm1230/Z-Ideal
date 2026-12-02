//! Z Ideal editor process entry point and script asset build commands.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    env,
    ffi::OsString,
    path::PathBuf,
    process::ExitCode,
    thread,
    time::{Duration, Instant},
};

use z_ideal_assets::{
    AssetUri, AudioBuildPipeline, GamePackageBuildOptions, GamePackageBuilder, ScriptBuildPipeline,
};
use z_ideal_editor::ScriptPackageBuildScheduler;

mod gui;

enum Command {
    Launch,
    Help,
    CookScripts {
        source: PathBuf,
        output: PathBuf,
    },
    CookAudio {
        source: PathBuf,
        output: PathBuf,
    },
    WatchScripts {
        source: PathBuf,
        output: PathBuf,
        debounce: Duration,
    },
    WatchAudio {
        source: PathBuf,
        output: PathBuf,
        debounce: Duration,
    },
    ExportGame {
        name: String,
        project: PathBuf,
        scene: String,
        runtime: PathBuf,
        scripts: Option<PathBuf>,
        audio: Option<PathBuf>,
        output: PathBuf,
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
        Ok(Command::CookAudio { source, output }) => {
            match AudioBuildPipeline.cook(&source, &output) {
                Ok(manifest) => {
                    tracing::info!(
                        source = %source.display(),
                        output = %output.display(),
                        audio_files = manifest.audio.len(),
                        "cooked audio package"
                    );
                    println!(
                        "Cooked {} audio files into {}",
                        manifest.audio.len(),
                        output.display()
                    );
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    tracing::error!(%error, "audio package cooking failed");
                    eprintln!("audio package build failed: {error}");
                    ExitCode::FAILURE
                }
            }
        }
        Ok(Command::WatchScripts {
            source,
            output,
            debounce,
        }) => watch_scripts(source, output, debounce),
        Ok(Command::WatchAudio {
            source,
            output,
            debounce,
        }) => watch_audio(source, output, debounce),
        Ok(Command::ExportGame {
            name,
            project,
            scene,
            runtime,
            scripts,
            audio,
            output,
        }) => {
            let options = GamePackageBuildOptions {
                game_name: name,
                project_root: project,
                entry_scene: scene,
                runtime_executable: runtime,
                target_os: std::env::consts::OS.to_owned(),
                target_arch: std::env::consts::ARCH.to_owned(),
                scripts_package: scripts,
                audio_package: audio,
                destination: output,
            };
            match GamePackageBuilder.build(&options) {
                Ok(build) => {
                    println!(
                        "Exported {} file(s) to {}",
                        build.manifest.files.len(),
                        build.directory.display()
                    );
                    println!(
                        "Run from the package directory with: ./{} --package .",
                        build.executable
                    );
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    tracing::error!(%error, "game package export failed");
                    eprintln!("game package export failed: {error}");
                    ExitCode::FAILURE
                }
            }
        }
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

fn watch_audio(source: PathBuf, output: PathBuf, debounce: Duration) -> ExitCode {
    let canonical_source = match source.canonicalize() {
        Ok(path) if path.is_dir() => path,
        Ok(_) => {
            eprintln!("audio source is not a directory: {}", source.display());
            return ExitCode::FAILURE;
        }
        Err(error) => {
            eprintln!("could not open audio source {}: {error}", source.display());
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = std::fs::create_dir_all(&output) {
        eprintln!(
            "could not create audio package output root {}: {error}",
            output.display()
        );
        return ExitCode::FAILURE;
    }
    let canonical_output = match output.canonicalize() {
        Ok(path) => path,
        Err(error) => {
            eprintln!(
                "could not resolve audio package output {}: {error}",
                output.display()
            );
            return ExitCode::FAILURE;
        }
    };
    if canonical_output.starts_with(&canonical_source) {
        eprintln!("audio package output must be outside the watched source directory");
        return ExitCode::FAILURE;
    }

    let pipeline = AudioBuildPipeline;
    let mut snapshot = match audio_snapshot(&pipeline, &canonical_source) {
        Ok(snapshot) => snapshot,
        Err(error) => {
            eprintln!("initial audio source scan failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut generation = 1_u64;
    while canonical_output
        .join(format!("generation-{generation:08}"))
        .exists()
    {
        generation = generation.saturating_add(1);
    }
    match publish_audio_generation(&pipeline, &canonical_source, &canonical_output, generation) {
        Ok(count) => {
            println!("Published initial audio package generation {generation} ({count} files)")
        }
        Err(error) => {
            eprintln!("initial audio package build failed: {error}");
            return ExitCode::FAILURE;
        }
    }
    generation = generation.saturating_add(1);
    let mut pending_build: Option<Instant> = None;
    println!(
        "Watching audio sources in {} (poll: 2 s, debounce: {} ms). Press Ctrl-C to stop.",
        canonical_source.display(),
        debounce.as_millis()
    );

    loop {
        let now = Instant::now();
        match audio_snapshot(&pipeline, &canonical_source) {
            Ok(next) if next != snapshot => {
                snapshot = next;
                pending_build = Some(now + debounce);
            }
            Ok(_) => {}
            Err(error) => {
                tracing::warn!(%error, "audio source scan failed; keeping last valid snapshot");
                eprintln!("audio source scan failed: {error}");
            }
        }
        if pending_build.is_some_and(|deadline| now >= deadline) {
            match publish_audio_generation(
                &pipeline,
                &canonical_source,
                &canonical_output,
                generation,
            ) {
                Ok(count) => {
                    println!("Published audio package generation {generation} ({count} files)");
                    generation = generation.saturating_add(1);
                    pending_build = None;
                }
                Err(error) => {
                    tracing::error!(%error, generation, "audio package rebuild failed");
                    eprintln!("audio package rebuild failed; retrying after debounce: {error}");
                    pending_build = Some(now + debounce.max(Duration::from_secs(1)));
                }
            }
        }
        thread::sleep(Duration::from_secs(2));
    }
}

fn audio_snapshot(
    pipeline: &AudioBuildPipeline,
    source: &std::path::Path,
) -> Result<BTreeMap<AssetUri, (u64, usize)>, z_ideal_assets::AudioBuildError> {
    Ok(pipeline
        .discover(source)?
        .into_iter()
        .map(|asset| {
            (
                asset.metadata().uri.clone(),
                (asset.metadata().content_hash, asset.encoded().len()),
            )
        })
        .collect())
}

fn publish_audio_generation(
    pipeline: &AudioBuildPipeline,
    source: &std::path::Path,
    output: &std::path::Path,
    generation: u64,
) -> Result<usize, z_ideal_assets::AudioBuildError> {
    let destination = output.join(format!("generation-{generation:08}"));
    let manifest = pipeline.cook(source, &destination)?;
    Ok(manifest.audio.len())
}

fn parse_command(args: impl IntoIterator<Item = OsString>) -> Result<Command, String> {
    let mut args = args.into_iter();
    let Some(command) = args.next() else {
        return Ok(Command::Launch);
    };
    match command.to_str() {
        Some("--help" | "-h" | "help") => Ok(Command::Help),
        Some("export") => {
            let mut name = None;
            let mut project = None;
            let mut scene = None;
            let mut runtime = None;
            let mut scripts = None;
            let mut audio = None;
            let mut output = None;
            while let Some(option) = args.next() {
                let flag = option
                    .to_str()
                    .ok_or_else(|| "export options must be valid UTF-8".to_owned())?;
                let value = args
                    .next()
                    .ok_or_else(|| format!("missing value for {flag}"))?;
                let text_value = value
                    .to_str()
                    .ok_or_else(|| format!("value for {flag} must be valid UTF-8"))?;
                let duplicate = match flag {
                    "--name" => name.replace(text_value.to_owned()).is_some(),
                    "--project" => project.replace(PathBuf::from(value)).is_some(),
                    "--scene" => scene
                        .replace(value.to_string_lossy().into_owned())
                        .is_some(),
                    "--runtime" => runtime.replace(PathBuf::from(value)).is_some(),
                    "--scripts" => scripts.replace(PathBuf::from(value)).is_some(),
                    "--audio" => audio.replace(PathBuf::from(value)).is_some(),
                    "--output" => output.replace(PathBuf::from(value)).is_some(),
                    _ => return Err(format!("unknown export option: {flag}")),
                };
                if duplicate {
                    return Err(format!("duplicate export option: {flag}"));
                }
            }
            Ok(Command::ExportGame {
                name: name.ok_or_else(|| "missing required --name".to_owned())?,
                project: project.ok_or_else(|| "missing required --project".to_owned())?,
                scene: scene.ok_or_else(|| "missing required --scene".to_owned())?,
                runtime: runtime.ok_or_else(|| "missing required --runtime".to_owned())?,
                scripts,
                audio,
                output: output.ok_or_else(|| "missing required --output".to_owned())?,
            })
        }
        Some("cook-scripts" | "watch-scripts" | "cook-audio" | "watch-audio") => {
            let watching_scripts = command == "watch-scripts";
            let watching_audio = command == "watch-audio";
            let watching = watching_scripts || watching_audio;
            let cooking_audio = command == "cook-audio";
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
                        return Err(
                            "--debounce-ms is only valid with watch-scripts or watch-audio"
                                .to_owned(),
                        );
                    }
                    _ => return Err(format!("unknown option: {option_name}")),
                }
            }
            let source = source.ok_or_else(|| "missing required --source".to_owned())?;
            let output = output.ok_or_else(|| "missing required --output".to_owned())?;
            if cooking_audio {
                Ok(Command::CookAudio { source, output })
            } else if watching_scripts {
                Ok(Command::WatchScripts {
                    source,
                    output,
                    debounce: Duration::from_millis(debounce_ms),
                })
            } else if watching_audio {
                Ok(Command::WatchAudio {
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
           z-ideal-editor-app cook-audio --source <directory> --output <new-directory>\n\
           z-ideal-editor-app export --name <game-name> --project <directory> --scene <relative-scene> --runtime <runtime-executable> --output <new-directory> [--scripts <cooked-package>] [--audio <cooked-package>]\n\
           z-ideal-editor-app watch-scripts --source <directory> --output <package-root> [--debounce-ms <milliseconds>]\n\
           z-ideal-editor-app watch-audio --source <directory> --output <package-root> [--debounce-ms <milliseconds>]\n\
         \n\
         Commands:\n\
           (no command) Launch the graphical editor.\n\
           cook-scripts  Discover, validate and cook Lua sources into a versioned package.\n\
           cook-audio    Discover, fingerprint and cook audio sources into a versioned package.\n\
           export        Assemble and verify a standalone game package with the selected runtime executable.\n\
           watch-scripts Poll, debounce and publish verified immutable packages when Lua sources change.\n\
           watch-audio   Poll, debounce and publish immutable audio package generations when sources change.\n\
         \n\
         cook-scripts and cook-audio require a new output directory. watch-scripts and watch-audio create unique generation directories under their output roots."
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
    fn parses_game_export_inputs_and_optional_packages() {
        assert!(matches!(
            parse_command(args(&["export", "--name", "Demo", "--project", "project", "--scene", "scenes/main.zscene", "--runtime", "runtime", "--output", "release/demo", "--scripts", "cooked/scripts", "--audio", "cooked/audio"])),
            Ok(Command::ExportGame { name, project, scene, runtime, scripts, audio, output })
                if name == "Demo" && project == Path::new("project")
                    && scene == "scenes/main.zscene" && runtime == Path::new("runtime")
                    && scripts.as_deref() == Some(Path::new("cooked/scripts"))
                    && audio.as_deref() == Some(Path::new("cooked/audio"))
                    && output == Path::new("release/demo")
        ));
        assert!(parse_command(args(&["export", "--name", "Demo"])).is_err());
        assert!(parse_command(args(&["export", "--name", "A", "--name", "B"])).is_err());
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
    fn parses_audio_cooking_paths() {
        assert!(matches!(
            parse_command(args(&["cook-audio", "--source", "assets/audio", "--output", "build/audio"])),
            Ok(Command::CookAudio { source, output })
                if source == Path::new("assets/audio") && output == Path::new("build/audio")
        ));
    }

    #[test]
    fn parses_audio_watch_with_default_and_custom_debounce() {
        assert!(matches!(
            parse_command(args(&["watch-audio", "--source", "assets/audio", "--output", "build/audio"])),
            Ok(Command::WatchAudio { source, output, debounce })
                if source == Path::new("assets/audio")
                    && output == Path::new("build/audio")
                    && debounce == Duration::from_millis(250)
        ));
        assert!(matches!(
            parse_command(args(&["watch-audio", "--source", "audio", "--output", "build", "--debounce-ms", "40"])),
            Ok(Command::WatchAudio { debounce, .. }) if debounce == Duration::from_millis(40)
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
